"""Localisation of the generation failure on the overfit checkpoints (nothing is trained). The 4 fixed overfit samples,
full conditions. NOTE: in these runs samples 2 and 3 never received a rendering loss (render-step / sample-index
coupling), so results are reported per sample.
D1 teacher-noised reconstruction at fixed t: clean estimate y_t + (1-t) v on teacher-occupied voxels: code MSE vs the
   mean baseline (predict 0) and, for t >= 0.25, vs y_t / t; code variance ratio; offset error vs the voxel centre.
D2 pure-noise Euler trajectory (50 steps): latent mean / std, velocity norm, occupancy probability and clean-estimate
   error per branch and voxel class (occupied / free / unknown); code std of the clean estimate relative to the teacher.
D3 / D4 renders on all cameras, hard support (decoder opacity, no occupancy gating) unless 'gated':
   gen_gated      the full generated result as at inference (support + sigmoid gating)
   gen_hard       the same support, no gating
   teach_gen      D3: teacher-occupied voxels with the GENERATED latent
   inter_gen      teacher AND generated support, generated latent
   inter_teach    the same voxels, teacher latent
   teacher        full teacher support and latent
   mono           current evidence (reference)
usage: diag_gen.py CKPT_STEP...   -> results/diag_gen/step_<s>.json, images"""
import json, os, sys, time
from torchvision.utils import save_image
from quick_eval import *

OUT = f'{S9}/results/diag_gen'
RUN = f'{S9}/results/sanity_final'
TS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
TRAJ = [0, 12, 25, 37, 49, 50]                # Euler step index: t = 0, .24, .5, .74, .98, 1.0


def branches(s, static, objects):
    """-> {'static': (label [N], teacher y [N,19] raw, x [N,C]), 'object': ...} flattened per branch."""
    out = dict(static=(s['label'].reshape(-1), s['y'].reshape(-1, Y_C), static.reshape(-1, static.shape[-1])))
    if s['objects']:
        out['object'] = (torch.cat([o['label'].reshape(-1) for o in s['objects']]), torch.cat([o['y'].reshape(-1, Y_C) for o in s['objects']]),
                         torch.cat([x.reshape(-1, x.shape[-1]) for x in objects]))
    return out


def clean_errors(hat, y1, raw, stats):
    """occupied voxels: code MSE (normalised), offset error (m), code variance ratio."""
    off = (hat * stats['y_std'] + stats['y_mean'])[:, :3].clamp(-0.5, 0.5)
    return dict(code_mse=float((hat - y1)[:, 3:].pow(2).mean()), offset_m=float(((off - raw[:, :3]) * VOX).norm(dim=1).mean()),
                code_var_ratio=float((hat[:, 3:].var(0) / y1[:, 3:].var(0).clamp(min=1e-6)).mean()))


@torch.no_grad()
def d1(model, s, norm, seed):
    out = {}
    batch = [conditions(s)]
    for t in TS:
        g = torch.Generator('cuda').manual_seed(seed)
        ys = noisy_state(s['label'], s['y'], torch.tensor(t, device='cuda'), norm['static'], g)[0]
        yo = [noisy_state(o['label'], o['y'], torch.tensor(t, device='cuda'), norm['object'], g)[0] for o in s['objects']]
        with autocast():
            _, vel, obj = model(batch, ys[None], [yo], torch.tensor([t], device='cuda'))
        hat = branches(s, ys + (1 - t) * vel[0], [y + (1 - t) * o[1] for y, o in zip(yo, obj[0])])
        noisy = branches(s, ys, yo)
        for name, (label, raw, x) in hat.items():
            m = label == 1
            if not m.any():
                continue
            st = norm[name]
            y1 = clean_target(label, raw, st)[m]
            r = clean_errors(x[m], y1, raw[m], st)
            r.update(code_mse_mean_baseline=float(y1[:, 3:].pow(2).mean()), offset_centre_m=float((raw[m, :3] * VOX).norm(dim=1).mean()))
            if t >= 0.25:
                simple = clean_errors(noisy[name][2][m] / t, y1, raw[m], st)
                r.update(code_mse_yt_over_t=simple['code_mse'], offset_yt_over_t_m=simple['offset_m'])
            out.setdefault(name, {})[str(t)] = r
    return out


@torch.no_grad()
def d2(model, s, norm, seed, steps=50):
    """the sampler of flow.sample with records along the way -> (statistics, final result)."""
    batch = [conditions(s)]
    g = torch.Generator('cuda').manual_seed(seed)
    noise = lambda shape: torch.randn(*shape.tolist(), Y_C, device='cuda', generator=g)
    y = noise(s['shape'])[None]
    valid = [o['valid'][..., None] for o in s['objects']]
    yo = [noise(o['shape']) * m for o, m in zip(s['objects'], valid)]
    out = {}
    for i in range(steps + 1):
        t = i / steps
        with autocast():
            occ, vel, obj = model(batch, y, [yo], torch.tensor([t], device='cuda'))
        if i in TRAJ:
            lat = branches(s, y[0], yo)
            vb = branches(s, vel[0], [o[1] for o in obj[0]])
            pb = branches(s, torch.sigmoid(occ[0])[..., None], [torch.sigmoid(o[0])[..., None] for o in obj[0]])
            for name, (label, raw, x) in lat.items():
                st = norm[name]
                hat = x + (1 - t) * vb[name][2]
                for cls, value in [('occupied', 1), ('free', 0), ('unknown', -1)]:
                    m = label == value
                    if not m.any():
                        continue
                    r = dict(latent_mean=float(x[m].mean()), latent_std=float(x[m].std(0).mean()), velocity_norm=float(vb[name][2][m].norm(dim=1).mean()),
                             occupancy_probability=float(pb[name][2][m].mean()), share_over_half=float((pb[name][2][m] >= 0.5).float().mean()),
                             clean_code_std=float(hat[m][:, 3:].std(0).mean()))
                    if value == 1:
                        y1 = clean_target(label, raw, st)[m]
                        r.update(clean_errors(hat[m], y1, raw[m], st), code_mse_mean_baseline=float(y1[:, 3:].pow(2).mean()),
                                 teacher_code_std=float(y1[:, 3:].std(0).mean()), offset_centre_m=float((raw[m, :3] * VOX).norm(dim=1).mean()))
                    if value == 0:
                        r['clean_error_to_null'] = float(hat[m].pow(2).mean())
                    out.setdefault(name, {}).setdefault(cls, {})[f'{t:.2f}'] = r
        if i < steps:
            y = y + vel / steps
            yo = [(x + o[1] / steps) * m for x, o, m in zip(yo, obj[0], valid)]
    return out, dict(y=y[0], occ=occ[0], objects=[(x, o[0]) for x, o in zip(yo, obj[0])])


def decode_support(dec, s, result, norm, which, latent):
    """which(label, generated) -> bool support; latent 'gen' | 'teacher'; hard support, decoder opacity.
    -> (static parts, object gaussians, support dict)."""
    sup, parts, obj = {}, [], {}
    grids = [('static', s['lo'], s['shape'], s['label'], s['y'], result['y'], result['occ'], None)] + \
        [(o['inst'], o['lo'], o['shape'], o['label'], o['y'], y, occ, o['valid']) for o, (y, occ) in zip(s['objects'], result['objects'])]
    for key, lo, shape, label, raw, y, occ, valid in grids:
        st = norm['static' if key == 'static' else 'object']
        gen = torch.sigmoid(occ.reshape(-1)) >= THRESHOLD
        if valid is not None:
            gen &= valid.reshape(-1)
        keep = which(label.reshape(-1), gen)
        centres = grid_centres(lo, shape)[keep]
        values = y.reshape(-1, Y_C)[keep] if latent == 'gen' else clean_target(label.reshape(-1)[keep], raw.reshape(-1, Y_C)[keep], st)
        code, anchor = predicted_tokens(values, centres, st)
        sup[key] = (torch.floor(centres / VOX).long(), anchor)
        if not keep.any():
            continue
        g = dec(dec.static if key == 'static' else dec.object, code, anchor)
        if key == 'static':
            parts.append(g)
        else:
            obj[key] = g
    return parts, obj, sup


@torch.no_grad()
def d34(dec, M, data, s, norm, result, image_path):
    cur = {o['inst']: o['tokens']['current'] for o in s['objects']}
    scenes = dict(gen_gated=diffusion_scene(dec, s, result, norm, THRESHOLD),
                  gen_hard=decode_support(dec, s, result, norm, lambda l, g: g, 'gen'),
                  teach_gen=decode_support(dec, s, result, norm, lambda l, g: l == 1, 'gen'),
                  inter_gen=decode_support(dec, s, result, norm, lambda l, g: g & (l == 1), 'gen'),
                  inter_teach=decode_support(dec, s, result, norm, lambda l, g: g & (l == 1), 'teacher'),
                  teacher=token_scene(dec, s, *teacher_tokens(data.teacher)),
                  mono=token_scene(dec, s, s['evidence']['current'], cur))
    ctx = context_gaussians(dec, s['context'])
    cloud = lidar_map(data.sc)
    counts = {}
    for name, grids in [('static', [(s['label'], result['occ'], None)]),
                        ('object', [(o['label'], occ, o['valid']) for o, (_, occ) in zip(s['objects'], result['objects'])])]:
        c = np.zeros(6)
        for label, occ, valid in grids:
            gen = (torch.sigmoid(occ) >= THRESHOLD).reshape(-1)
            if valid is not None:
                gen &= valid.reshape(-1)
            l = label.reshape(-1)
            c += [int((gen & (l == 1)).sum()), int((gen & (l == 0)).sum()), int((gen & (l == -1)).sum()), int((~gen & (l == 1)).sum()), int(gen.sum()), int((l == 1).sum())]
        counts[name] = dict(zip(['intersection', 'extra_free', 'extra_unknown', 'missed', 'generated', 'teacher'], map(int, c)))
    rows, views = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
    for target in s['targets']:
        regions = region_masks(data, s['chunk'], s, target)
        show = target['t'] == mid and target['c'] in SHOW_CAMS
        for name, sc in scenes.items():
            img, depth, alpha, veh = render_method(dec, s, sc[0], sc[1], ctx, target)
            m = image_metrics(M, s, target, regions, img, depth, alpha, veh)
            for region in ['all', 'A', 'vehicle']:
                if region in m:
                    rows[name][region].append(m[region])
            if show:
                views[target['c']].append(torch.where(target['mask'][None], img, img * 0.35))
        if show:
            views[target['c']].append(target['image'])
    if views:
        cams = [c for c in SHOW_CAMS if c in views]
        save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), image_path, nrow=len(cams))
    render_ = {n: {r: {k: float(np.mean([a[k] for a in x if k in a])) for k in ['psnr', 'lpips', 'coverage', 'absrel']} for r, x in by.items()} for n, by in rows.items()}
    return dict(counts=counts, render=render_, geometry={n: geometry_metrics(cloud, s, sc[2]) for n, sc in scenes.items()},
                gaussians={n: int(sum(len(p[0]) for p in sc[0]) + sum(len(g[0]) for g in sc[1].values())) for n, sc in scenes.items()},
                columns=list(scenes))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    norm, dec, M = load_norm(), Decoders(), Metrics()
    picks = json.load(open(f'{RUN}/overfit_samples.json'))
    cache, samples = {}, []
    for p in picks:
        data = cache.setdefault(p['scene'], SceneData(p['scene']))
        samples.append((data, all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))))
    for step in sys.argv[1:]:
        model, t0, res = load_model(f'{RUN}/model_{step}.pt'), time.time(), []
        for n, (data, s) in enumerate(samples):
            rec = dict(sample=n, scene=s['scene'], chunk=s['chunk'], had_render_loss=n < 2, d1=d1(model, s, norm, 500 + n))
            rec['d2'], result = d2(model, s, norm, 100 + n)
            rec['d34'] = d34(dec, M, data, s, norm, result, f'{OUT}/step_{step}_sample{n}.png')
            res.append(rec)
            json.dump(res, open(f'{OUT}/step_{step}.json', 'w'))
            print('step', step, 'sample', n, f'{time.time() - t0:.0f}s', flush=True)
