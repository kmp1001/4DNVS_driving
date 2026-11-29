"""V2 localisation diagnostic (user 2026-11-29). Nothing is trained; the final V2 weights (step 3000), the 4 overfit
samples and the validation sample nus_0315, same seeds as the V2 evaluation, deterministic kernels.
Every sample is sampled ONCE (saved); every configuration below is the same saved result with some generated voxels removed
(their occupancy logit set to -100) and then flow.completed_scene, i.e. the V2 rule. Teacher labels are used for the
diagnosis only.
  1  generated voxels (not keep, not padding, sigmoid >= threshold) in teacher occupied / unknown / free, static / object
  2  B | B+occ | B+unknown | B+free | V2 without unknown | V2 without student reliable free | V2
  3  thresholds 0.5 / 0.7 / 0.9 / 0.95, calibration of the occupancy score over ALL candidate voxels, AUC
  4  (nus_0315, nus_0120) per-pixel alpha-blending weights at current-visible (A) pixels: depth of every Gaussian relative to
     the surface of B (median depth of the B-only compositing), Gaussian scale / opacity
  5  every sample re-sampled and compared; every configuration re-rendered a second time from the saved sample
  python diag_v2b.py N        N = 0..4: one sample per job / GPU (0-3 overfit, 4 nus_0315)
"""
import json, os, sys
from sklearn.metrics import roc_auc_score
from torchvision.utils import save_image
from quick_eval import *

OUT = f'{S9}/results/v2_diag2'
RUN = f'{S9}/results/v2_overfit'
LABELS = dict(occ=1, unknown=-1, free=0)
REG = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'A_vehicle', 'C_static', 'C_vehicle']
SPLITS_ = ['B', 'B+occ', 'B+unknown', 'B+free', 'V2-unknown', 'V2-studentfree', 'V2']
THRESHOLDS = [0.7, 0.9, 0.95]                                  # 0.5 is 'V2'
CONFIGS = SPLITS_ + [f'V2@{t}' for t in THRESHOLDS]
BINS = [0, .1, .3, .5, .7, .9, .95, 1.0001]
OCCLUSION = ['nus_0315', 'nus_0120']
N_PIX = 200


def grids(s, result):
    """(branch, grid dict, occupancy logits) of the static domain and every vehicle."""
    yield 'static', s, result['occ']
    for o, (_, occ) in zip(s['objects'], result['objects']):
        yield 'object', o, occ


def candidates(grid, h):
    """generated candidate voxels (flat): not keep, not padding."""
    gen = ~grid['fix'][h]['keep'].reshape(-1)
    return gen & grid['valid'].reshape(-1) if 'valid' in grid else gen


def allowed(name, label, student_free):
    if name == 'B':
        return torch.zeros_like(student_free)
    if name.startswith('B+'):
        return label == LABELS[name[2:]]
    if name == 'V2-unknown':
        return label != -1
    if name == 'V2-studentfree':
        return ~student_free
    return torch.ones_like(student_free)


def restrict(s, result, name):
    h = result['use_history']
    out = []
    for _, grid, occ in grids(s, result):
        ok = allowed(name, grid['label'].reshape(-1), grid['fix'][h]['free'].reshape(-1))
        out.append(torch.where(ok.reshape(occ.shape) | grid['fix'][h]['keep'].reshape(occ.shape), occ, torch.full_like(occ, -100.0)))
    return dict(result, occ=out[0], objects=[(y, o) for (y, _), o in zip(result['objects'], out[1:])])


def voxel_counts(s, result, threshold):
    h, c = result['use_history'], {}
    for branch, grid, occ in grids(s, result):
        label, free = grid['label'].reshape(-1), grid['fix'][h]['free'].reshape(-1)
        cand = candidates(grid, h)
        gen = cand & (torch.sigmoid(occ.reshape(-1)) >= threshold)
        row = dict(candidates=cand.sum(), generated=gen.sum(), teacher_occupied_candidates=(cand & (label == 1)).sum(), student_free=(gen & free).sum(),
                   conflict=(gen & free & (label == 1)).sum())
        row.update({n: (gen & (label == v)).sum() for n, v in LABELS.items()})
        for n, x in row.items():
            c[f'{branch}/{n}'] = c.get(f'{branch}/{n}', 0) + int(x)
    return c


def calibration(s, result):
    h = result['use_history']
    out = {}
    for branch in ['static', 'object']:
        parts = [(torch.sigmoid(occ.reshape(-1))[candidates(g, h)], g['label'].reshape(-1)[candidates(g, h)]) for b, g, occ in grids(s, result) if b == branch]
        if not parts:
            continue
        p, label = (torch.cat([x[n] for x in parts]).cpu().numpy() for n in range(2))
        hist = {n: np.histogram(p[label == v], BINS)[0].tolist() for n, v in LABELS.items()}
        known = label != -1
        auc = lambda sel: float(roc_auc_score(label[sel] == 1, p[sel])) if 0 < (label[sel] == 1).sum() < sel.sum() else None
        out[branch] = dict(bins=hist, auc_occupied_vs_free=auc(known), auc_occupied_vs_rest=auc(np.ones_like(known)))
    return out


def lidar_share(cloud_tree, X, radius):
    return float((cloud_tree.query(X, distance_upper_bound=radius, workers=-1)[0] <= radius).mean()) if len(X) else None


@torch.no_grad()
def render_config(dec, M, data, s, scene, ctx, cloud, image_views=None):
    """-> dict(regions: mean over targets per region, rows, gaussians, geometry)."""
    rows = []
    mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
    for target in s['targets']:
        img, depth, alpha, veh = render_method(dec, s, scene[0], scene[1], ctx, target)
        rows.append(image_metrics(M, s, target, target['regions'], img, depth, alpha, veh))
        if image_views is not None and target['t'] == mid and target['c'] in SHOW_CAMS:
            image_views[target['c']].append(torch.where(target['mask'][None], img, img * 0.35))
    regions = {}
    for r in REG:
        x = [row[r] for row in rows if r in row]
        if x:
            regions[r] = {k: float(np.mean([a[k] for a in x])) for k in ['lpips', 'psnr', 'coverage']} | dict(targets=len(x))
    parts, obj, sup = scene
    X = sup['static'][1].cpu().numpy()
    lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
    ref = cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)]
    geo = geometry_metrics(cloud, s, sup)
    geo['unsupported'] = 1 - lidar_share(cKDTree(ref), X, 1.0)
    # the static anchors outside the kept real evidence (what this configuration adds to B)
    n_keep = int(((s['fix'][True]['tok']['idx'].shape[0])))
    added = X[n_keep:]
    inner = cloud[((cloud >= lo) & (cloud < hi)).all(1)]
    geo['added_anchors'] = len(added)
    geo['added_accuracy'] = lidar_share(cKDTree(inner), added, 0.5)
    count = dict(static=int(sum(len(p[0]) for p in parts)), vehicle=int(sum(len(g[0]) for g in obj.values())))
    count['total'] = count['static'] + count['vehicle']
    return dict(regions=regions, rows=rows, gaussians=count, geometry=geo)


# ------------------------------------------------------------------------------------------------- occlusion
SOURCE = ['context', 'keep', 'occ', 'unknown', 'free']
POSITION = ['front', 'near', 'behind', 'no_B_surface']


def labelled_gaussians(dec, s, result, norm):
    """V2 Gaussians per grid with source (index into SOURCE) and student-free flag of every Gaussian."""
    h = result['use_history']
    res = []
    ys = [result['y']] + [y for y, _ in result['objects']]
    for (branch, grid, occ), y in zip(grids(s, result), ys):
        head = dec.static if branch == 'static' else dec.object
        g = grid_gaussians(dec, head, grid['fix'][h], y, occ, grid['lo'], grid['shape'], norm[branch], grid.get('valid'), THRESHOLD)[0]
        if g is None:
            res.append(None)
            continue
        gen = candidates(grid, h) & (torch.sigmoid(occ.reshape(-1)) >= THRESHOLD)
        label, free = grid['label'].reshape(-1)[gen], grid['fix'][h]['free'].reshape(-1)[gen]
        src = torch.full_like(label, SOURCE.index('free'), dtype=torch.long)
        src[label == 1], src[label == -1] = SOURCE.index('occ'), SOURCE.index('unknown')
        k = len(grid['fix'][h]['tok']['idx']) * N_GS
        src = torch.cat([src.new_full((k,), SOURCE.index('keep')), src.repeat_interleave(N_GS)])
        sf = torch.cat([free.new_zeros(k), free.repeat_interleave(N_GS)])
        assert len(src) == len(g[0])
        res.append((g, src, sf))
    return res


def gaussian_stats(labelled):
    """unweighted scale (largest axis, m) and effective opacity per source and branch."""
    out = {}
    for branch, items in [('static', labelled[:1]), ('object', labelled[1:])]:
        items = [x for x in items if x is not None]
        if not items:
            continue
        scale, op, src = (torch.cat(x).cpu().numpy() for x in zip(*[(g[3].amax(1), g[2], s_) for g, s_, _ in items]))
        for n, name in enumerate(SOURCE[1:], 1):
            sel = src == n
            if sel.any():
                out[f'{branch}/{name}'] = dict(n=int(sel.sum()), scale_median=float(np.median(scale[sel])), scale_p90=float(np.percentile(scale[sel], 90)),
                                               opacity_median=float(np.median(op[sel])), opacity_mean=float(op[sel].mean()),
                                               opacity_over_half=float((op[sel] > 0.5).mean()))
    return out


@torch.no_grad()
def occlusion(dec, s, result, labelled, ctx, rng):
    ctx_static, ctx_obj = ctx
    n_s, n_p = len(SOURCE), len(POSITION)
    acc = torch.zeros(4, n_s, n_p, dtype=torch.float64, device='cuda')       # sums of w, w*scale, w*opacity, w*footprint radius
    acc_sf = torch.zeros(n_p, dtype=torch.float64, device='cuda')            # w of generated Gaussians in student free
    tot = defaultdict(float)
    check_a = check_c = 0.0
    for target in s['targets']:
        parts, srcs, sfs = [], [], []
        add = lambda g, src, sf: (parts.append(g), srcs.append(src), sfs.append(sf))
        const = lambda g: (torch.zeros(len(g[0]), dtype=torch.long, device='cuda'), torch.zeros(len(g[0]), dtype=torch.bool, device='cuda'))
        if labelled[0] is not None:
            add(*labelled[0])
        for g in ctx_static:
            add(g, *const(g))
        objs = {i: (g, *const(g)) for i, g in ctx_obj.items()}
        objs.update({o['inst']: x for o, x in zip(s['objects'], labelled[1:]) if x is not None})
        for i, (g, src, sf) in objs.items():
            if target['poses'].get(i) is not None:
                add(place(g, *target['poses'][i]), src, sf)
        g, src, sf = merge(parts), torch.cat(srcs), torch.cat(sfs)
        r, alpha, meta = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=g[1], viewmats=target['w2c'][None],
                                       Ks=target['K'][None], width=W_, height=H_, render_mode='RGB+ED')
        op, m2, con, gid = meta['opacities'], meta['means2d'], meta['conics'], meta['gaussian_ids'].long()
        assert len(op) == len(gid) == len(m2)
        off, ids, tw = meta['isect_offsets'].flatten(), meta['flatten_ids'], meta['tile_width']
        z_all = g[0] @ target['w2c'][2, :3] + target['w2c'][2, 3]
        scale = g[3].amax(1)
        det = (con[:, 0] * con[:, 2] - con[:, 1] ** 2).clamp(min=1e-12)
        tr = (con[:, 0] + con[:, 2]) / det
        radius = ((tr + (tr * tr - 4 / det).clamp(min=0).sqrt()) / 2).sqrt()
        yx = target['regions']['A'].nonzero().cpu().numpy()
        if not len(yx):
            continue
        for y, x in yx[rng.choice(len(yx), min(N_PIX, len(yx)), replace=False)]:
            y, x = int(y), int(x)
            t = (y // 16) * tw + x // 16
            j = ids[int(off[t]):int(off[t + 1]) if t + 1 < len(off) else len(ids)].long()
            dx, dy = x + 0.5 - m2[j, 0], y + 0.5 - m2[j, 1]
            q = 0.5 * (con[j, 0] * dx * dx + con[j, 2] * dy * dy) + con[j, 1] * dx * dy
            al = (op[j] * torch.exp(-q)).clamp(max=0.999)
            use = (q >= 0) & (al >= 1 / 255)
            j, al = j[use], al[use].double()
            i = gid[j]
            after = torch.cumprod(1 - al, 0)
            w = al * torch.cat([after.new_ones(1), after[:-1]])[:len(al)]
            if len(w):
                check_a = max(check_a, abs(float(w.sum()) - float(alpha[0, y, x, 0])))
                check_c = max(check_c, float(((w[:, None] * g[1][i]).sum(0) - r[0, y, x, :3]).abs().max()))
            source, z = src[i], z_all[i]
            base = source <= SOURCE.index('keep')
            ab = al[base]
            after_b = torch.cumprod(1 - ab, 0)
            wb = ab * torch.cat([after_b.new_ones(1), after_b[:-1]])[:len(ab)]
            surface = bool(len(wb)) and float(wb.sum()) >= 0.5
            tot['pixels'] += 1
            if surface:
                D = float(z[base][int((torch.cumsum(wb, 0) < 0.5).sum())])
                tol = max(0.25, 0.05 * D)
                pos = torch.where(z < D - tol, 0, torch.where(z > D + tol, 2, 1))
                real = float(target['mv_depth'][y, x])
                tot['surface_pixels'] += 1
                tot['B_surface_matches_real_depth'] += float(abs(D - real) <= tol)
                tot['B_surface_in_front_of_real'] += float(D < real - tol)
                tot['B_weight_alone'] += float(wb.sum())
                tot['B_weight_in_V2'] += float(w[base].sum())
                front = float(w[(~base) & (pos == 0)].sum())
                near = float(w[(~base) & (pos == 1)].sum())
                tot['pixels_front_generated_over_half'] += float(front >= 0.5)
                tot['pixels_near_generated_over_half'] += float(near >= 0.5)
                tot['pixels_B_weight_below_half_of_alone'] += float(float(w[base].sum()) < 0.5 * float(wb.sum()))
            else:
                pos = torch.full_like(source, 3)
            key = source * n_p + pos
            for n, v in enumerate([w, w * scale[i], w * op[j], w * radius[j]]):
                acc[n].reshape(-1).index_add_(0, key, v.double())
            sfm = sf[i]
            acc_sf.index_add_(0, pos[sfm], w[sfm])
    a = acc.cpu().numpy()
    table = {}
    for pos_i, pname in enumerate(POSITION):
        pix = tot['surface_pixels'] if pos_i < 3 else tot['pixels'] - tot['surface_pixels']
        for si, sname in enumerate(SOURCE):
            w = a[0, si, pos_i]
            table[f'{pname}/{sname}'] = dict(weight_per_pixel=float(w / max(pix, 1)), scale=float(a[1, si, pos_i] / w) if w else None,
                                             opacity=float(a[2, si, pos_i] / w) if w else None, radius_px=float(a[3, si, pos_i] / w) if w else None)
    n, ns = tot['pixels'], max(tot['surface_pixels'], 1)
    summary_ = dict(pixels=int(n), surface_pixels=int(tot['surface_pixels']))
    summary_.update({k: tot[k] / ns for k in ['B_surface_matches_real_depth', 'B_surface_in_front_of_real', 'B_weight_alone', 'B_weight_in_V2',
                                              'pixels_front_generated_over_half', 'pixels_near_generated_over_half', 'pixels_B_weight_below_half_of_alone']})
    summary_['student_free_weight_per_pixel'] = {p: float(acc_sf[i]) / max(ns if i < 3 else n - tot['surface_pixels'], 1) for i, p in enumerate(POSITION)}
    return dict(summary=summary_, weights=table, check_alpha_max_error=check_a, check_color_max_error=check_c)


# -------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(OUT, exist_ok=True)
    norm, dec, M = load_norm(), Decoders(), Metrics()
    net = load_model(f'{RUN}/model_3000.pt')
    picks = json.load(open(f'{RUN}/overfit_samples.json'))
    todo = [('overfit', p['scene'], p['chunk'], p['seed'], 100 + n) for n, p in enumerate(picks)] + [('val', 'nus_0315', None, None, 100)]
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:6.1f}s]', *a, flush=True)
    for group, scene, chunk, aseed, seed in [todo[int(sys.argv[1])]]:
        data = SceneData(scene)
        s = val_item(data, norm) if group == 'val' else all_targets(data, assemble(data, chunk, np.random.default_rng(aseed), norm, render=True))
        name = f'{scene}_c{s["chunk"]}'
        result = sample(net, [s], norm, seed)[0]
        torch.save(result, f'{OUT}/sample_{name}.pt')
        again = sample(net, [s], norm, seed)[0]
        cloud, ctx = lidar_map(data.sc), context_gaussians(dec, s['context'])
        out = dict(group=group, scene=scene, chunk=s['chunk'], seed=seed, targets=len(s['targets']))
        pairs_ = [(result['y'], again['y']), (result['occ'], again['occ'])] + [(a[n], b[n]) for a, b in zip(result['objects'], again['objects']) for n in range(2)]
        out['resample_max_abs_diff'] = max(float((a - b).abs().max()) for a, b in pairs_)
        out['counts'] = {str(t): voxel_counts(s, result, t) for t in [THRESHOLD] + THRESHOLDS}
        out['calibration'] = calibration(s, result)
        json.dump(out, open(f'{OUT}/{name}.json', 'w'))
        log(name, 'sampled; resample diff', out['resample_max_abs_diff'])
        views = defaultdict(list)
        out['configs'] = {}
        scene_of = lambda cfg, r: completed_scene(dec, s, r if '@' in cfg else restrict(s, r, cfg), norm, float(cfg.split('@')[1]) if '@' in cfg else THRESHOLD)
        for cfg in CONFIGS:
            out['configs'][cfg] = render_config(dec, M, data, s, scene_of(cfg, result), ctx, cloud, None if '@' in cfg else views)
            json.dump(out, open(f'{OUT}/{name}.json', 'w'))
            log(name, cfg, 'A %.3f C %.3f' % (out['configs'][cfg]['regions']['A']['lpips'], out['configs'][cfg]['regions']['C']['lpips']))
        mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
        for target in s['targets']:
            if target['t'] == mid and target['c'] in views:
                views[target['c']].append(target['image'])
        cams = [c for c in SHOW_CAMS if c in views]
        save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), f'{OUT}/{name}_splits.png', nrow=len(cams))
        if scene in OCCLUSION:
            labelled = labelled_gaussians(dec, s, result, norm)
            out['gaussian_stats'] = gaussian_stats(labelled)
            out['occlusion'] = occlusion(dec, s, result, labelled, ctx, np.random.default_rng(0))
            json.dump(out, open(f'{OUT}/{name}.json', 'w'))
            log(name, 'occlusion', json.dumps(out['occlusion']['summary']), 'check', out['occlusion']['check_alpha_max_error'], out['occlusion']['check_color_max_error'])
        saved = torch.load(f'{OUT}/sample_{name}.pt')
        out['repeat'] = {}
        for cfg in CONFIGS:
            again = render_config(dec, M, data, s, scene_of(cfg, saved), ctx, cloud)
            first = out['configs'][cfg]
            diff = lambda k: max(abs(a[r][k] - b[r][k]) for a, b in zip(first['rows'], again['rows']) for r in a)
            out['repeat'][cfg] = dict(regions=again['regions'], gaussians=again['gaussians'], geometry=again['geometry'],
                                      per_target_max_abs_diff=dict(lpips=diff('lpips'), psnr=diff('psnr')))
            json.dump(out, open(f'{OUT}/{name}.json', 'w'))
        log(name, 'repeat', {c: v['per_target_max_abs_diff'] for c, v in out['repeat'].items()})
    log('done, peak', round(torch.cuda.max_memory_allocated() / 2**30, 1), 'GB')
