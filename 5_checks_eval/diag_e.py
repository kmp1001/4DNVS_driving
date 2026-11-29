"""E1-E3 (user 2026-11-29): teacher / student correspondence, direct prediction vs sampling, evidence-preserving
completion oracle. Nothing is trained; no cache is written.
  python diag_e.py e1                      (node with the stage-6 cache: per-chunk teachers of the sampled chunks are built
                                            in memory only)  samples: 4 overfit + 4 validation
  python diag_e.py e23 overfit 1500 3000   E2 on both overfit checkpoints, E3 on the last one; 4 overfit samples
  python diag_e.py e23 val 1000            E2 and E3 with the formal checkpoint (step 1000); 4 validation samples
E1: student = current-chunk mono tokens or retrieved history tokens inside the domain; teacher = per-chunk or global
multi-view teacher. Exact voxel overlap (both denominators); mutual nearest anchors within 0.25 / 0.5 m; for the pairs:
anchor distance, normalised code MSE and cosine (per-branch statistics), with the same numbers for randomly re-paired
teacher codes as the chance level; split by evidence confidence (high: >= 2 consistent views and none contradicting) and
by anchor distance. Static and vehicles separately, pairs pooled over samples.
E2: t = 0 single clean prediction y0 + v, the mean of 8 such predictions (seeds), and 50-step Euler; occupancy of every
variant from one forward at t = 1 on its clean estimate (as the sampler does). Teacher-occupied code MSE / offset,
occupancy precision / recall, renders with the generated support (gated) and with the TEACHER support (hard).
E3: A current evidence | B + history where no current token | C full diffusion | D reliable current evidence + diffusion
elsewhere | E reliable current and history + diffusion elsewhere. Reliable (inference information only): >= 2
consistent views and none contradicting; history additionally not contradicted by the current views (support >= 0).
Duplicate surfaces: a generated voxel (and, in E, a history token against current ones) is dropped if its anchor lies
within max(0.25 m, 0.05 d) of a preserved anchor, d = that token's observation depth."""
import json, os, sys, time
from diag_gen import decode_support
from quick_eval import *

OUT = f'{S9}/results/diag_e'
RUN = f'{S9}/results/sanity_final'
REGIONS_E = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'B_static', 'C_static', 'A_vehicle', 'B_vehicle', 'C_vehicle']


def sample_set(kind, norm):
    out, cache = [], {}
    if kind == 'overfit':
        for p in json.load(open(f'{RUN}/overfit_samples.json')):
            data = cache.setdefault(p['scene'], SceneData(p['scene']))
            out.append((data, all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))))
    else:
        for scene in VAL_ITEMS:
            data = SceneData(scene)
            out.append((data, val_item(data, norm)))
    return out


# ------------------------------------------------------------------------------------------------- E1
def pairs_of(S, T, stats, rng):
    """S, T: token dicts on the GPU (idx, anchor, code; S also ncons, nviol) -> counts and per-pair arrays."""
    high = ((S['ncons'] >= 2) & (S['nviol'] == 0)).cpu().numpy()
    out = dict(counts=dict(student=len(S['idx']), teacher=len(T['idx']), student_high=int(high.sum())), pairs={})
    if not len(S['idx']) or not len(T['idx']):
        return out
    zs = (S['code'] - stats['code_mean']) / stats['code_std']
    zt = (T['code'] - stats['code_mean']) / stats['code_std']
    a, b = S['anchor'].cpu().numpy(), T['anchor'].cpu().numpy()
    pos = lookup(T['idx'].long(), S['idx'].long()).cpu().numpy()
    i = np.nonzero(pos >= 0)[0]
    matches = dict(exact=(i, pos[i]))
    d_st, j_st = cKDTree(b).query(a, workers=-1)
    j_ts = cKDTree(a).query(b, workers=-1)[1]
    mutual = j_ts[j_st] == np.arange(len(a))
    for r in [0.25, 0.5]:
        i = np.nonzero(mutual & (d_st <= r))[0]
        matches[f'mnn_{r}'] = (i, j_st[i])
    for name, (i, j) in matches.items():
        if not len(i):
            continue
        x, y = zs[torch.from_numpy(i).cuda()], zt[torch.from_numpy(j).cuda()]
        shuffled = y[torch.from_numpy(rng.permutation(len(j))).cuda()]
        val = dict(distance=np.linalg.norm(a[i] - b[j], axis=1), code_mse=(x - y).pow(2).mean(1).cpu().numpy(),
                   cosine=F.cosine_similarity(x, y, dim=1).cpu().numpy(), chance_mse=(x - shuffled).pow(2).mean(1).cpu().numpy(),
                   chance_cosine=F.cosine_similarity(x, shuffled, dim=1).cpu().numpy(), mean_mse=y.pow(2).mean(1).cpu().numpy(), high=high[i])
        out['pairs'][name] = val
    return out


def run_e1():
    norm = load_norm()
    g0, vm, (mu, V) = load_g0(), load_object_model(OBJ_WEIGHTS).eval().requires_grad_(False), pca16()
    acc = defaultdict(lambda: dict(counts=defaultdict(int), pairs=defaultdict(lambda: defaultdict(list))))
    rng = np.random.default_rng(0)
    gpu = lambda t: {n: t[n].cuda() for n in ('idx', 'anchor', 'code')}
    for kind in ['overfit', 'val']:
        for data, s in sample_set(kind, norm):
            k = s['chunk']
            chunk_static = build_teacher(data.sc, 'static', g0, mu, V, [k])['static']
            chunk_object = build_teacher(data.sc, 'object', vm, mu, V, [k])['objects']
            grids = [('static', s['lo'], s['shape'], s['evidence']['current'], s['evidence']['history'], data.teacher['static'], chunk_static)] + \
                [('object', o['lo'], o['shape'], o['tokens']['current'], o['tokens']['history'], data.teacher['objects'].get(o['inst']), chunk_object.get(o['inst']))
                 for o in s['objects']]
            for branch, lo, shape, cur, his, glob_t, chunk_t in grids:
                student = {}
                for name, t in [('mono', cur), ('history', his)]:
                    inside = in_grid(t['idx'].long(), lo, shape)
                    student[name] = {n: x[inside] for n, x in t.items()}
                for sname, tname, t in [('mono', 'chunk', chunk_t), ('mono', 'global', glob_t), ('history', 'global', glob_t)]:
                    if t is None:
                        continue
                    t = gpu(t)
                    inside = in_grid(t['idx'].long(), lo, shape)
                    r = pairs_of(student[sname], {n: x[inside] for n, x in t.items()}, norm[branch], rng)
                    a = acc[f'{branch}|{sname} vs {tname}']
                    for n, v in r['counts'].items():
                        a['counts'][n] += v
                    for m, val in r['pairs'].items():
                        for n, v in val.items():
                            a['pairs'][m][n].append(v)
            print(kind, s['scene'], k, flush=True)
    res = {}
    for key, a in acc.items():
        c = a['counts']
        res[key] = dict(counts=dict(c), matches={})
        for m, val in a['pairs'].items():
            v = {n: np.concatenate(x) for n, x in val.items()}
            def summary(sel):
                if not sel.any():
                    return None
                return dict(pairs=int(sel.sum()), share_of_student=float(sel.sum() / max(c['student'], 1)), share_of_teacher=float(sel.sum() / max(c['teacher'], 1)),
                            distance_mean=float(v['distance'][sel].mean()), distance_median=float(np.median(v['distance'][sel])),
                            **{n: float(v[n][sel].mean()) for n in ['code_mse', 'cosine', 'chance_mse', 'chance_cosine', 'mean_mse']})
            every = np.ones(len(v['distance']), bool)
            res[key]['matches'][m] = dict(all=summary(every), high=summary(v['high']), low=summary(~v['high']),
                                          by_distance={f'{lo}-{hi}': summary((v['distance'] >= lo) & (v['distance'] < hi))
                                                       for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5)]})
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f'{OUT}/e1.json', 'w'), indent=1)


# ------------------------------------------------------------------------------------------------- E2 / E3
@torch.no_grad()
def at_end(model, s, y, yo):
    with autocast():
        occ, _, obj = model([conditions(s)], y[None], [yo], torch.ones(1, device='cuda'))
    return dict(y=y, occ=occ[0], objects=[(x, o[0]) for x, o in zip(yo, obj[0])])


@torch.no_grad()
def t0_predictions(model, s, seeds):
    """clean estimate y0 + v at t = 0, averaged over the noise seeds."""
    y_sum, o_sum = 0, [0] * len(s['objects'])
    for seed in seeds:
        g = torch.Generator('cuda').manual_seed(seed)
        noise = lambda shape: torch.randn(*shape.tolist(), Y_C, device='cuda', generator=g)
        y = noise(s['shape'])
        yo = [noise(o['shape']) * o['valid'][..., None] for o in s['objects']]
        with autocast():
            _, vel, obj = model([conditions(s)], y[None], [yo], torch.zeros(1, device='cuda'))
        y_sum = y_sum + (y + vel[0])
        o_sum = [acc + (x + p[1]) * o['valid'][..., None] for acc, x, p, o in zip(o_sum, yo, obj[0], s['objects'])]
    return y_sum / len(seeds), [x / len(seeds) for x in o_sum]


def label_metrics(s, result, norm):
    out = {}
    for name, grids in [('static', [(s['label'], s['y'], result['y'], result['occ'])]),
                        ('object', [(o['label'], o['y'], y, occ) for o, (y, occ) in zip(s['objects'], result['objects'])])]:
        if not grids:
            continue
        label = torch.cat([g[0].reshape(-1) for g in grids])
        raw = torch.cat([g[1].reshape(-1, Y_C) for g in grids])
        hat = torch.cat([g[2].reshape(-1, Y_C) for g in grids])
        occ = torch.cat([g[3].reshape(-1) for g in grids]) >= 0
        o, f = label == 1, label == 0
        if not o.any():
            continue
        st = norm[name]
        y1 = clean_target(label, raw, st)
        off = (hat * st['y_std'] + st['y_mean'])[:, :3].clamp(-0.5, 0.5)
        out[name] = dict(code_mse=float((hat - y1)[o][:, 3:].pow(2).mean()), mean_baseline=float(y1[o][:, 3:].pow(2).mean()),
                         offset_m=float(((off - raw[:, :3])[o] * VOX).norm(dim=1).mean()), centre_m=float((raw[o, :3] * VOX).norm(dim=1).mean()),
                         precision=float((occ & o).sum() / (occ & (o | f)).sum().clamp(min=1)), recall=float((occ & o).sum() / o.sum()))
    return out


@torch.no_grad()
def render_all(dec, M, data, s, scenes, ctx, regions):
    rows = {n: defaultdict(list) for n in scenes}
    for target, reg in zip(s['targets'], regions):
        for n, sc in scenes.items():
            img, depth, alpha, veh = render_method(dec, s, sc[0], sc[1], ctx, target)
            m = image_metrics(M, s, target, reg, img, depth, alpha, veh)
            for r in REGIONS_E:
                if r in m:
                    rows[n][r].append(m[r])
    return {n: {r: {k: float(np.mean([a[k] for a in x if k in a])) for k in ['psnr', 'lpips', 'coverage']} for r, x in by.items()} for n, by in rows.items()}


def suppress(anchor, kept_anchor, kept_depth):
    """mask of the anchors lying within tau(depth) of their nearest preserved anchor (duplicate surface)."""
    if not len(anchor) or not len(kept_anchor):
        return torch.zeros(len(anchor), dtype=torch.bool, device='cuda')
    d, j = cKDTree(kept_anchor.cpu().numpy()).query(anchor.cpu().numpy(), workers=-1)
    return torch.from_numpy(d).float().cuda() <= tau(kept_depth[torch.from_numpy(j).cuda()])


@torch.no_grad()
def preserving_scene(dec, s, result, norm, current, history, use_history):
    """reliable evidence kept as it is + generated voxels elsewhere. current / history: {'static' / instance: tokens}."""
    parts, obj, sup, counts = [], {}, {}, defaultdict(int)
    grids = [('static', s['lo'], s['shape'], result['y'], result['occ'], None)] + \
        [(o['inst'], o['lo'], o['shape'], y, occ, o['valid']) for o, (y, occ) in zip(s['objects'], result['objects'])]
    for key, lo, shape, y, occ, valid in grids:
        branch = 'static' if key == 'static' else 'object'
        head = dec.static if key == 'static' else dec.object
        sets = {}
        for name, t in [('current', current.get(key)), ('history', history.get(key) if use_history else None)]:
            if t is None:
                continue
            keep = in_grid(t['idx'].long(), lo, shape) & (t['ncons'] >= 2) & (t['nviol'] == 0)
            counts[f'{branch}_{name}_tokens'] += int(in_grid(t['idx'].long(), lo, shape).sum())
            if name == 'history' and 'support' in t:
                keep &= t['support'] >= 0
            sets[name] = {n: x[keep] for n, x in t.items() if n in ('idx', 'anchor', 'code', 'dist')}
        if 'history' in sets and 'current' in sets:
            dup = suppress(sets['history']['anchor'], sets['current']['anchor'], sets['current']['dist'])
            counts[f'{branch}_history_suppressed'] += int(dup.sum())
            sets['history'] = {n: x[~dup] for n, x in sets['history'].items()}
        for name, t in sets.items():
            counts[f'{branch}_{name}_preserved'] += len(t['idx'])
        kept = {n: torch.cat([t[n] for t in sets.values()]) for n in ('idx', 'anchor', 'code', 'dist')} if sets else None
        p = torch.sigmoid(occ.reshape(-1))
        gen = p >= THRESHOLD
        if valid is not None:
            gen &= valid.reshape(-1)
        centres = grid_centres(lo, shape)[gen]
        values = y.reshape(-1, Y_C)[gen]
        code, anchor = predicted_tokens(values, centres, norm[branch])
        dup = suppress(anchor, kept['anchor'], kept['dist']) if kept is not None else torch.zeros(len(anchor), dtype=torch.bool, device='cuda')
        counts[f'{branch}_generated'] += len(anchor)
        counts[f'{branch}_generated_suppressed'] += int(dup.sum())
        pieces, anchors, voxels = [], [], []
        if kept is not None and len(kept['idx']):
            pieces.append(token_gaussians(dec, head, kept)); anchors.append(kept['anchor']); voxels.append(kept['idx'].long())
        if (~dup).any():
            g = dec(head, code[~dup], anchor[~dup])
            g[2] = g[2] * p[gen][~dup].repeat_interleave(N_GS)
            pieces.append(g); anchors.append(anchor[~dup]); voxels.append(torch.floor(centres[~dup] / VOX).long())
        if not pieces:
            continue
        sup[key] = (torch.cat(voxels), torch.cat(anchors))
        if key == 'static':
            parts.append(merge(pieces))
        else:
            obj[key] = merge(pieces)
    sup.setdefault('static', (torch.zeros(0, 3, dtype=torch.long, device='cuda'), torch.zeros(0, 3, device='cuda')))
    return parts, obj, sup, dict(counts)


def unsupported(cloud, s, anchor):
    lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
    ref = cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)]
    X = anchor.cpu().numpy()
    return float((cKDTree(ref).query(X, distance_upper_bound=1.0, workers=-1)[0] > 1.0).mean()) if len(X) and len(ref) else None


def run_e23(kind, steps):
    norm, dec, M = load_norm(), Decoders(), Metrics()
    samples = sample_set(kind, norm)
    path = lambda st: f'{RUN}/model_{st}.pt' if kind == 'overfit' else f'{S9}/results/train/model_{st}.pt'
    os.makedirs(OUT, exist_ok=True)
    e2, e3, t0 = [], [], time.time()
    contexts = [(context_gaussians(dec, s['context']), [region_masks(data, s['chunk'], s, t) for t in s['targets']]) for data, s in samples]
    for step in steps:
        model = load_model(path(step))
        for n, ((data, s), (ctx, regions)) in enumerate(zip(samples, contexts)):
            results = {}
            for name, seeds in [('t0_single', [100 + n]), ('t0_mean8', list(range(100 + n, 108 + n)))]:
                results[name] = at_end(model, s, *t0_predictions(model, s, seeds))
            results['euler50'] = sample(model, [s], norm, 100 + n)[0]
            scenes = {}
            for name, r in results.items():
                scenes[name] = diffusion_scene(dec, s, r, norm, THRESHOLD)
                scenes[name + '|teacher_support'] = decode_support(dec, s, r, norm, lambda l, g: l == 1, 'gen')
            e2.append(dict(step=step, sample=n, scene=s['scene'], labels={k: label_metrics(s, r, norm) for k, r in results.items()},
                           render=render_all(dec, M, data, s, scenes, ctx, regions)))
            json.dump(e2, open(f'{OUT}/e2_{kind}.json', 'w'))
            print('E2', step, n, f'{time.time() - t0:.0f}s', flush=True)
            if step != steps[-1]:
                continue
            r = results['euler50']
            cur = {'static': s['evidence']['current'], **{o['inst']: o['tokens']['current'] for o in s['objects']}}
            his = {'static': s['evidence']['history'], **{o['inst']: o['tokens']['history'] for o in s['objects']}}
            vehicles = {o['inst']: o for o in s['objects']}
            D_ = preserving_scene(dec, s, r, norm, cur, his, False)
            E_ = preserving_scene(dec, s, r, norm, cur, his, True)
            scenes = dict(A=token_scene(dec, s, cur['static'], {i: cur[i] for i in vehicles}),
                          B=token_scene(dec, s, fuse(cur['static'], his['static'], s['lo'], s['shape']),
                                        {i: fuse(cur[i], his[i], o['lo'], o['shape']) for i, o in vehicles.items()}),
                          C=diffusion_scene(dec, s, r, norm, THRESHOLD), D=D_[:3], E=E_[:3],
                          teacher=token_scene(dec, s, *teacher_tokens(data.teacher)))
            cloud = lidar_map(data.sc)
            e3.append(dict(step=step, sample=n, scene=s['scene'], render=render_all(dec, M, data, s, scenes, ctx, regions),
                           gaussians={k: int(sum(len(p[0]) for p in v[0]) + sum(len(g[0]) for g in v[1].values())) for k, v in scenes.items()},
                           vehicle_gaussians={k: int(sum(len(g[0]) for g in v[1].values())) for k, v in scenes.items()},
                           unsupported={k: unsupported(cloud, s, v[2]['static'][1]) for k, v in scenes.items()},
                           geometry={k: geometry_metrics(cloud, s, v[2]) for k, v in scenes.items()}, counts=dict(D=D_[3], E=E_[3])))
            json.dump(e3, open(f'{OUT}/e3_{kind}.json', 'w'))
            print('E3', step, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'e1':
        run_e1()
    else:
        run_e23(sys.argv[2], sys.argv[3:])
