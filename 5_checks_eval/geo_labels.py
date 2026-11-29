"""Measurement before the geometry run (no training): what LiDAR ray evidence says about the teacher labels and the V2
generated voxels of the 5 samples, which metrics label-perfect predictors would reach, and how the multi-view (teacher)
depth compares with the camera LiDAR depth."""
import json
from geo import *
from diag_v2b import *

picks = json.load(open(f'{RUN}/overfit_samples.json'))
norm = load_norm()
out = {}
for p in picks + [dict(scene='nus_0315', chunk=2, seed=None)]:
    t0 = time.time()
    data = SceneData(p['scene'])
    s = val_item(data, norm) if p['seed'] is None else all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))
    name = f'{p["scene"]}_c{s["chunk"]}'
    rays = load_rays(data.sc)
    t1 = time.time()
    hit, pas = static_rays(data.sc, rays, s['lo'], s['shape'])
    ids = [o['inst'] for o in s['objects']]
    obj = object_rays(data.sc, rays, ids, {o['inst']: (o['lo'], o['shape']) for o in s['objects']})
    torch.cuda.synchronize()
    row = dict(ray_seconds=time.time() - t1, sweeps=len(rays))
    result = torch.load(f'{OUT}/sample_{name}.pt')
    h = result['use_history']
    cloud = lidar_map(data.sc)
    tree = cKDTree(cloud)
    for branch in ['static', 'object']:
        if branch == 'static':
            grids_ = [(s, result['occ'], hit, pas)]
        else:
            grids_ = [(o, occ, *obj[o['inst']]) for o, (_, occ) in zip(s['objects'], result['objects'])]
        if not grids_:
            continue
        cat = lambda f: torch.cat([f(*g) for g in grids_])
        cand = cat(lambda g, occ, hh, pp: candidates(g, h))
        label = cat(lambda g, *_: g['label'].reshape(-1))
        gen = cand & (cat(lambda g, occ, *_: torch.sigmoid(occ.reshape(-1))) >= THRESHOLD)
        free_s = cat(lambda g, *_: g['fix'][h]['free'].reshape(-1))
        H, P = cat(lambda g, occ, hh, pp: hh), cat(lambda g, occ, hh, pp: pp)
        parts = dict(hit=H >= 1, empty_pass3=(H == 0) & (P >= 3), empty_pass1_2=(H == 0) & (P >= 1) & (P < 3), unreached=(H == 0) & (P == 0))
        for set_, m in [('teacher_occupied', cand & (label == 1)), ('teacher_free', cand & (label == 0)), ('teacher_unknown', cand & (label == -1)),
                        ('v2_generated_unknown', gen & (label == -1)), ('v2_generated_occupied', gen & (label == 1)), ('student_reliable_free', cand & free_s)]:
            row[f'{branch}/{set_}'] = dict(n=int(m.sum()), **{k: float((m & v).sum() / m.sum().clamp(min=1)) for k, v in parts.items()})
    # label-perfect static predictors: kept evidence anchors + chosen voxel centres
    centres = grid_centres(s['lo'], s['shape'])
    cand, label = candidates(s, h), s['label'].reshape(-1)
    free_s = s['fix'][h]['free'].reshape(-1)
    H, P = hit, pas
    empty = (H == 0) & (P >= 3)
    keep_x = s['fix'][h]['tok']['anchor']
    teach = cand & (label == 1)
    sets = dict(teacher_occupied=teach, teacher_without_conflicts=teach & ~free_s & ~empty, lidar_hit=cand & (H >= 1),
                teacher_or_lidar=((teach & ~empty) | (cand & (H >= 1))) & ~free_s)
    tcount = int(len(data.teacher['static']['idx']) and (label == 1).sum())
    for nm, m in sets.items():
        X = torch.cat([keep_x, centres[m]])
        sup = dict(static=(torch.floor(X / VOX).long(), X))
        geo = geometry_metrics(cloud, s, sup)
        lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
        ref = cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)]
        geo['unsupported'] = 1 - lidar_share(cKDTree(ref), X.cpu().numpy(), 1.0)
        geo.update(teacher_nonkeep_recall=float((m & teach).sum() / teach.sum()), voxels=int(len(X)), over_teacher_voxels=float(len(X) / (label == 1).sum()))
        row[f'oracle/{nm}'] = geo
    # multi-view depth against camera LiDAR depth, per distance
    ratio, z = [], []
    for k in data.chunks:
        for t in data.sc.chunks[k]:
            for c in range(6):
                v = data.target(k, t, c)
                D = data.mv_view(k, t, c)
                m = (v['lidar'] > 0) & (v['lidar'] < 80) & (data.sc.seg(t, c).cuda() != SEG_SKY)
                ratio.append(D[m] / v['lidar'][m]); z.append(v['lidar'][m])
    ratio, z = torch.cat(ratio), torch.cat(z)
    for a, b in [(0, 10), (10, 20), (20, 40), (40, 80)]:
        m = (z >= a) & (z < b)
        r = ratio[m].float()
        r = r[::max(len(r) // 1000000, 1)]
        row[f'mv_depth/{a}-{b}m'] = dict(pixels=int(m.sum()), ratio_p10=float(r.quantile(0.1)), ratio_median=float(r.median()), ratio_p90=float(r.quantile(0.9)),
                                         within_tau=float((((ratio[m] - 1).abs() * z[m]) <= tau(z[m])).float().mean()))
    row['seconds'] = time.time() - t0
    out[name] = row
    json.dump(out, open(f'{S9}/results/geo_checks/ray_labels.json', 'w'), indent=1)
    print(name, json.dumps(row), flush=True)
