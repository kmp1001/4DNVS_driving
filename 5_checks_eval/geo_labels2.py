"""Follow-up of geo_labels.py: the same with a tolerance around LiDAR returns. near = a static return within r voxels
(Chebyshev) of the voxel; empty = not near and crossed by >= K rays; unreached = neither."""
import json
from geo import *
from diag_v2b import *

picks = json.load(open(f'{RUN}/overfit_samples.json'))
norm = load_norm()
out = {}
for p in picks + [dict(scene='nus_0315', chunk=2, seed=None)]:
    data = SceneData(p['scene'])
    s = val_item(data, norm) if p['seed'] is None else all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))
    name = f'{p["scene"]}_c{s["chunk"]}'
    rays = load_rays(data.sc)
    n = s['shape'].tolist()
    big_lo, big_shape = s['lo'] - 2, s['shape'] + 4
    hit_b, pas_b = static_rays(data.sc, rays, big_lo, big_shape)
    crop = lambda x: x.reshape(big_shape.tolist())[2:-2, 2:-2, 2:-2]
    hit, pas = crop(hit_b), crop(pas_b)
    torch.save(dict(hit=hit.cpu(), pas=pas.cpu(), near={r: crop(F.max_pool3d((hit_b.reshape(big_shape.tolist()) > 0).float()[None, None], 2 * r + 1, 1, r)[0, 0].reshape(-1)).cpu() > 0 for r in (1, 2)}),
               f'{S9}/results/geo_checks/rays_{name}.pt')
    result = torch.load(f'{OUT}/sample_{name}.pt')
    h = result['use_history']
    cand, label = candidates(s, h), s['label'].reshape(-1)
    gen = cand & (torch.sigmoid(result['occ'].reshape(-1)) >= THRESHOLD)
    free_s = s['fix'][h]['free'].reshape(-1)
    centres = grid_centres(s['lo'], s['shape'])
    keep_x = s['fix'][h]['tok']['anchor']
    cloud = lidar_map(data.sc)
    lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
    ref = cKDTree(cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)])
    row = {}
    for r in (1, 2):
        near = crop(F.max_pool3d((hit_b.reshape(big_shape.tolist()) > 0).float()[None, None], 2 * r + 1, 1, r)[0, 0].reshape(-1)).reshape(-1) > 0
        for K in (1, 3):
            empty = ~near & (pas.reshape(-1) >= K)
            unreached = ~near & ~empty
            parts = dict(near=near, empty=empty, unreached=unreached)
            key = f'r{r}_K{K}'
            for set_, m in [('teacher_occupied', cand & (label == 1)), ('teacher_unknown', cand & (label == -1)), ('teacher_free', cand & (label == 0)),
                            ('v2_generated_unknown', gen & (label == -1))]:
                row[f'{key}/{set_}'] = dict(n=int(m.sum()), **{k: float((m & v).sum() / m.sum().clamp(min=1)) for k, v in parts.items()})
            positive = cand & ((hit.reshape(-1) >= 1) | ((label == 1) & ~empty)) & ~free_s
            X = torch.cat([keep_x, centres[positive]])
            geo = geometry_metrics(cloud, s, dict(static=(None, X)))
            geo['unsupported'] = 1 - lidar_share(ref, X.cpu().numpy(), 1.0)
            teach = cand & (label == 1)
            geo.update(positives=int(positive.sum()), positives_over_teacher=float(len(X) / (label == 1).sum()),
                       teacher_recall_if_conflicts_predicted_empty=float((positive & teach).sum() / teach.sum()),
                       teacher_recall_if_conflicts_predicted_occupied=float((teach & (positive | empty | free_s)).sum() / teach.sum()))
            X = torch.cat([keep_x, centres[positive | (teach & (empty | free_s))]])
            geo.update({f'with_conflicts_{k}': v for k, v in geometry_metrics(cloud, s, dict(static=(None, X))).items()},
                       with_conflicts_unsupported=1 - lidar_share(ref, X.cpu().numpy(), 1.0))
            row[f'{key}/oracle'] = geo
    out[name] = row
    json.dump(out, open(f'{S9}/results/geo_checks/ray_tolerance.json', 'w'), indent=1)
    print(name, 'done', flush=True)
mean = lambda key, k: float(np.mean([out[n][key][k] for n in list(out)[:4]]))
for key in out[list(out)[0]]:
    print(key, 'overfit mean', {k: round(mean(key, k), 3) for k in out[list(out)[0]][key]}, '\n   nus_0315', {k: round(v, 3) for k, v in out[list(out)[4]][key].items()})
