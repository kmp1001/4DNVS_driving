"""Before designing the geometry supervision: how far can reliable observed depth reach? No training.
Supervision views of a scene = the multi-view depth of every camera and keyframe of every cached chunk (labels only).
Reliable pixel = stride-4 non-sky pixel whose 3D point is seen on a surface by >= 1 OTHER view and by at least as many
other views as see through it. 1) agreement of all / reliable pixels with the camera LiDAR depth; 2) for the saved V2
samples: generated teacher-unknown static voxels split into seen-through (>= 1 or >= 3 views, voxel-centre test on
reliable pixels), on a surface only, and reached by no reliable view; LiDAR-map accuracy of each part."""
import json
from diag_v2b import *

picks = json.load(open(f'{RUN}/overfit_samples.json'))
norm = load_norm()
out = {}
for n, p in enumerate(picks + [dict(scene='nus_0315', chunk=2, seed=None)]):
    data = SceneData(p['scene'])
    s = val_item(data, norm) if p['seed'] is None else all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))
    views = []
    for k in data.chunks:
        for t in data.sc.chunks[k]:
            for c in range(6):
                v = data.target(k, t, c)
                D = data.mv_view(k, t, c)
                views.append(dict(w2c=v['w2c'], K=v['K'], depth=D, valid=data.sc.seg(t, c).cuda() != SEG_SKY, lidar=v['lidar']))
    tup = [(v['w2c'], v['K'], v['depth'], v['valid']) for v in views]
    agree = dict(all=[0, 0], reliable=[0, 0])
    for j, v in enumerate(views):
        sel = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
        sel[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE] = True
        lid = (v['lidar'] > 0) & (v['lidar'] < 80) & v['valid']
        vv, uu = ((sel | lid) & v['valid']).nonzero(as_tuple=True)
        X = unproject_pixels(vv, uu, v['depth'][vv, uu], v['w2c'], v['K'])
        surf, front = visibility_votes(X, tup[:j] + tup[j + 1:])
        rel = (surf >= 1) & (surf >= front)
        m = torch.zeros_like(sel)
        m[vv[rel], uu[rel]] = True
        v['reliable'] = m & sel
        for name, mask in [('all', lid), ('reliable', lid & m)]:
            d, z = v['depth'][mask], v['lidar'][mask]
            agree[name][0] += int(((d - z).abs() <= tau(z)).sum()); agree[name][1] += int(mask.sum())
    # voxel-centre test: dilate each reliable stride-4 pixel to its 4x4 cell so that centres can project onto it
    rviews = []
    for v in views:
        m = F.max_pool2d(v['reliable'][None, None].float(), STRIDE + 1, 1, STRIDE // 2)[0, 0, :H_, :W_] > 0.5
        rviews.append((v['w2c'], v['K'], v['depth'], m & v['valid']))
    result = torch.load(f'{OUT}/sample_{p["scene"]}_c{s["chunk"]}.pt')
    h = result['use_history']
    centres = grid_centres(s['lo'], s['shape'])
    surf, front = visibility_votes(centres, rviews, half=VOX / 2)
    gen = candidates(s, h) & (torch.sigmoid(result['occ'].reshape(-1)) >= THRESHOLD)
    label = s['label'].reshape(-1)
    cloud = cKDTree(lidar_map(data.sc))
    acc = lambda m: lidar_share(cloud, centres[m].cpu().numpy(), 0.5)
    parts = dict(seen_through_3=front >= 3, seen_through_1_2=(front >= 1) & (front < 3), surface_only=(front == 0) & (surf >= 1),
                 unreached=(front == 0) & (surf == 0))
    row = dict(agree_with_lidar={k: dict(share=a / max(b, 1), pixels=b) for k, (a, b) in agree.items()}, views=len(views))
    for name, sel in [('generated_unknown', gen & (label == -1)), ('generated_occupied', gen & (label == 1)), ('teacher_occupied_nonkeep', candidates(s, h) & (label == 1)),
                      ('unknown_candidates', candidates(s, h) & (label == -1))]:
        row[name] = dict(n=int(sel.sum()), **{k: dict(share=float((sel & v).sum() / sel.sum()), lidar_0p5=acc(sel & v)) for k, v in parts.items()})
    out[f'{p["scene"]}_c{s["chunk"]}'] = row
    print(p['scene'], s['chunk'], json.dumps(row), flush=True)
    json.dump(out, open(f'{S9}/results/geo_checks/feasibility.json', 'w'), indent=1)
