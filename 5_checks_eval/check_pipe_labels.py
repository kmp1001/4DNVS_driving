"""Smoke check a): pipeline.attach_empty (cached scene volume) against the r2_K3 rule recomputed per domain by the
tolerance job (results/geo_checks/rays_<sample>.pt): empty = ~near[2] & pas >= 3."""
import json
from pipeline import *

picks = json.load(open(f'{S9}/results/v2_overfit/overfit_samples.json')) + [dict(scene='nus_0315', chunk=2, seed=None)]
out = {}
for p in picks:
    data = SceneData(p['scene'])
    k, shape = p['chunk'], torch.tensor(DOMAIN)
    lo = ego_domain(data.sc, k) if p['seed'] is None else choose_domain(data, k, np.random.default_rng(p['seed']))[0]
    s = attach_empty(dict(lo=lo, shape=shape, objects=[]), load_empty(p['scene']))
    name = f'{p["scene"]}_c{k}'
    r = torch.load(f'{S9}/results/geo_checks/rays_{name}.pt')
    near, pas = r['near'][2].reshape(DOMAIN).cuda(), r['pas'].reshape(DOMAIN).cuda()
    old, new = ~near & (pas >= 3), s['lidar_empty']
    diff = old != new
    out[name] = dict(voxels=old.numel(), old_empty=int(old.sum()), new_empty=int(new.sum()), differ=int(diff.sum()),
                     old_only=int((old & ~new).sum()), new_only=int((new & ~old).sum()), differ_near_in_domain=int((diff & near).sum()),
                     differ_by_z_layer=diff.sum((0, 1)).tolist(), differ_old_pas_1to5=int((diff & (pas >= 1) & (pas <= 5)).sum()),
                     differ_old_pas_quantiles=pas[diff].float().quantile(torch.tensor([0.1, 0.5, 0.9], device='cuda')).tolist() if diff.any() else [])
    print(name, out[name], flush=True)
json.dump(out, open(f'{S9}/results/pipe_smoke/label_check.json', 'w'), indent=1)
