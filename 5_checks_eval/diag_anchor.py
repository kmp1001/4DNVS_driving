"""how much of the teacher could an evidence anchor reach? On the 4 overfit samples: share of teacher-occupied voxels
that hold current / history evidence in the SAME voxel, and the normalised code MSE / offset error of that evidence
against the teacher (reference: mean baseline)."""
import json
from dataset import *
from flow import clean_target
RUN = f'{S9}/results/sanity_final'
norm, out, cache = load_norm(), [], {}
for p in json.load(open(f'{RUN}/overfit_samples.json')):
    data = cache.setdefault(p['scene'], SceneData(p['scene']))
    s = assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=False)
    rec = {}
    for name, grids in [('static', [s]), ('object', s['objects'])]:
        if not grids:
            continue
        label = torch.cat([g['label'].reshape(-1) for g in grids]); raw = torch.cat([g['y'].reshape(-1, 19) for g in grids])
        cur = torch.cat([g['current'].reshape(-1, CUR_C) for g in grids]); his = torch.cat([g['history'].reshape(-1, HIS_C) for g in grids])
        occ = label == 1
        y1 = clean_target(label, raw, norm[name])
        has_c = cur[:, K_PCA + 3] > 0
        has_h = ~has_c & (his[:, K_PCA + 3] > 0)
        r = dict(teacher_occupied=int(occ.sum()), mean_baseline=float(y1[occ][:, 3:].pow(2).mean()), centre_offset_m=float((raw[occ, :3] * VOX).norm(dim=1).mean()))
        for kind, has, grid in [('current', has_c, cur), ('history', has_h, his)]:
            m = occ & has
            r[f'{kind}_share_of_teacher'] = float(m.sum() / occ.sum())
            if m.any():
                r[f'{kind}_code_mse'] = float((grid[m][:, :K_PCA] - y1[m][:, 3:]).pow(2).mean())
                r[f'{kind}_offset_m'] = float(((grid[m][:, K_PCA:K_PCA + 3] - raw[m, :3]) * VOX).norm(dim=1).mean())
                r[f'{kind}_baseline_same_voxels'] = float(y1[m][:, 3:].pow(2).mean())
            r[f'{kind}_voxels_teacher_free_share'] = float((has & (label == 0)).sum() / max(int((has & (label >= 0)).sum()), 1))
        rec[name] = r
    out.append(rec)
json.dump(out, open(f'{S9}/results/diag_gen/anchor.json', 'w'), indent=1)
for name in ['static', 'object']:
    x = [r[name] for r in out if name in r]
    print('ANCHOR', name, {k: round(float(np.mean([a[k] for a in x if k in a])), 3) for k in x[0]})
