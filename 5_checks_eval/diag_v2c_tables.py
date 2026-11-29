"""tables of diag_v2c.py -> results/v2_diag3/tables.md (per-sample region means, then mean over the group)."""
import glob, json
import numpy as np

OUT = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/results/v2_diag3'
items = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/nus_*.json'))]
assert len(items) == 5
L = []
for g, G in [('overfit (4)', [i for i in items if i['group'] == 'overfit']), ('val nus_0315', [i for i in items if i['group'] == 'val'])]:
    regions = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'A_vehicle', 'C_static', 'C_vehicle']
    L += [f'## {g}: LPIPS / PSNR', '| config | ' + ' | '.join(regions) + ' | accuracy | completeness |', '|' + '---|' * (len(regions) + 3)]
    for c in G[0]['configs']:
        cell = lambda r, k: np.mean([i['configs'][c]['regions'][r][k] for i in G if r in i['configs'][c]['regions']])
        geo = lambda k: np.mean([i['configs'][c]['geometry'][k] for i in G])
        L.append(f'| {c} | ' + ' | '.join(f"{cell(r, 'lpips'):.4f} / {cell(r, 'psnr'):.2f}" for r in regions) + f" | {geo('accuracy'):.3f} | {geo('completeness'):.3f} |")
    L.append('')
L += ['## support and generated-vs-teacher error on it']
for i in items:
    L.append(f"- {i['scene']} c{i['chunk']}: voxels {i['support_voxels']}; " + ', '.join(f"{k} median {v['median']:.3f} mean {v['mean']:.3f}" for k, v in i['errors'].items()) +
             f"; unchanged variant vs B+occ max diff {i['check_vs_B_occ']}, same gaussians {i['check_gaussians']}")
open(f'{OUT}/tables.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
