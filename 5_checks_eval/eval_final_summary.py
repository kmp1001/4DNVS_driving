"""tables of eval_final.py -> results/pipe_final/summary.md. Region values: mean over a chunk's target views, then mean over
chunks (a chunk without the region is left out). Paired counts: chunks in which the first configuration is better."""
import glob, json
import numpy as np

D = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/results/pipe_final'
items = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/nus_*.json'))]
assert len(items) == 37, len(items)
CFG = list(items[0]['render'])
REG = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'new', 'covered']
L = [f'# final Feature Diffusion localisation: {len(items)} validation chunks of {len({i["scene"] for i in items})} scenes', '']


def table(head, rows):
    L.extend(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows] + [''])


def values(group, cfg, region, key):
    return [i['render'][cfg][region][key] for i in group if region in i['render'][cfg]]


for key, d in [('lpips', 4), ('psnr', 2), ('coverage', 3)]:
    L.append(f'## {key}')
    table(['config'] + REG, [[c] + [f"{np.mean(values(items, c, r, key)):.{d}f}" for r in REG] for c in CFG])
L.append('chunks per region: ' + ', '.join(f'{r} {len(values(items, "B", r, "lpips"))}' for r in REG))
px = {r: sum(i['pixels'].get(r, 0) for i in items) for r in REG}
L.extend(['pixel share of all evaluated pixels: ' + ', '.join(f'{r} {px[r] / px["all"]:.3f}' for r in REG), ''])
L.append('## paired (first better than second): LPIPS difference first - second (negative = first better), chunks better, scenes better; PSNR difference dB')
rows = []
for a, b in [('teacher_5000', 'pred_5000'), ('teacher_5000', 'teacher_1000'), ('teacher_latent', 'teacher_5000'), ('teacher_5000', 'B'),
             ('pred_5000', 'B'), ('teacher_latent', 'B'), ('teacher_1000', 'B')]:
    for r in REG:
        both = [i for i in items if r in i['render'][a] and r in i['render'][b]]
        diff = np.array([i['render'][a][r]['lpips'] - i['render'][b][r]['lpips'] for i in both])
        psnr = np.mean([i['render'][a][r]['psnr'] - i['render'][b][r]['psnr'] for i in both])
        scenes = sorted({i['scene'] for i in both})
        better = sum(np.mean([x for x, i in zip(diff, both) if i['scene'] == s]) < 0 for s in scenes)
        rows.append([f'{a} vs {b}', r, f'{diff.mean():+.4f}', f'{(diff < 0).sum()}/{len(diff)}', f'{better}/{len(scenes)}', f'{psnr:+.2f}'])
table(['pair', 'region', 'dLPIPS', 'chunks', 'scenes', 'dPSNR'], rows)
L.append('## by chunk order (LPIPS all / new / C)')
orders = sorted({i['chunk_order'] for i in items})
table(['config'] + [f'chunk #{o} (n={sum(i["chunk_order"] == o for i in items)})' for o in orders],
      [[c] + [' / '.join(f"{np.mean(values([i for i in items if i['chunk_order'] == o], c, r, 'lpips')):.3f}" for r in ['all', 'new', 'C']) for o in orders] for c in CFG])
L.append('## per scene (LPIPS all / A / C / new)')
scenes = sorted({i['scene'] for i in items})
table(['scene'] + CFG, [[s] + [' / '.join(f"{np.mean(values([i for i in items if i['scene'] == s], c, r, 'lpips')):.3f}" for r in ['all', 'A', 'C', 'new']) for c in CFG]
                        for s in scenes])
L.append('## generated vs teacher variables on teacher voxels outside keep (voxel-weighted)')
rows = []
for n in ['teacher_1000', 'teacher_5000']:
    x = [i['latent'][n] for i in items if i['latent'][n]]
    w = np.array([e['voxels'] for e in x])
    rows.append([n, int(w.sum()), f"{(w * [e['offset_error_m'] for e in x]).sum() / w.sum():.4f}", f"{(w * [e['code_mse_normalised'] for e in x]).sum() / w.sum():.3f}"])
table(['config', 'voxels', 'offset error m', 'code MSE (normalised)'], rows)
L.append('## support outside keep (summed over chunks), teacher labels for description only')
rows = []
for n in ['pred', 'teacher']:
    for b in ['static', 'object']:
        c = {k: sum(i['support'][n].get(f'{b}/{k}', 0) for i in items) for k in ['generated', 'occupied', 'unknown', 'free']}
        g = max(c['generated'], 1)
        rows.append([n, b, c['generated'], f"{c['occupied'] / g:.3f}", f"{c['unknown'] / g:.3f}", f"{c['free'] / g:.3f}"])
table(['support', 'branch', 'voxels', 'teacher occupied', 'unknown', 'free'], rows)
L.append('## Gaussians per chunk and static LiDAR geometry (mean)')
table(['config', 'gaussians', 'completeness', 'accuracy'], [[c, f"{np.mean([i['gaussians'][c] for i in items]):.0f}",
      *[f"{np.nanmean([i['lidar'][c][k] for i in items]):.3f}" for k in ['completeness', 'accuracy']]] for c in CFG])
old = {(i['scene'], i['chunk']): i for i in (json.load(open(f)) for f in glob.glob(f'{D}/../pipe_eval_5000/nus_*.json'))}
L.append('## check against the earlier 5000-step evaluation (default kernels): mean LPIPS new - earlier')
table(['config', 'earlier name'] + REG[:6], [[c, e] + [f"{np.mean([i['render'][c][r]['lpips'] - old[(i['scene'], i['chunk'])]['render'][e][r]['lpips'] for i in items if r in i['render'][c]]):+.4f}"
                                                  for r in REG[:6]] for c, e in [('B', 'B'), ('pred_5000', 'pipeline')]])
open(f'{D}/summary.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
