"""python eval_summary.py DIR -> DIR/summary.md: means over the evaluated scene-chunks (each chunk weighs the same),
support counts summed over chunks."""
import glob, json, sys
import numpy as np

D = sys.argv[1]
items = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/nus_*.json'))]
L = [f'# {D}: {len(items)} validation chunks of {len({i["scene"] for i in items})} scenes, support from {items[0]["support_source"]}', '']


def table(head, rows):
    L.extend(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows] + [''])


methods = list(items[0]['render'])
regions = ['all', 'A', 'B', 'C', 'static', 'vehicle']
rows = []
for m in methods:
    cells = []
    for r in regions:
        x = [i['render'][m][r] for i in items if r in i['render'][m]]
        cells.append(f"{np.mean([a['lpips'] for a in x]):.4f} / {np.mean([a['psnr'] for a in x]):.2f} / {np.mean([a['coverage'] for a in x]):.2f} (n={len(x)})")
    rows.append([m] + cells)
L.append('## rendering: LPIPS / PSNR / coverage')
table(['method'] + regions, rows)
L.append('## support (summed over chunks; non-keep voxels, teacher labels for evaluation only)')
rows = []
for b in ['static', 'object']:
    c = {k: sum(i['support'].get(f'{b}/{k}', 0) for i in items) for k in ['generated', 'teacher', 'hit_teacher', 'in_unknown', 'in_free', 'keep']}
    g = max(c['generated'], 1)
    rows.append([b, c['keep'], c['teacher'], c['generated'], f"{c['hit_teacher'] / max(c['teacher'], 1):.3f}", f"{c['hit_teacher'] / g:.3f}",
                 f"{c['in_unknown'] / g:.3f}", f"{c['in_free'] / g:.3f}", f"{c['generated'] / max(c['teacher'], 1):.2f}"])
table(['branch', 'keep', 'teacher non-keep', 'generated', 'teacher recall', 'share teacher', 'share unknown', 'share free', 'generated / teacher'], rows)
L.append('## static geometry against the LiDAR map (mean over chunks)')
table(['set', 'completeness', 'accuracy', 'unsupported', 'anchors'],
      [[n] + [f"{np.nanmean([i['lidar'][n][k] for i in items]):.3f}" for k in ['completeness', 'accuracy', 'unsupported']] +
       [f"{np.mean([i['lidar'][n]['anchors'] for i in items]):.0f}"] for n in items[0]['lidar']])
L.append('## Gaussians (mean per chunk) and time')
table(['method', 'gaussians', '/ teacher'], [[m, f"{np.mean([i['gaussians'][m] for i in items]):.0f}",
                                            f"{np.mean([i['gaussians'][m] / i['gaussians']['teacher'] for i in items]):.2f}"] for m in methods])
L.append(f"stage 1 {np.mean([i['geometry_seconds'] for i in items]):.2f} s, stage 2 {np.mean([i.get('feature_seconds', 0) for i in items]):.2f} s per chunk")
L.append('')
L.append('## per scene LPIPS all / A / C')
scenes = sorted({i['scene'] for i in items})
table(['scene'] + methods, [[s] + [' / '.join(f"{np.mean([i['render'][m][r]['lpips'] for i in items if i['scene'] == s and r in i['render'][m]]):.3f}" for r in ['all', 'A', 'C'])
                                     for m in methods] for s in scenes])
open(f'{D}/summary.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
