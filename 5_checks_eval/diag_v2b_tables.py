"""tables of diag_v2b.py -> results/v2_diag2/tables.md. Region values: mean over targets per sample, then mean over the 4
overfit samples; nus_0315 (validation) on its own."""
import glob, json
from collections import defaultdict
import numpy as np

S9 = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9'
OUT = f'{S9}/results/v2_diag2'
items = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/nus_*.json'))]
assert len(items) == 5 and all(len(i['repeat']) == len(i['configs']) for i in items), 'unfinished'
GROUPS = [('overfit (4)', [i for i in items if i['group'] == 'overfit']), ('val nus_0315', [i for i in items if i['group'] == 'val'])]
old = json.load(open(f'{S9}/results/v2_overfit/eval/step_3000.json'))['items'] + [json.load(open(f'{S9}/results/v2_overfit/val_nus0315.json'))]
old = {(i['scene'], i['chunk']): i for i in old}
CFG = list(items[0]['configs'])
L = []
add = L.append


def table(head, rows):
    add('| ' + ' | '.join(head) + ' |')
    add('|' + '---|' * len(head))
    for r in rows:
        add('| ' + ' | '.join(str(x) for x in r) + ' |')
    add('')


def mean(xs, d=3):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return f'{np.mean(xs):.{d}f}' if xs else '-'


def cell(group, cfg, region, key='lpips', d=3):
    return mean([i['configs'][cfg]['regions'].get(region, {}).get(key) for i in group], d)


add('# item 1: generated voxels (threshold 0.5, keep and padding excluded) by teacher label, summed over samples')
for gname, group in GROUPS:
    add(f'## {gname}')
    rows = []
    for branch in ['static', 'object']:
        c = {k: sum(i['counts']['0.5'].get(f'{branch}/{k}', 0) for i in group) for k in
             ['candidates', 'generated', 'occ', 'unknown', 'free', 'student_free', 'conflict', 'teacher_occupied_candidates']}
        share = lambda k: f"{c[k]} ({100 * c[k] / max(c['generated'], 1):.1f}%)"
        rows.append([branch, c['candidates'], c['generated'], share('occ'), share('unknown'), share('free'), share('student_free'), share('conflict'),
                     f"{c['occ'] / max(c['teacher_occupied_candidates'], 1):.3f}"])
    table(['branch', 'candidates', 'generated', 'teacher occupied', 'teacher unknown', 'teacher free', 'in student free', 'conflict', 'teacher recall'], rows)

add('# item 2 / 3: configurations (same saved sample)')
for gname, group in GROUPS:
    add(f'## {gname}: LPIPS / PSNR')
    regions = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'A_vehicle', 'C_static', 'C_vehicle']
    table(['config'] + regions, [[c] + [f"{cell(group, c, r)} / {cell(group, c, r, 'psnr', 2)}" for r in regions] for c in CFG])
    teacher = {id(i): old[(i['scene'], i['chunk'])]['method_gaussians']['teacher'] for i in group}
    table(['config', 'gaussians (M)', 'vehicle (k)', '/ teacher', 'completeness', 'accuracy', 'added static anchors (k)', 'accuracy of added', 'unsupported', 'coverage all'],
          [[c, mean([i['configs'][c]['gaussians']['total'] / 1e6 for i in group]), mean([i['configs'][c]['gaussians']['vehicle'] / 1e3 for i in group], 1),
            mean([i['configs'][c]['gaussians']['total'] / teacher[id(i)] for i in group], 2),
            *[mean([i['configs'][c]['geometry'][k] for i in group]) for k in ['completeness', 'accuracy']],
            mean([i['configs'][c]['geometry']['added_anchors'] / 1e3 for i in group], 1),
            *[mean([i['configs'][c]['geometry'][k] for i in group]) for k in ['added_accuracy', 'unsupported']], cell(group, c, 'all', 'coverage')] for c in CFG])

add('## per sample LPIPS A / C / all / vehicle')
table(['config'] + [f"{i['scene']} c{i['chunk']}" for i in items],
      [[c] + [' / '.join(f"{i['configs'][c]['regions'][r]['lpips']:.3f}" if r in i['configs'][c]['regions'] else '-' for r in ['A', 'C', 'all', 'vehicle'])
              for i in items] for c in CFG])

add('# item 3: occupancy threshold (counts summed over samples; static + object)')
for gname, group in GROUPS:
    add(f'## {gname}')
    rows = []
    for t in ['0.5', '0.7', '0.9', '0.95']:
        cfg = 'V2' if t == '0.5' else f'V2@{t}'
        for branch in ['static', 'object']:
            c = defaultdict(int)
            for i in group:
                for k, v in i['counts'][t].items():
                    if k.startswith(branch):
                        c[k.split('/')[1]] += v
            g = max(c['generated'], 1)
            rows.append([t, branch, c['generated'], f"{c['occ'] / max(c['teacher_occupied_candidates'], 1):.3f}", f"{100 * c['occ'] / g:.1f}%",
                         f"{100 * c['unknown'] / g:.1f}%", f"{100 * c['free'] / g:.1f}%", f"{100 * c['student_free'] / g:.2f}%"])
    table(['threshold', 'branch', 'generated', 'teacher recall', 'occupied share', 'unknown share', 'free share', 'student free share'], rows)
    add('score calibration over all candidate voxels (share of each sigmoid bin by teacher label)')
    for branch in ['static', 'object']:
        h = {k: np.sum([i['calibration'][branch]['bins'][k] for i in group if branch in i['calibration']], axis=0) for k in ['occ', 'unknown', 'free']}
        tot = sum(h.values())
        bins = ['0-0.1', '0.1-0.3', '0.3-0.5', '0.5-0.7', '0.7-0.9', '0.9-0.95', '0.95-1']
        table([f'{branch} score', 'voxels', 'occupied', 'unknown', 'free', 'occupied / (occupied + free)'],
              [[b, int(tot[n]), *[f'{100 * h[k][n] / max(tot[n], 1):.1f}%' for k in ['occ', 'unknown', 'free']],
                f"{h['occ'][n] / max(h['occ'][n] + h['free'][n], 1):.3f}"] for n, b in enumerate(bins)])
        for k in ['auc_occupied_vs_free', 'auc_occupied_vs_rest']:
            add(f"{branch} {k}: " + mean([i['calibration'][branch][k] for i in group if branch in i['calibration']]) +
                ' (per sample ' + ', '.join(str(None if i['calibration'][branch][k] is None else round(i['calibration'][branch][k], 3))
                                            for i in group if branch in i['calibration']) + ')')
        add('')

add('# item 4: occlusion at current-visible (A) pixels')
for i in items:
    if 'occlusion' not in i:
        continue
    o = i['occlusion']
    add(f"## {i['scene']} c{i['chunk']} ({i['group']})")
    add('summary ' + json.dumps({k: (v if not isinstance(v, float) else round(v, 4)) for k, v in o['summary'].items()}))
    add(f"check: max |alpha| error {o['check_alpha_max_error']:.2e}, max colour error {o['check_color_max_error']:.2e}")
    add('')
    f = lambda x, d=3: '-' if x is None else f'{x:.{d}f}'
    table(['position / source', 'weight per pixel', 'scale m', 'opacity', 'footprint px'],
          [[k, f(v['weight_per_pixel'], 4), f(v['scale']), f(v['opacity']), f(v['radius_px'], 2)] for k, v in o['weights'].items() if v['weight_per_pixel'] > 0])
    table(['all gaussians of V2: branch / source', 'n', 'scale median', 'scale p90', 'opacity median', 'opacity mean', 'opacity > 0.5'],
          [[k, v['n'], f(v['scale_median'], 4), f(v['scale_p90'], 4), f(v['opacity_median']), f(v['opacity_mean']), f(v['opacity_over_half'])]
           for k, v in i['gaussian_stats'].items()])

add('# item 5: repeatability')
table(['sample', 're-sample max |diff|', 'max per-target LPIPS diff (all configs)', 'max per-target PSNR diff', 'max diff of per-sample region mean LPIPS', 'same gaussian counts'],
      [[f"{i['scene']} c{i['chunk']}", f"{i['resample_max_abs_diff']:.2e}",
        f"{max(v['per_target_max_abs_diff']['lpips'] for v in i['repeat'].values()):.2e}",
        f"{max(v['per_target_max_abs_diff']['psnr'] for v in i['repeat'].values()):.2e}",
        f"{max(abs(v['regions'][r]['lpips'] - i['configs'][c]['regions'][r]['lpips']) for c, v in i['repeat'].items() for r in v['regions']):.2e}",
        all(v['gaussians'] == i['configs'][c]['gaussians'] for c, v in i['repeat'].items())] for i in items])
add('against the V2 evaluation (default kernels, L40S): per-sample mean LPIPS, new (deterministic) - old')
rows = []
for i in items:
    o = old[(i['scene'], i['chunk'])]
    for cfg, method in [('B', 'fusion'), ('V2', 'sampled')]:
        d = []
        for r in ['all', 'A', 'B', 'C', 'vehicle']:
            x = [row['regions'][r]['lpips'] for row in o['rows'] if row['method'] == method and r in row['regions']]
            d.append(f"{i['configs'][cfg]['regions'][r]['lpips'] - np.mean(x):+.4f}" if x else '-')
        g = i['configs'][cfg]['gaussians']['total'] - o['method_gaussians'][method]
        rows.append([f"{i['scene']} c{i['chunk']}", cfg, *d, g])
table(['sample', 'config', 'all', 'A', 'B', 'C', 'vehicle', 'gaussians diff'], rows)
open(f'{OUT}/tables.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
