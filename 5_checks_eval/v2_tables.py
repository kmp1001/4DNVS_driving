"""V2 overfit evaluation tables against B, the F3 oracle (stage 1, same samples) and the user's acceptance list (CPU only). Same aggregation as stage 1:
per sample mean over its target views, then mean over the 4 samples. -> results/v2_overfit/tables.md, acceptance.json (+ validation nus_0315 if evaluated)"""
import json, os
import numpy as np

S9 = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9'
RUN = f'{S9}/results/v2_overfit'
NAMES = dict(sampled='V2', fusion='B', mono='mono', teacher='teacher')
mean = lambda x: float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else None
f3 = lambda x: '-' if x is None else f'{x:.3f}'
steps = [s for s in [1000, 2000, 3000] if os.path.exists(f'{RUN}/eval/step_{s}.json')]
evals = {s: json.load(open(f'{RUN}/eval/step_{s}.json')) for s in steps}


def per_sample(item, method, region, key):
    return mean([r['regions'][region][key] for r in item['rows'] if r['method'] == method and region in r['regions'] and key in r['regions'][region]])


def render(step, method, region, key='lpips'):
    return mean([per_sample(i, method, region, key) for i in evals[step]['items']])


def stat(step, group, method):
    return mean([i[group][method] for i in evals[step]['items']])


def geom(step, method, key):
    return mean([i['geometry'][method][key] for i in evals[step]['items']])


lines = []
rows = [('B', steps[-1], 'fusion'), ('mono', steps[-1], 'mono'), ('Teacher', steps[-1], 'teacher')] + [(f'V2 {s}', s, 'sampled') for s in steps]
for regions in [['all', 'A', 'B', 'C', 'static', 'vehicle'], ['A_static', 'B_static', 'C_static', 'A_vehicle', 'B_vehicle', 'C_vehicle']]:
    lines += ['| 方法 | ' + ' | '.join(regions) + ' |', '|---|' + '---|' * len(regions)]
    for name, s, m in rows:
        lines.append(f'| {name} | ' + ' | '.join(f"{f3(render(s, m, r))} / {render(s, m, r, 'psnr'):.2f} / {render(s, m, r, 'coverage'):.2f}" for r in regions) + ' |')
    lines.append('')
lines += ['（每格 LPIPS / PSNR / 覆盖率）', '', '| 方法 | 高斯总数 | 车辆高斯 | 高斯/Teacher | unsupported | completeness | accuracy |', '|---|---|---|---|---|---|---|']
for name, s, m in rows:
    g = stat(s, 'method_gaussians', m)
    lines.append(f"| {name} | {g / 1e6:.3f}M | {stat(s, 'method_vehicle_gaussians', m) / 1e3:.1f}k | {g / stat(s, 'method_gaussians', 'teacher'):.2f} | "
                 f"{f3(stat(s, 'unsupported', m))} | {f3(geom(s, m, 'completeness'))} | {f3(geom(s, m, 'accuracy'))} |")
lines += ['', '生成部分结构（V2，4 样本均值）:', '', '| 项 | ' + ' | '.join(str(s) for s in steps) + ' |', '|---|' + '---|' * len(steps)]
for key in evals[steps[-1]]['summary']['structure']:
    lines.append(f'| {key} | ' + ' | '.join(f"{evals[s]['summary']['structure'][key]:.4g}" for s in steps) + ' |')
lines += ['', '逐样本 LPIPS（all / A / C / vehicle）与高斯/Teacher:', '', '| 样本 | B | ' + ' | '.join(f'V2 {s}' for s in steps) + ' |', '|---|---|' + '---|' * len(steps)]
keyed = {s: {(i['scene'], i['chunk']): i for i in evals[s]['items']} for s in steps}
for k in sorted(keyed[steps[-1]]):
    cell = lambda s, m: ' / '.join(f3(per_sample(keyed[s][k], m, r, 'lpips')) for r in ['all', 'A', 'C', 'vehicle']) + \
        f" ({keyed[s][k]['method_gaussians'][m] / keyed[s][k]['method_gaussians']['teacher']:.2f}x)"
    lines.append(f"| {k[0]} c{k[1]} | {cell(steps[-1], 'fusion')} | " + ' | '.join(cell(s, 'sampled') for s in steps) + ' |')

# F3 oracle of stage 1 (same 4 samples, same aggregation) and the check that B is the same B
s1 = json.load(open(f'{S9}/results/v2_stage1/overfit.json'))
assert [(i['scene'], i['chunk'], i['targets']) for i in s1] == [(i['scene'], i['chunk'], len({(r['c'], r['t']) for r in i['rows']}))
                                                             for i in sorted(evals[steps[-1]]['items'], key=lambda x: [(a['scene'], a['chunk']) for a in s1].index((x['scene'], x['chunk'])))]
s1r = lambda m, r, k='lpips': mean([i['render'][m][r][k] for i in s1 if r in i['render'][m]])
s1m = lambda f: mean([f(i) for i in s1])
f3_stats = dict(gaussians=s1m(lambda i: i['gaussians']['F3']), ratio=s1m(lambda i: i['gaussians']['F3']) / s1m(lambda i: i['gaussians']['teacher']),
                unsupported=s1m(lambda i: i['unsupported']['F3']), completeness=s1m(lambda i: i['geometry']['F3']['completeness']),
                accuracy=s1m(lambda i: i['geometry']['F3']['accuracy']))
lines += ['', 'F3 oracle（第一阶段，同 4 样本；每格 LPIPS / PSNR / 覆盖率）:', '']
for regions in [['all', 'A', 'B', 'C', 'static', 'vehicle'], ['A_static', 'B_static', 'C_static', 'A_vehicle', 'B_vehicle', 'C_vehicle']]:
    lines += ['| 方法 | ' + ' | '.join(regions) + ' |', '|---|' + '---|' * len(regions)]
    lines.append('| F3 | ' + ' | '.join(f"{s1r('F3', r):.3f} / {s1r('F3', r, 'psnr'):.2f} / {s1r('F3', r, 'coverage'):.2f}" for r in regions) + ' |')
    lines.append('')
lines.append(f"F3: 高斯 {f3_stats['gaussians'] / 1e6:.3f}M, /Teacher {f3_stats['ratio']:.2f}, unsupported {f3_stats['unsupported']:.3f}, "
             f"completeness {f3_stats['completeness']:.3f}, accuracy {f3_stats['accuracy']:.3f}")
same_B = {r: [render(steps[-1], 'fusion', r), s1r('B', r)] for r in ['all', 'A', 'B', 'C', 'vehicle']}
lines.append('B 复核（本次评估 / 第一阶段）: ' + ', '.join(f'{r} {a:.4f}/{b:.4f}' for r, (a, b) in same_B.items()))

# validation sample nus_0315 (never trained on), final weights, against stage-1 B / F3 / teacher of the same sample
if os.path.exists(f'{RUN}/val_nus0315.json'):
    v = json.load(open(f'{RUN}/val_nus0315.json'))
    v1 = json.load(open(f'{S9}/results/v2_stage1/val.json'))[0]
    assert (v['scene'], v['chunk']) == (v1['scene'], v1['chunk'])
    regions = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'A_vehicle', 'C_static', 'C_vehicle']
    lines += ['', '验证样本 nus_0315（未参与训练；最终 V2 权重）:', '', '| 方法 | ' + ' | '.join(regions) + ' | 高斯/Teacher | unsupported | completeness | accuracy |',
              '|---|' + '---|' * (len(regions) + 4)]
    cell = lambda a, b: '-' if a is None else f'{a:.3f} / {b:.2f}'
    for name, m in [('B', 'fusion'), ('V2', 'sampled'), ('teacher', 'teacher')]:
        lines.append(f'| {name} | ' + ' | '.join(cell(per_sample(v, m, r, 'lpips'), per_sample(v, m, r, 'psnr')) for r in regions) +
                     f" | {v['method_gaussians'][m] / v['method_gaussians']['teacher']:.2f} | {f3(v['unsupported'][m])} | {f3(v['geometry'][m]['completeness'])} | {f3(v['geometry'][m]['accuracy'])} |")
    for name in ['B', 'F3']:
        lines.append(f'| {name}（第一阶段） | ' + ' | '.join(cell(v1['render'][name][r]['lpips'], v1['render'][name][r]['psnr']) if r in v1['render'][name] else '-' for r in regions) +
                     f" | {v1['gaussians'][name] / v1['gaussians']['teacher']:.2f} | {f3(v1['unsupported'][name])} | {f3(v1['geometry'][name]['completeness'])} | {f3(v1['geometry'][name]['accuracy'])} |")
    lines.append('nus_0315 生成结构: ' + json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in v['structure'].items()}))

# training log
log = [json.loads(l) for l in open(f'{RUN}/log.jsonl')]
log = list({r['step']: r for r in log}.values())
keys = ['fm_static', 'occ_static', 'fm_object', 'occ_object', 'sparse_static', 'sparse_object', 'free_static', 'free_object', 'render', 'sil',
        'render_A', 'render_B', 'render_C', 'static_occ_recall', 'static_free_recall', 'static_unknown_share_over_half', 'grad']
lines += ['', '训练日志（rank 0，每 500 步窗口内均值；render* 只在渲染步）:', '', '| 步 | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
for a in range(0, 3000, 500):
    w = [r for r in log if a < r['step'] <= a + 500]
    if w:
        lines.append(f'| {a + 1}-{a + len(w)} | ' + ' | '.join(f3(mean([r.get(k) for r in w])) for k in keys) + ' |')
dt = np.diff([r['t_total'] for r in log])
lines += ['', f"步时（rank 0）: 中位数 {np.median(dt):.3f} s；渲染步中位数 {np.median([d for d, r in zip(dt, log[1:]) if 'render' in r]):.3f} s；"
          f"峰值显存 {max(r['peak_gb'] for r in log):.1f} GB"]

acc = {}
for s in steps:
    v = lambda r: render(s, 'sampled', r)
    b = lambda r: render(s, 'fusion', r)
    ratio = stat(s, 'method_gaussians', 'sampled') / stat(s, 'method_gaussians', 'teacher')
    u, ub = stat(s, 'unsupported', 'sampled'), stat(s, 'unsupported', 'fusion')
    c, cb = geom(s, 'sampled', 'completeness'), geom(s, 'fusion', 'completeness')
    acc[s] = dict(overall=dict(V2=v('all'), B=b('all'), need='<= 0.513', ok=v('all') <= 0.513),
                  current_visible=dict(V2=v('A'), B=b('A'), need='<= 0.448', ok=v('A') <= 0.448),
                  unobserved=dict(V2=v('C'), B=b('C'), need='<= 0.548', ok=v('C') <= 0.548),
                  gaussians_over_teacher=dict(V2=ratio, B=stat(s, 'method_gaussians', 'fusion') / stat(s, 'method_gaussians', 'teacher'), need='<= 2', ok=ratio <= 2),
                  unsupported=dict(V2=u, B=ub, need=f'<= {ub + 0.05:.3f}', ok=u <= ub + 0.05),
                  completeness=dict(V2=c, B=cb, accuracy_V2=geom(s, 'sampled', 'accuracy'), accuracy_B=geom(s, 'fusion', 'accuracy'),
                                    need='> B, not through massive false occupancy', ok=c > cb),
                  vehicle=dict(V2=v('vehicle'), B=b('vehicle'), A=[v('A_vehicle'), b('A_vehicle')], B_region=[v('B_vehicle'), b('B_vehicle')],
                               C=[v('C_vehicle'), b('C_vehicle')], need='better than B', ok=v('vehicle') < b('vehicle')))
    acc[s]['F3_reference'] = dict(all=s1r('F3', 'all'), A=s1r('F3', 'A'), C=s1r('F3', 'C'), vehicle=s1r('F3', 'vehicle'), **f3_stats)
json.dump(acc, open(f'{RUN}/acceptance.json', 'w'), indent=1)
open(f'{RUN}/tables.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print(json.dumps(acc, indent=1))
