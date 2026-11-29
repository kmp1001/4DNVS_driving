"""markdown tables and the pre-registered gate of V2 stage 1 from results/v2_stage1/{overfit,val}.json (CPU only)."""
import json
import numpy as np

S9 = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9'
OUT = f'{S9}/results/v2_stage1'
METHODS = ['B', 'F1', 'F2', 'F3', 'F1_r025', 'F2_r025', 'F3_r025', 'teacher']
mean = lambda x: float(np.mean(x))
res = {k: json.load(open(f'{OUT}/{k}.json')) for k in ['overfit', 'val']}


def render(items, method, region, key):
    x = [i['render'][method][region][key] for i in items if region in i['render'][method]]
    return mean(x) if x else None


def table(items, regions):
    out = ['| 方法 | ' + ' | '.join(regions) + ' |', '|---|' + '---|' * len(regions)]
    for m in METHODS:
        out.append(f'| {m} | ' + ' | '.join(
            f"{render(items, m, r, 'lpips'):.3f} / {render(items, m, r, 'psnr'):.2f} / {render(items, m, r, 'coverage'):.2f}" for r in regions) + ' |')
    return out


lines = []
for kind, items in res.items():
    lines += [f'## {kind}（LPIPS / PSNR / 覆盖率）', '', *table(items, ['all', 'A', 'B', 'C', 'static', 'vehicle']), '',
              *table(items, ['A_static', 'B_static', 'C_static', 'A_vehicle', 'B_vehicle', 'C_vehicle']), '',
              '区域样本数: ' + ', '.join(f"{r} {sum(r in i['render']['B'] for i in items)}/4" for r in ['A', 'B', 'C', 'vehicle', 'A_vehicle', 'B_vehicle', 'C_vehicle']), '',
              '| 方法 | 高斯总数 | 车辆高斯 | 高斯/Teacher | unsupported | LiDAR completeness | accuracy |', '|---|---|---|---|---|---|---|']
    t = mean([i['gaussians']['teacher'] for i in items])
    for m in METHODS:
        g = mean([i['gaussians'][m] for i in items])
        lines.append(f"| {m} | {g / 1e6:.3f}M | {mean([i['vehicle_gaussians'][m] for i in items]) / 1e3:.1f}k | {g / t:.2f} | "
                     f"{mean([i['unsupported'][m] for i in items]):.3f} | {mean([i['geometry'][m]['completeness'] for i in items]):.3f} | "
                     f"{mean([i['geometry'][m]['accuracy'] for i in items]):.3f} |")
    lines += ['', '逐样本 LPIPS（all / A / C / vehicle）:', '', '| 样本 | ' + ' | '.join(['B', 'F1', 'F2', 'F3']) + ' |', '|---|---|---|---|---|']
    for i in items:
        cell = lambda m: ' / '.join(f"{i['render'][m][r]['lpips']:.3f}" if r in i['render'][m] else '-' for r in ['all', 'A', 'C', 'vehicle'])
        lines.append(f"| {i['sample']} {i['scene']} c{i['chunk']} | " + ' | '.join(cell(m) for m in ['B', 'F1', 'F2', 'F3']) + ' |')
    lines.append('')

# counts, pooled over samples
lines += ['## 体素计数与 free / Teacher 冲突（4 样本合计）', '']
pooled = {}
for kind, items in list(res.items()) + [('both', res['overfit'] + res['val'])]:
    c = {}
    for i in items:
        for k, v in i['counts'].items():
            c[k] = c.get(k, 0) + v
    pooled[kind] = c
lines += ['| 组 | 分支 | Teacher 置信度 | Teacher occupied | 其中非 keep | 落在可靠 free | 占非 keep | 占全部 | 可靠 free 体素 | 冲突/可靠 free |', '|---|---|---|---|---|---|---|---|---|---|']
for kind, c in pooled.items():
    for b in ['static', 'object']:
        for conf in ['high', 'low']:
            n, nk, f, fr = [c.get(f'{b}/{x}', 0) for x in [f'teacher_{conf}', f'teacher_{conf}_nonkeep', f'teacher_{conf}_in_free', 'reliable_free']]
            lines.append(f'| {kind} | {b} | {conf} | {n} | {nk} | {f} | {100 * f / max(nk, 1):.2f}% | {100 * f / max(n, 1):.2f}% | {fr} | {100 * f / max(fr, 1):.3f}% |')
lines += ['', '| 组 | 分支 | 候选体素 | keep | 可靠 free | free∩Teacher free | free∩Teacher unknown | 生成占据 | 其中同体素(排除) | 剩余中在 free(F2 删) | F1 新增 | F2 新增 | F3 Teacher 新增 | F1/F2/F3 0.25m 额外删 |', '|---|---|' + '---|' * 12]
for kind in ['overfit', 'val']:
    c = pooled[kind]
    for b in ['static', 'object']:
        g = lambda k: c.get(f'{b}/{k}', 0)
        lines.append(f"| {kind} | {b} | {g('candidates')} | {g('keep')} (padding {g('keep_padding')}) | {g('reliable_free')} | {g('free_teacher_free')} | {g('free_teacher_unknown')} | "
                     f"{g('generated')} | {g('generated_same_voxel_as_keep')} | {g('generated_in_free')} | {g('F1_added')} | {g('F2_added')} | {g('F3_added')} | "
                     f"{g('F1_r025_dropped')} / {g('F2_r025_dropped')} / {g('F3_r025_dropped')} |")

o, v = res['overfit'], res['val']
gate = {}
gate['1_overfit_C'] = dict(B=render(o, 'B', 'C', 'lpips'), F3=render(o, 'F3', 'C', 'lpips'))
gate['1_overfit_C']['pass'] = gate['1_overfit_C']['F3'] <= gate['1_overfit_C']['B'] - 0.020
gate['2_overfit_A'] = dict(B=render(o, 'B', 'A', 'lpips'), F3=render(o, 'F3', 'A', 'lpips'))
gate['2_overfit_A']['pass'] = gate['2_overfit_A']['F3'] <= gate['2_overfit_A']['B'] + 0.010
gate['3_val_C'] = dict(B=render(v, 'B', 'C', 'lpips'), F3=render(v, 'F3', 'C', 'lpips'))
gate['3_val_C']['pass'] = gate['3_val_C']['F3'] < gate['3_val_C']['B']
c = pooled['both']
share = {b: c.get(f'{b}/teacher_high_in_free', 0) / max(c.get(f'{b}/teacher_high_nonkeep', 0), 1) for b in ['static', 'object']}
gate['free_high_conf_share'] = dict(**share, constraint='soft' if max(share.values()) > 0.05 else 'hard')
gate['stage2'] = all(gate[k]['pass'] for k in ['1_overfit_C', '2_overfit_A', '3_val_C'])
json.dump(gate, open(f'{OUT}/gate.json', 'w'), indent=1)
open(f'{OUT}/tables.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print(json.dumps(gate, indent=1))
