"""Tables of the final 12-vehicle evaluation (aggregation as the Object-Decoder tables) -> results/tables.md."""
import glob, json
import numpy as np

OD = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/objenc'
R = [json.load(open(p)) for p in sorted(glob.glob(f'{OD}/results/eval/????????.json'))]
assert len(R) == 12, len(R)
md = open(f'{OD}/results/tables.md', 'w')
V = ['BG', 'D0', 'D2_16', 'D3_16', 'OD', 'OE', 'D3x_16', 'ODx', 'OEx']
KINDS = ['input_kf', 'heldtime', 'heldcam']


def table(title, head, body):
    md.write(f'\n### {title}\n\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n')
    for r in body:
        md.write('| ' + ' | '.join('–' if x is None else (f'{x:.3f}' if isinstance(x, float) else str(x)) for x in r) + ' |\n')


def agg(rows, mets):
    per = {}
    for r in rows:
        per.setdefault((r['inst'], r['chunk']), []).append(r)
    out = []
    for m in mets:
        x = [np.mean([r[m] for r in v if r.get(m) is not None]) for v in per.values() if any(r.get(m) is not None for r in v)]
        out.append(float(np.mean(x)) if x else None)
    return len({k[0] for k in per}), len(per), len(rows), out


rows = [dict(r, inst=d['inst'], motion=d['motion'], bin=d['bin']) for d in R for r in d['rows']]
joint = [dict(r, inst=d['inst']) for d in R for r in d['joint']]
M = ['psnr', 'ssim', 'lpips', 'coverage', 'iou', 'bg_alpha', 'absrel_raw', 'absrel_common_raw', 'absrel_common_comp']
G = ['alpha_mean', 'opacity_w', 'scale_max_w', 'radius_px_w', 'n_eff']
for part, label, vs, hist in [('A', 'current-chunk input (all rows)', ['BG', 'D0', 'D2_16', 'D3_16', 'OD', 'OE'], False),
                              ('B', 'rows with history: current vs cross input', ['BG', 'D0', 'D3_16', 'OD', 'OE', 'D3x_16', 'ODx', 'OEx'], True)]:
    for mode in ['multi', 'mono']:
        for kind in KINDS:
            sel = [r for r in rows if r['mode'] == mode and r['kind'] == kind and (not hist or r['has_history'])]
            if hist:                                   # identical targets: only those every listed variant rendered
                have = {}
                for r in sel:
                    have.setdefault((r['inst'], r['chunk'], r['t'], r['c']), set()).add(r['variant'])
                sel = [r for r in sel if set(vs) <= have[(r['inst'], r['chunk'], r['t'], r['c'])]]
            body = []
            for v in vs:
                nv, nc, nt, x = agg([r for r in sel if r['variant'] == v], M)
                if nt:
                    body.append([v, f'{nv}/{nc}/{nt}'] + x)
            if body:
                table(f'{part} {label}: {mode} {kind}', ['variant', 'veh/vc/targets'] + M, body)
for mode in ['multi', 'mono']:
    for kind in KINDS:
        body = [[v] + agg([r for r in rows if r['mode'] == mode and r['kind'] == kind and r['variant'] == v], G)[3] for v in V[1:]]
        if body[0][1] is not None:
            table(f'C Gaussian rendering statistics (target mask): {mode} {kind}', ['variant'] + G, body)
for mode in ['multi', 'mono']:
    for kind in KINDS:
        body = []
        for v in ['static', 'D0', 'D2_16', 'D3_16', 'OD', 'OE', 'D3x_16', 'ODx', 'OEx']:
            nv, nc, nt, x = agg([r for r in joint if r['mode'] == mode and r['kind'] == kind and r['variant'] == v], ['psnr', 'ssim', 'lpips', 'obj_share'])
            if nt:
                body.append([v, f'{nv}/{nc}/{nt}'] + x)
        if body:
            table(f'D joint rendering with the static GSF (vehicle mask): {mode} {kind}', ['variant', 'veh/vc/targets', 'psnr', 'ssim', 'lpips', 'obj_share'], body)
geo = [dict(g, inst=d['inst'], motion=d['motion']) for d in R for g in d['geometry']]
GM = ['acc_02', 'acc_05', 'comp_02', 'comp_05', 'median_dist', 'in_box_02', 'gaussians', 'voxels_025']
for mode in ['multi', 'mono']:
    for label, f in [('all', lambda g: True), ('stationary', lambda g: g['motion'] == 'stationary'), ('moving', lambda g: g['motion'] != 'stationary')]:
        body = []
        for v in V[1:]:
            x = [g for g in geo if g['mode'] == mode and g['variant'] == v and g.get('n', 0) > 0 and f(g)]
            if x:
                body.append([v, len(x)] + [float(np.mean([a[k] for a in x])) for k in GM])
        table(f'E opaque Gaussian centres vs corrected LiDAR reference: {mode}, {label}', ['variant', 'vc'] + GM, body)
hs = [dict(h, inst=d['inst']) for d in R for h in d['gauss_hist']]
rh = [dict(h, inst=d['inst']) for d in R for h in d['render_hist']]
E = dict(opacity=np.linspace(0, 1, 101), scale_max=np.geomspace(1e-3, 2, 121), radius_px=np.geomspace(0.3, 500, 121))
for key, src in [('opacity', hs), ('scale_max', hs), ('opacity_w', rh), ('scale_max_w', rh), ('radius_px_w', rh)]:
    e = E[key.replace('_w', '')]
    for mode in ['multi', 'mono']:
        body = []
        for v in V[1:]:
            x = [np.array(h[key]) for h in src if h['mode'] == mode and h['variant'] == v and key in h and (src is hs or h['kind'] == 'input_kf')]
            if x:
                tot = np.sum([a / max(a.sum(), 1e-12) for a in x], 0)
                c = np.concatenate([[0], np.cumsum(tot) / tot.sum()])
                body.append([v] + [float(np.interp(q, c, e)) for q in [.1, .25, .5, .75, .9]])
        table(f'F {key} quantiles ({"per Gaussian" if src is hs else "contribution weighted, input keyframes"}): {mode}', ['variant', 'p10', 'p25', 'p50', 'p75', 'p90'], body)
for mode in ['multi', 'mono']:
    body = []
    for d in R:
        r = [x for x in rows if x['inst'] == d['inst'] and x['mode'] == mode and x['kind'] == 'input_kf']
        if not r:
            body.append([d['inst'][:8], d['motion'], d['bin']] + [None] * 16)
            continue
        line = [d['inst'][:8], d['motion'], d['bin']]
        for m in ['psnr', 'lpips', 'coverage', 'iou']:
            line += [agg([x for x in r if x['variant'] == v], [m])[3][0] for v in ['D0', 'D3_16', 'OD', 'OE']]
        body.append(line)
    table(f'G per vehicle, {mode} input keyframes', ['vehicle', 'motion', 'dist'] + [f'{m} {v}' for m in ['psnr', 'lpips', 'cov', 'iou'] for v in ['D0', 'D3', 'OD', 'OE']], body)
for key in ['motion', 'bin']:
    for mode in ['multi']:
        body = []
        for val in sorted({r[key] for r in rows}):
            for v in ['D0', 'D3_16', 'OD', 'OE']:
                nv, nc, nt, x = agg([r for r in rows if r['mode'] == mode and r['kind'] == 'input_kf' and r[key] == val and r['variant'] == v], M[:5])
                if nt:
                    body.append([val, v, f'{nv}/{nc}'] + x)
        table(f'H multi input keyframes by {key}', [key, 'variant', 'veh/vc'] + M[:5], body)
md.write(f'\nlargest |recomputed - rendered alpha| (effective mixing count check): {max(d["alpha_check"] for d in R):.2e}\n')
print('summary written')
