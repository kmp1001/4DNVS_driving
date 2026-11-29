"""Same-support replacement diagnostic (user 2026-11-29). No training, no sampling: the saved V2 samples of diag_v2b.py.
Support = generated (not keep, not padding, sigmoid >= 0.5) AND teacher occupied, static and vehicles; B and context
fixed. On that support the offset (y[:3]) and / or the PCA code (y[3:]) are replaced by the teacher's, each with and
without the opacity gate x sigmoid(occupancy) (without: decoder opacity, i.e. occupancy logit 20 for the gate)."""
import json, os
from diag_v2b import *

OUT_C = f'{S9}/results/v2_diag3'
VARIANTS = [(off, code, gate) for gate in (True, False) for off, code in [(False, False), (True, False), (False, True), (True, True)]]
name_of = lambda off, code, gate: f"{'T' if off else 'gen'}_offset+{'T' if code else 'gen'}_code{'' if gate else '_nogate'}"


def replace(s, result, norm, off, code, gate):
    h = result['use_history']
    ys, occs = [], []
    for (branch, grid, occ), y in zip(grids(s, result), [result['y']] + [y for y, _ in result['objects']]):
        support = (candidates(grid, h) & (torch.sigmoid(occ.reshape(-1)) >= THRESHOLD) & (grid['label'].reshape(-1) == 1)).reshape(occ.shape)
        teacher = (grid['y'] - norm[branch]['y_mean']) / norm[branch]['y_std']
        y = y.clone()
        if off:
            y[..., :3] = torch.where(support[..., None], teacher[..., :3], y[..., :3])
        if code:
            y[..., 3:] = torch.where(support[..., None], teacher[..., 3:], y[..., 3:])
        keep = grid['fix'][h]['keep'].reshape(occ.shape)
        new = torch.where(support, occ if gate else torch.full_like(occ, KEEP_LOGIT), torch.full_like(occ, -100.0))
        ys.append(y)
        occs.append(torch.where(keep, occ, new))
    return dict(result, y=ys[0], occ=occs[0], objects=list(zip(ys[1:], occs[1:])))


if __name__ == '__main__':
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(OUT_C, exist_ok=True)
    norm, dec, M = load_norm(), Decoders(), Metrics()
    picks = json.load(open(f'{RUN}/overfit_samples.json'))
    todo = [('overfit', p['scene'], p['chunk'], p['seed']) for p in picks] + [('val', 'nus_0315', None, None)]
    for group, scene, chunk, aseed in todo:
        data = SceneData(scene)
        s = val_item(data, norm) if group == 'val' else all_targets(data, assemble(data, chunk, np.random.default_rng(aseed), norm, render=True))
        name = f'{scene}_c{s["chunk"]}'
        result = torch.load(f'{OUT}/sample_{name}.pt')
        before = json.load(open(f'{OUT}/{name}.json'))
        cloud, ctx = lidar_map(data.sc), context_gaussians(dec, s['context'])
        out = dict(group=group, scene=scene, chunk=s['chunk'], configs={})
        h = result['use_history']
        sup_n, err = {}, defaultdict(list)
        for (branch, grid, occ), y in zip(grids(s, result), [result['y']] + [y for y, _ in result['objects']]):
            m = candidates(grid, h) & (torch.sigmoid(occ.reshape(-1)) >= THRESHOLD) & (grid['label'].reshape(-1) == 1)
            teacher = (grid['y'] - norm[branch]['y_mean']) / norm[branch]['y_std']
            d = (y - teacher).reshape(-1, Y_C)[m]
            sup_n[branch] = sup_n.get(branch, 0) + int(m.sum())
            raw = d[:, :3] * norm[branch]['y_std'][:3] * VOX
            err[f'{branch}/offset_error_m'] += raw.norm(dim=1).tolist()
            err[f'{branch}/code_mse_normalised'] += d[:, 3:].pow(2).mean(1).tolist()
        out['support_voxels'] = sup_n
        out['errors'] = {k: dict(median=float(np.median(v)), mean=float(np.mean(v))) for k, v in err.items() if v}
        views = defaultdict(list)
        for off, code, gate in VARIANTS:
            cfg = name_of(off, code, gate)
            r = replace(s, result, norm, off, code, gate)
            out['configs'][cfg] = render_config(dec, M, data, s, completed_scene(dec, s, r, norm, THRESHOLD), ctx, cloud, views)
            x = out['configs'][cfg]['regions']
            print(name, cfg, 'all %.4f A %.4f C %.4f' % (x['all']['lpips'], x['A']['lpips'], x['C']['lpips']), flush=True)
        # check: the unchanged variant is B+occ of diag_v2b
        a, b = out['configs'][name_of(False, False, True)], before['configs']['B+occ']
        out['check_vs_B_occ'] = max(abs(a['regions'][r][k] - b['regions'][r][k]) for r in a['regions'] for k in ['lpips', 'psnr'])
        out['check_gaussians'] = a['gaussians'] == b['gaussians']
        print(name, 'support', sup_n, 'check vs B+occ', out['check_vs_B_occ'], out['check_gaussians'], flush=True)
        mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
        for target in s['targets']:
            if target['t'] == mid and target['c'] in views:
                views[target['c']].append(target['image'])
        cams = [c for c in SHOW_CAMS if c in views]
        save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), f'{OUT_C}/{name}_replace.png', nrow=len(cams))
        json.dump(out, open(f'{OUT_C}/{name}.json', 'w'))
