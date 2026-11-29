"""V2 stage 1 (user 2026-11-29): last training-free diagnosis of Evidence-preserving Scene Completion. Nothing is trained.
  B    all current evidence + selectively retrieved history where no current token (the keep set; decoder opacity)
  F1   B + diffusion completion (generated voxels with sigmoid(occ) >= 0.5, opacity gated; keep voxels not generated)
  F2   F1 without the generated voxels lying in reliable student free space (evidence.reliable_free)
  F3   B + global-teacher voxels outside the keep set (privileged oracle; all confidences, decoder opacity)
  *_r025  additionally drop added anchors within 0.25 m of a kept anchor of the same grid
Samples: 4 overfit samples (overfit checkpoint step 3000, as E3) and 4 validation samples (formal step 1000, as E3);
same targets, context, regions and sampling seeds as diag_e.py. Criteria: results/v2_stage1/criteria.md."""
import json, os, time
from torchvision.utils import save_image
from diag_e import *

OUT = f'{S9}/results/v2_stage1'
METHODS_F = ['B', 'F1', 'F2', 'F3', 'F1_r025', 'F2_r025', 'F3_r025']
RADIUS_ALT = 0.25


def grids_of(s):
    """per grid (static, every vehicle): everything the keep / free / teacher masks need, flattened."""
    yield dict(key='static', branch='static', lo=s['lo'], shape=s['shape'], label=s['label'].reshape(-1), weight=s['weight'].reshape(-1), valid=None,
               current=s['evidence']['current'], history=s['evidence']['history'])
    for o in s['objects']:
        yield dict(key=o['inst'], branch='object', lo=o['lo'], shape=o['shape'], label=o['label'].reshape(-1), weight=o['weight'].reshape(-1),
                   valid=o['valid'].reshape(-1), current=o['tokens']['current'], history=o['tokens']['history'])


def free_views(data, k, g):
    views = data.obs([j for j in data.chunks if j <= k])
    if g['branch'] == 'static':
        return views
    return object_posed_views(data, g['key'], [v for j in data.chunks if j <= k for v in data.views[j]])


@torch.no_grad()
def build_scenes(dec, data, s, result, norm):
    teacher = teacher_tokens(data.teacher)
    scenes = {n: ([], {}, {}) for n in METHODS_F}
    count = defaultdict(int)
    for g in grids_of(s):
        key, branch, lo, shape = g['key'], g['branch'], g['lo'], g['shape']
        head = dec.static if branch == 'static' else dec.object
        kept = fuse(g['current'], g['history'], lo, shape)
        inside = in_grid(kept['idx'].long(), lo, shape)
        kept = {n: x[inside] for n, x in kept.items()}
        N = int(shape.prod())
        keep = mark(kept['idx'].long(), lo.cuda(), shape.cuda())
        assert int(keep.sum()) == len(kept['idx']), 'one kept token per voxel'
        valid = torch.ones(N, dtype=torch.bool, device='cuda') if g['valid'] is None else g['valid']
        centres = grid_centres(lo, shape)
        free = reliable_free(centres, free_views(data, s['chunk'], g), branch) & ~keep & valid
        label, weight = g['label'], g['weight']
        c = lambda n, m: count.__setitem__(f'{branch}/{n}', count[f'{branch}/{n}'] + int(m.sum()))
        c('candidates', valid); c('keep', keep); c('keep_padding', keep & ~valid); c('reliable_free', free)
        for name, conf in [('high', weight >= 1), ('low', weight < 1)]:
            t = (label == 1) & valid & conf
            c(f'teacher_{name}', t); c(f'teacher_{name}_nonkeep', t & ~keep); c(f'teacher_{name}_in_free', t & free)
        c('free_teacher_free', free & (label == 0)); c('free_teacher_unknown', free & (label == -1))
        # generated voxels
        y, occ = (result['y'], result['occ']) if key == 'static' else result['objects'][[o['inst'] for o in s['objects']].index(key)]
        p = torch.sigmoid(occ.reshape(-1))
        on = (p >= THRESHOLD) & valid
        c('generated', on); c('generated_same_voxel_as_keep', on & keep); c('generated_in_free', on & ~keep & free)
        on &= ~keep
        code, anchor = predicted_tokens(y.reshape(-1, Y_C)[on], centres[on], norm[branch])
        added = dict(F1=(code, anchor, torch.floor(centres[on] / VOX).long(), p[on], torch.ones(int(on.sum()), dtype=torch.bool, device='cuda')))
        added['F2'] = added['F1'][:4] + (~free[on],)
        # privileged teacher fill
        tok = teacher[0] if key == 'static' else teacher[1].get(key)
        if tok is not None:
            sel = in_grid(tok['idx'].long(), lo, shape)
            j = flat_key(tok['idx'].long()[sel], lo, shape)
            use = ~keep[j] & valid[j]
            c('teacher_fill', use)
            added['F3'] = (tok['code'][sel][use], tok['anchor'][sel][use], tok['idx'].long()[sel][use], None, torch.ones(int(use.sum()), dtype=torch.bool, device='cuda'))
        for name in METHODS_F:
            base = name.split('_')[0]
            idxs, anchors, pieces = [kept['idx'].long()], [kept['anchor']], []
            if len(kept['idx']):
                pieces.append(token_gaussians(dec, head, kept))
            if base in added:
                code, anchor, idx, opacity, sel = added[base]
                if name.endswith('r025') and len(kept['idx']) and len(anchor):
                    d = torch.from_numpy(cKDTree(kept['anchor'].cpu().numpy()).query(anchor.cpu().numpy(), workers=-1)[0]).cuda()
                    c(f'{base}_r025_dropped', sel & (d <= RADIUS_ALT))
                    sel = sel & (d > RADIUS_ALT)
                if sel.any():
                    q = dec(head, code[sel], anchor[sel])
                    if opacity is not None:
                        q[2] = q[2] * opacity[sel].repeat_interleave(N_GS)
                    pieces.append(q); idxs.append(idx[sel]); anchors.append(anchor[sel])
                c(f'{name}_added', sel)
            scenes[name][2][key] = (torch.cat(idxs), torch.cat(anchors))
            if pieces:
                if key == 'static':
                    scenes[name][0].append(merge(pieces))
                else:
                    scenes[name][1][key] = merge(pieces)
    return scenes, dict(count)


@torch.no_grad()
def save_views(dec, data, s, scenes, ctx, path):
    mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
    rows = []
    for target in s['targets']:
        if target['t'] == mid and target['c'] in SHOW_CAMS:
            row = []
            for n in ['B', 'F1', 'F2', 'F3']:
                img = render_method(dec, s, scenes[n][0], scenes[n][1], ctx, target)[0]
                row.append(torch.where(target['mask'][None], img, img * 0.35))
            rows += row + [target['image']]
    save_image(torch.stack(rows), path, nrow=5)


if __name__ == '__main__':
    t0 = time.time()
    norm, dec, M = load_norm(), Decoders(), Metrics()
    os.makedirs(OUT, exist_ok=True)
    for kind, ckpt in [('overfit', f'{RUN}/model_3000.pt'), ('val', f'{S9}/results/train/model_1000.pt')]:
        samples = sample_set(kind, norm)
        model, res = load_model(ckpt), []
        for n, (data, s) in enumerate(samples):
            ctx = context_gaussians(dec, s['context'])
            regions = [region_masks(data, s['chunk'], s, t) for t in s['targets']]
            result = sample(model, [s], norm, 100 + n)[0]
            scenes, counts = build_scenes(dec, data, s, result, norm)
            scenes['teacher'] = token_scene(dec, s, *teacher_tokens(data.teacher))
            cloud = lidar_map(data.sc)
            res.append(dict(sample=n, scene=s['scene'], chunk=s['chunk'], ckpt=ckpt, counts=counts, targets=len(s['targets']),
                            render=render_all(dec, M, data, s, scenes, ctx, regions),
                            gaussians={k: int(sum(len(p[0]) for p in v[0]) + sum(len(g[0]) for g in v[1].values())) for k, v in scenes.items()},
                            vehicle_gaussians={k: int(sum(len(g[0]) for g in v[1].values())) for k, v in scenes.items()},
                            unsupported={k: unsupported(cloud, s, v[2]['static'][1]) for k, v in scenes.items()},
                            geometry={k: geometry_metrics(cloud, s, v[2]) for k, v in scenes.items()}))
            json.dump(res, open(f'{OUT}/{kind}.json', 'w'), indent=1)
            save_views(dec, data, s, scenes, ctx, f'{OUT}/{kind}_sample{n}_B_F1_F2_F3_gt.png')
            print(kind, n, f'{time.time() - t0:.0f}s', flush=True)
    print('done', f'{time.time() - t0:.0f}s')
