"""In-training / sanity evaluation: FULL sampling from pure noise on a few fixed samples, real-image rendering (all
cameras, all keyframes of the chunk, 48 m domain) and structure statistics. Occupancy threshold 0.5 (monitoring value;
the final threshold is chosen once on validation by evaluate.py).
CONTROLLED-CONTEXT protocol: every method is rendered with the SAME fixed context of real evidence outside the domain
(and of vehicles not generated), so differences come from the domain content only; 'context' = that context alone.
Methods: sampled (full conditions) | mono (current evidence) | fusion (current + retrieved history) | teacher (global) |
context.
Pixel regions: A current-visible (evidence preservation), B history-only, C never seen by the student; static, vehicle;
camera groups front / side / rear.
Structure (static voxels): share_occupied / share_free / share_unknown = share OF the teacher occupied / free / unknown
voxels that is predicted occupied (NOT the label composition of the predicted voxels); share of current-evidence
voxels kept; unsupported = farther than 1 m from every LiDAR-map point; floating = in a 26-connected component that
touches no current / history evidence voxel and no teacher voxel; count ratio to the teacher.
Vehicles: share of predicted occupied voxels outside the reference box (teacher's share as reference); share of the
rendered vehicle coverage lying farther than 3 px outside the instance masks."""
from collections import defaultdict
from scipy import ndimage
from torchvision.utils import save_image
from evaluate import *

THRESHOLD = 0.5
VAL_ITEMS = ['nus_0315', 'nus_0525', 'nus_0019', 'nus_1044']      # third chunk of each (history exists)
GROUPS_CAM = dict(front=[0], side=[1, 2, 3, 4], rear=[5])
METHODS_Q = ['sampled', 'mono', 'fusion', 'teacher', 'context']
REGIONS = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'A_static', 'B_static', 'C_static', 'A_vehicle', 'B_vehicle', 'C_vehicle']


def all_targets(data, s, min_px=500):
    k, ids = s['chunk'], [o['inst'] for o in s['objects']]
    targets = [render_target(data, k, t, c, s['lo'], s['shape'], ids) for t in data.sc.chunks[k] for c in range(6)]
    targets = [t for t in targets if int(t['mask'].sum()) >= min_px]
    for t in targets:
        t['regions'] = region_masks(data, k, s, t)
    return dict(s, targets=targets, context=context_tokens(data, k, s['lo'], s['shape'], ids))


def val_item(data, norm):
    k = data.chunks[min(2, len(data.chunks) - 1)]
    s = assemble(data, k, None, norm, lo=ego_domain(data.sc, k))
    return all_targets(data, s)


def structure(cloud, s, sup, result):
    shape = s['shape'].tolist()
    pred = torch.zeros(int(s['shape'].prod()), dtype=torch.bool, device='cuda')
    pred[flat_key(sup['static'][0], s['lo'], s['shape'])] = True
    label = s['label'].reshape(-1)
    current = (s['current'][..., K_PCA + 3] > 0).reshape(-1)
    history = (s['history'][..., K_PCA + 3] > 0).reshape(-1)
    share = lambda m: float(pred[m].float().mean()) if m.any() else None
    out = dict(predicted_voxels=int(pred.sum()), teacher_voxels=int((label == 1).sum()), share_occupied=share(label == 1), share_free=share(label == 0),
               share_unknown=share(label == -1), current_evidence_kept=share(current), history_only_occupied=share(history & ~current))
    grid = pred.reshape(shape).cpu().numpy()
    comp, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    support = (current | history | (label == 1)).reshape(shape).cpu().numpy()
    anchored = np.zeros(n + 1, bool)
    anchored[np.unique(comp[support & grid])] = True
    # V2: the generated part alone (predicted occupied outside the kept real evidence)
    state = s['fix'][result['use_history']]
    keep, free = state['keep'].reshape(-1), state['free'].reshape(-1)
    gen = pred & ~keep
    out.update(keep_voxels=int(keep.sum()), generated_voxels=int(gen.sum()), generated_teacher_recall=share((label == 1) & ~keep),
               generated_in_teacher_free=float((gen & (label == 0)).sum() / gen.sum().clamp(min=1)),
               generated_in_student_free=float((gen & free).sum() / gen.sum().clamp(min=1)))
    vg = []
    for o, (_, occ) in zip(s['objects'], result['objects']):
        outside_keep = ~o['fix'][result['use_history']]['keep'].reshape(-1)
        vg.append(((torch.sigmoid(occ.reshape(-1)) >= THRESHOLD) & o['valid'].reshape(-1) & outside_keep, (o['label'].reshape(-1) == 1) & outside_keep))
    out['vehicle_generated_voxels'] = sum(int(g.sum()) for g, _ in vg)
    out['vehicle_generated_teacher_recall'] = sum(int((g & t).sum()) for g, t in vg) / max(sum(int(t.sum()) for _, t in vg), 1)
    out['floating_share'] = float((~anchored[comp[grid]]).mean()) if grid.any() else None
    lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
    ref = cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)]
    X = sup['static'][1].cpu().numpy()
    out['unsupported_share'] = float((cKDTree(ref).query(X, distance_upper_bound=1.0, workers=-1)[0] > 1.0).mean()) if len(X) and len(ref) else None
    outside, t_outside, n_p, n_t, rec = 0, 0, 0, 0, []
    for o, (y, occ) in zip(s['objects'], result['objects']):
        half = torch.tensor(o['size'], device='cuda').float() / 2 + VOX / 2
        out_box = (grid_centres(o['lo'], o['shape']).abs() > half).any(1)
        p = (torch.sigmoid(occ.reshape(-1)) >= THRESHOLD) & o['valid'].reshape(-1)
        t = o['label'].reshape(-1) == 1
        outside += int((p & out_box).sum()); n_p += int(p.sum()); t_outside += int((t & out_box).sum()); n_t += int(t.sum())
        lab = o['label'].reshape(-1)
        rec.append([int((p & (lab == 1)).sum()), int((lab == 1).sum()), int((p & (lab == 0)).sum()), int((lab == 0).sum()), int((p & (lab == -1)).sum()), int((lab == -1).sum())])
    total = np.sum(rec, axis=0) if rec else np.zeros(6)
    out.update(vehicle_predicted_outside_box=outside / max(n_p, 1), vehicle_teacher_outside_box=t_outside / max(n_t, 1),
               vehicle_share_occupied=float(total[0] / max(total[1], 1)), vehicle_share_free=float(total[2] / max(total[3], 1)),
               vehicle_share_unknown=float(total[4] / max(total[5], 1)))
    return out


@torch.no_grad()
def eval_item(model, dec, M, data, s, norm, seed, image_path=None):
    cloud = lidar_map(data.sc)
    t0 = time.time()
    result = sample(model, [s], norm, seed)[0]
    torch.cuda.synchronize()
    seconds = time.time() - t0
    cur_o = {o['inst']: o['tokens']['current'] for o in s['objects']}
    scenes = dict(sampled=diffusion_scene(dec, s, result, norm, THRESHOLD),
                  mono=token_scene(dec, s, s['evidence']['current'], cur_o),
                  fusion=token_scene(dec, s, fuse(s['evidence']['current'], s['evidence']['history'], s['lo'], s['shape']),
                                     {o['inst']: fuse(o['tokens']['current'], o['tokens']['history'], o['lo'], o['shape']) for o in s['objects']}),
                  teacher=token_scene(dec, s, *teacher_tokens(data.teacher)))
    scenes['context'] = ([], {}, {'static': (torch.zeros(0, 3, dtype=torch.long, device='cuda'), torch.zeros(0, 3, device='cuda'))})
    ctx = context_gaussians(dec, s['context'])
    rows, views = [], defaultdict(list)
    mid = data.sc.chunks[s['chunk']][len(data.sc.chunks[s['chunk']]) // 2]
    for target in s['targets']:
        regions = target['regions']
        near = F.max_pool2d(target['vehicle_mask'][None, None].float(), 7, 1, 3)[0, 0] > 0.5
        for name in METHODS_Q:
            img, depth, alpha, veh = render_method(dec, s, scenes[name][0], scenes[name][1], ctx, target)
            m = image_metrics(M, s, target, regions, img, depth, alpha, veh)
            leak = float(((veh >= 0.5) & ~near).sum() / (veh >= 0.5).sum()) if (veh >= 0.5).any() else None
            back = target['vehicle_back']
            rows.append(dict(method=name, c=target['c'], t=target['t'], regions=m, vehicle_outside_mask=leak,
                             vehicle_background_leak=float(veh[back].mean()) if back.any() else None))
            if image_path and target['t'] == mid and target['c'] in SHOW_CAMS:
                views[target['c']].append(torch.where(target['mask'][None], img, img * 0.35))
        if image_path and target['t'] == mid and target['c'] in SHOW_CAMS:
            views[target['c']].append(target['image'])
    if image_path and views:
        cams = [c for c in SHOW_CAMS if c in views]
        save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), image_path + '_views.png', nrow=len(cams))
        save_image(bev_image(s, [scenes[n][2] for n in METHODS_Q if n != 'context']), image_path + '_bev.png')
    gaussians = {n: int(sum(len(p[0]) for p in scenes[n][0]) + sum(len(g[0]) for g in scenes[n][1].values())) for n in METHODS_Q}
    pred = torch.zeros_like(s['label'].reshape(-1), dtype=torch.bool)
    pred[flat_key(scenes['sampled'][2]['static'][0], s['lo'], s['shape'])] = True
    teach = s['label'].reshape(-1) == 1
    agreement = float((pred & teach).sum() / (pred | teach).sum().clamp(min=1))
    count = lambda n, static: int(sum(len(g[0]) for g in scenes[n][1].values()) + (sum(len(p[0]) for p in scenes[n][0]) if static else 0))
    unsupported = {}
    lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
    ref = cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)]
    for n in METHODS_Q:
        X = scenes[n][2]['static'][1].cpu().numpy()
        unsupported[n] = float((cKDTree(ref).query(X, distance_upper_bound=1.0, workers=-1)[0] > 1.0).mean()) if len(X) and len(ref) else None
    return dict(scene=s['scene'], chunk=s['chunk'], sample_seconds=seconds, rows=rows, unsupported=unsupported,
                method_gaussians={n: count(n, True) for n in METHODS_Q}, method_vehicle_gaussians={n: count(n, False) for n in METHODS_Q}, structure=dict(structure(cloud, s, scenes['sampled'][2], result),
                teacher_occupancy_iou=agreement, generated_gaussians=gaussians['sampled'], teacher_gaussians=gaussians['teacher']),
                teacher_structure=dict(predicted_voxels=len(scenes['teacher'][2]['static'][0])),
                geometry={n: geometry_metrics(cloud, s, scenes[n][2]) for n in METHODS_Q},
                occupancy={n: occupancy_counts(s, scenes[n][2]) for n in METHODS_Q})


def summary(items):
    """means over targets (per region and camera group) and over samples."""
    mean = lambda x: float(np.mean(x)) if len(x) else None
    out = dict(protocol='controlled context', render={}, structure={}, geometry={}, sample_seconds=mean([i['sample_seconds'] for i in items]))
    for name in METHODS_Q:
        rows = [r for i in items for r in i['rows'] if r['method'] == name]
        res = {}
        for region in REGIONS:
            for group, cams in dict(every=list(range(6)), **GROUPS_CAM).items():
                x = [r['regions'][region] for r in rows if region in r['regions'] and r['c'] in cams]
                if x:
                    res[f'{region}/{group}'] = {k: mean([a[k] for a in x if k in a]) for k in ['psnr', 'ssim', 'lpips', 'coverage', 'absrel', 'iou']} | dict(targets=len(x))
        res['vehicle_background_leak'] = mean([r['vehicle_background_leak'] for r in rows if r['vehicle_background_leak'] is not None])
        res['vehicle_outside_mask'] = mean([r['vehicle_outside_mask'] for r in rows if r['vehicle_outside_mask'] is not None])
        out['render'][name] = res
        if name == 'context':
            continue
        out['geometry'][name] = {k: mean([i['geometry'][name][k] for i in items if not np.isnan(i['geometry'][name][k])]) for k in ['completeness', 'accuracy']}
    for key in items[0]['structure']:
        out['structure'][key] = mean([i['structure'][key] for i in items if i['structure'][key] is not None])
    return out


def table(s):
    lines = ['method | ' + ' | '.join(f'{r} PSNR/LPIPS' for r in ['all/every', 'A/every', 'B/every', 'C/side', 'C/rear', 'vehicle/every'])]
    for name in METHODS_Q:
        r = s['render'][name]
        cell = lambda k: f"{r[k]['psnr']:.2f}/{r[k]['lpips']:.3f}" if k in r else '-'
        lines.append(name + ' | ' + ' | '.join(cell(k) for k in ['all/every', 'A/every', 'B/every', 'C/side', 'C/rear', 'vehicle/every']))
    lines.append('vehicle IoU / background leak: ' + ', '.join(
        f"{n} {s['render'][n].get('vehicle/every', {}).get('iou') or float('nan'):.3f} / {s['render'][n]['vehicle_background_leak'] or 0:.3f}" for n in METHODS_Q))
    lines.append('structure ' + json.dumps({k: round(v, 3) if v is not None else None for k, v in s['structure'].items()}))
    return '\n'.join(lines)
