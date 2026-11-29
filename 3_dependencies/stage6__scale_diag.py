"""LiDAR-free scale estimators for every DGGT encoding group.  usage: scale_diag.py SCENE [SCENE ...]
-> results/scale/<scene>.json, results/scale/poses/<scene>_c<k>.npz (all predicted camera poses / intrinsics)

Groups per chunk: mono [front] ; front [0,1,2] ; back [3,4,5]. Every group gets ITS OWN scale s [metres / DGGT unit].
Baseline of a view pair (i,j) = translation of inv(c2w_i) c2w_j, real (calibration + ego pose) and predicted.
  temporal: same camera, different keyframes ; spatial: different cameras, same keyframe ; cross: different both.
Valid pair (LiDAR-free test): real length >= 1.0 m (>= 0.3 m for spatial), relative rotation error <= 15 deg, angle
between real and predicted translation <= 30 deg.
  S0  current: reference camera (CAM_FRONT; back group CAM_BACK), views relative to the first, real length > 0.5 m,
      s = sum|real| / sum|pred|                                                       (no validity test, as before)
  S1  median of |real| / |pred| over the valid temporal pairs of all cameras of the group
  S2  median of |real| / |pred| over the valid spatial pairs (not defined for mono)
  S3  all valid pairs (temporal, spatial, cross): Huber IRLS on the vector residual relative to the real length,
      min_s sum rho(|t_real - s t_pred| / |t_real|), delta 0.1, started at the median ratio
  lidar  REFERENCE ONLY (evaluation): median LiDAR / depth over all keyframe pixels of the group (non-sky, < 80 m)
Per estimator: scale error against 'lidar', depth AbsRel against LiDAR, baseline residuals, rendering of the group's
released static Gaussians (real cameras, estimator scale; no sky) at the held-out sweeps and 3 input keyframes of the
group cameras (PSNR on static_eval pixels, LPIPS map averaged there with the rest replaced by GT, coverage), token
counts (0.25 m voxels; 1.5 / 1.0 / 0.25 m cells of the voxel anchors, scene frame) and cell overlaps between encodings.
"""
import sys, time
from model import *

EST = ['S0', 'S1', 'S2', 'S3', 'lidar']


@torch.no_grad()
def extract(model, sc, kfs, cams, keep_tokens=False):
    inp = load_inputs(sc, kfs, cams)
    G = encode(model, inp['images'])
    H, Wd = inp['images'].shape[-2:]
    depth = run_depth(model.depth_head, G, H, Wd)[0][0, ..., 0]
    dy = run_dyn(model.instance_head, G, H, Wd)[0, ..., 0]
    ext, intr = pose_encoding_to_extri_intri(run_camera(model.camera_head, G), (H, Wd))
    gs, conf = run_gs(model.gs_head, G, H, Wd)
    bottom = torch.tensor([0., 0, 0, 1], device='cuda').expand(ext.shape[1], 1, 4)
    sky = inp['masks'].cuda().permute(0, 2, 3, 1)
    extra = dict(G=[(inp['views'], {'dino0': G['dino0'].cpu(), 'attn': torch.cat([G['frame4'], G['glob11']], -1).cpu()})]) if keep_tokens else {}
    return dict(**extra, views=inp['views'], pads=inp['pads'], images=inp['images'][None].cuda(), timestamps=inp['timestamps'].cuda(),
                w2c=torch.cat([ext[0], bottom], 1), K=intr[0], depth=depth, gs_map=gs, gs_conf=conf, dy=dy[None],
                bg=(sky == 0).any(-1)[None])


def baselines(sc, P):
    views = P['views']
    pred = torch.linalg.inv(P['w2c'].double()).cpu().numpy()
    real = np.stack([sc.c2w[t, c] for t, c in views])
    out = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = np.linalg.inv(real[i]) @ real[j], np.linalg.inv(pred[i]) @ pred[j]
            tr, tp = a[:3, 3], b[:3, 3]
            lr, lp = np.linalg.norm(tr), np.linalg.norm(tp)
            kind = 'temporal' if views[i][1] == views[j][1] else ('spatial' if views[i][0] == views[j][0] else 'cross')
            rot = np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
            ang = np.degrees(np.arccos(np.clip(tr @ tp / max(lr * lp, 1e-12), -1, 1)))
            valid = lr >= (0.3 if kind == 'spatial' else 1.0) and lp > 1e-6 and rot <= 15 and ang <= 30
            out.append(dict(i=i, j=j, kind=kind, tr=tr, tp=tp, lr=lr, lp=lp, rot=rot, ang=ang, valid=valid))
    return out, pred, real


def estimate(P, B, pred, real, ref_cam):
    out, used = {}, {}
    idx = [k for k, (t, c) in enumerate(P['views']) if c == ref_cam]
    rp = [np.linalg.inv(pred[idx[0]]) @ pred[k] for k in idx]
    rr = [np.linalg.inv(real[idx[0]]) @ real[k] for k in idx]
    moved = [n for n in range(len(idx)) if np.linalg.norm(rr[n][:3, 3]) > 0.5]
    out['S0'] = float(sum(np.linalg.norm(rr[n][:3, 3]) for n in moved) / sum(np.linalg.norm(rp[n][:3, 3]) for n in moved)) if moved else None
    used['S0'] = [b for b in B if b['i'] == idx[0] and P['views'][b['j']][1] == ref_cam and b['lr'] > 0.5]
    for name, kind in [('S1', 'temporal'), ('S2', 'spatial')]:
        u = [b for b in B if b['valid'] and b['kind'] == kind]
        out[name] = float(np.median([b['lr'] / b['lp'] for b in u])) if u else None
        used[name] = u
    u = [b for b in B if b['valid']]
    used['S3'] = u
    if u:
        tr = np.stack([b['tr'] for b in u]); tp = np.stack([b['tp'] for b in u]); lr = np.linalg.norm(tr, axis=1)
        s = float(np.median([b['lr'] / b['lp'] for b in u]))
        for _ in range(30):
            r = np.linalg.norm(tr - s * tp, axis=1) / lr
            w = np.minimum(1, 0.1 / np.maximum(r, 1e-12)) / lr ** 2
            s = float((w * (tr * tp).sum(1)).sum() / (w * (tp ** 2).sum(1)).sum())
        out['S3'] = s
    else:
        out['S3'] = None
    return out, used


def lidar_pairs(sc, P):
    d_, l_, v_ = [], [], []
    for i, (t, c) in enumerate(P['views']):
        L = sc.lidar_depth(t, c).cuda()
        m = (L > 0) & (L < 80) & (sc.seg(t, c).cuda() != SKY_CLASS)
        d_.append(P['depth'][i][m]); l_.append(L[m]); v_.append(torch.full((int(m.sum()),), i, dtype=torch.int16))
    return torch.cat(d_), torch.cat(l_), torch.cat(v_)


def cells_of(sc, P, s, cams=None):
    """fine anchors (scene frame) of the stride-4 static points of the group, optionally only of the given cameras."""
    v, u = torch.meshgrid(torch.arange(STRIDE // 2, H_, STRIDE, device='cuda'), torch.arange(STRIDE // 2, W_, STRIDE, device='cuda'), indexing='ij')
    v, u = v.flatten(), u.flatten()
    pts = []
    for i, (t, c) in enumerate(P['views']):
        if cams is not None and c not in cams:
            continue
        m = (P['bg'][0, i] & (P['dy'][0, i] < 0.5))[v, u]
        vv, uu = v[m], u[m]
        w2c, K = sc.cam(t, c)
        c2s = torch.linalg.inv(w2c.double()).float()
        z = P['depth'][i, vv, uu] * s
        X = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1) @ c2s[:3, :3].T + c2s[:3, 3]
        pts.append(X)
    X = torch.cat(pts)
    _, vid = torch.unique(torch.floor(X / VOXEL).long(), dim=0, return_inverse=True)
    n = int(vid.max()) + 1
    anchor = torch.zeros(n, 3, device='cuda').index_add_(0, vid, X) / torch.bincount(vid, minlength=n)[:, None]
    cell = {str(c): torch.unique(torch.floor(anchor / c).long(), dim=0) for c in (1.5, 1.0, VOXEL)}
    return dict(points=len(X), fine=n, **cell)


def overlap(a, b):
    _, cnt = torch.unique(torch.cat([a, b]), dim=0, return_counts=True)
    inter = int((cnt == 2).sum())
    return dict(iou=inter / len(cnt), a_in_b=inter / len(a), b_in_a=inter / len(b), n_a=len(a), n_b=len(b))


@torch.no_grad()
def render_eval(M, sc, P, s, targets):
    origin = sc.origin
    pm, gs = real_geometry(P, sc, np.full(len(P['views']), s), origin)
    S = static_set(P, pm, gs, P['dy'], P['gs_conf'], P['bg'], P['timestamps'])
    g = [S['means'], S['rgb'], S['opa'], S['scl'], S['rot']]
    rows = []
    for split, t, c, gt, mask in targets:
        w2c, K = real_cam(sc, t, c, origin)
        rgb, _, a = raster(g, w2c, K, H_, W_)
        img = rgb.permute(2, 0, 1).clamp(0, 1)                      # black background: no sky, sky is not evaluated
        comp = torch.where(mask[None], img, gt)
        lp = M.lp_map(comp[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
        rows.append(dict(split=split, cam=c, psnr=float(-10 * torch.log10(((img - gt) ** 2).mean(0)[mask].mean() + 1e-12)),
                         lpips=float(lp[mask].mean()), coverage=float((a[mask] >= 0.5).float().mean())))
    mean = lambda x: {k: float(np.mean([r[k] for r in x])) for k in ['psnr', 'lpips', 'coverage']}
    out = {sp: mean([r for r in rows if r['split'] == sp]) for sp in ['input', 'heldtime']}
    out['by_cam'] = {str(c): {sp: mean([r for r in rows if r['split'] == sp and r['cam'] == c]) for sp in ['input', 'heldtime']}
                     for c in sorted({r['cam'] for r in rows})}
    return out


if __name__ == '__main__':
    OUT = f'{S6}/results/scale'
    os.makedirs(f'{OUT}/poses', exist_ok=True)
    model, M = load_model('waymo'), Metrics()
    split_of = {x['scene'].replace('scene-', 'nus_'): (k, x) for k, v in json.load(open(f'{S6}/data/splits_v2.json')).items() for x in v}
    for name in sys.argv[1:]:
        split, info = split_of[name]
        assert split != 'test'
        path = f'{OUT}/{name}.json'
        res = json.load(open(path)) if os.path.exists(path) else dict(scene=name, split=split, description=info['description'], chunks={})
        sc = Scene6(name)
        for k, kfs in sc.chunks.items():
            if str(k) in res['chunks']:
                continue
            t0 = time.time()
            rec = dict(path_m=info['chunk_path_m'][k], groups={}, cells={})
            front0 = np.stack([sc.c2w[t, 0] for t in kfs])
            fwd = front0[:, :2, 2]
            rec['heading_change_deg'] = float(np.degrees(np.abs(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))[-1] - np.arctan2(fwd[0, 1], fwd[0, 0]))))
            poses, kept, cells = {}, {}, {}
            for group, cams in GROUP_CAMS.items():
                P = extract(model, sc, kfs, cams)
                B, pred, real = baselines(sc, P)
                scales, used = estimate(P, B, pred, real, 5 if group == 'back' else 0)
                d, L, view = lidar_pairs(sc, P)
                # raw (predicted depth, LiDAR depth, view index) pairs: per-camera depth errors for any scale, offline
                poses[f'{group}_lidar_d'] = d.cpu().numpy(); poses[f'{group}_lidar_L'] = L.cpu().numpy(); poses[f'{group}_lidar_view'] = view.numpy()
                scales['lidar'] = float((L / d).median())
                poses[f'{group}_w2c'] = P['w2c'].cpu().numpy(); poses[f'{group}_K'] = P['K'].cpu().numpy()
                poses[f'{group}_views'] = np.array(P['views'])
                targets = []
                for c in cams:
                    tl = [('heldtime', 500 + t) for t in kfs[:-1] if t in sc.meta['sweeps']] + [('input', kfs[j]) for j in (1, 4, 6)]
                    targets += [(sp, t, c, sc.image(t, c).cuda(), masks_of(sc, t, c)['static_eval']) for sp, t in tl]
                fx = [float(P['K'][i, 0, 0]) / sc.net_K(c, t)[0, 0] - 1 for i, (t, c) in enumerate(P['views'])]
                g = dict(focal_rel_err_median=float(np.median(fx)), scales=scales, estimators={},
                         pair_counts={kd: dict(total=sum(b['kind'] == kd for b in B), valid=int(sum(b['kind'] == kd and b['valid'] for b in B)),
                                               rot_err_median=float(np.median([b['rot'] for b in B if b['kind'] == kd])) if any(b['kind'] == kd for b in B) else None,
                                               dir_err_median=float(np.median([b['ang'] for b in B if b['kind'] == kd and b['lr'] > 0.3])) if any(b['kind'] == kd and b['lr'] > 0.3 for b in B) else None)
                                      for kd in ['temporal', 'spatial', 'cross']})
                for e in EST:
                    s = scales[e]
                    if s is None or not np.isfinite(s) or s <= 0:
                        g['estimators'][e] = None
                        continue
                    est = dict(scale=s, err=s / scales['lidar'] - 1, absrel=float(((s * d - L).abs() / L).mean()),
                               absrel_median=float(((s * d - L).abs() / L).median()))
                    u = used.get(e)
                    if u:
                        r = np.array([np.linalg.norm(b['tr'] - s * b['tp']) for b in u])
                        est.update(baselines_used=len(u), residual_m_median=float(np.median(r)),
                                   residual_rel_median=float(np.median(r / np.array([b['lr'] for b in u]))))
                    est['render'] = render_eval(M, sc, P, s, targets)
                    c_ = cells_of(sc, P, s)
                    est['tokens'] = dict(points=c_['points'], fine=c_['fine'], g1=len(c_['1.5']), g2=len(c_['1.0']))
                    kept[(group, e)] = c_
                    if group == 'front':
                        kept[('front_frontcam', e)] = cells_of(sc, P, s, [0])
                    for gr_ in [group] + (['front_frontcam'] if group == 'front' else []):
                        for cell in ['1.5', '1.0', '0.25']:  # occupied cells (scene frame): co-visible overlap offline
                            cells[f'{gr_}|{e}|{cell}'] = kept[(gr_, e)][cell].cpu().numpy().astype(np.int32)
                    g['estimators'][e] = est
                rec['groups'][group] = g
                del P, targets
                torch.cuda.empty_cache()
            for e in EST:
                o = {}
                for cell in ['1.5', '1.0']:
                    if ('mono', e) in kept and ('front_frontcam', e) in kept:
                        o[f'mono_vs_3view_frontpixels_{cell}'] = overlap(kept[('mono', e)][cell], kept[('front_frontcam', e)][cell])
                    if ('back', e) in kept and ('front', e) in kept:
                        o[f'back_vs_front_group_{cell}'] = overlap(kept[('back', e)][cell], kept[('front', e)][cell])
                        union = torch.unique(torch.cat([kept[('back', e)][cell], kept[('front', e)][cell]]), dim=0)
                        o[f'tokens_6view_{cell}'] = len(union)
                    for gr in GROUP_CAMS:
                        if (gr, e) in kept and (gr, 'lidar') in kept:
                            o[f'{gr}_vs_lidar_scaled_{cell}'] = overlap(kept[(gr, e)][cell], kept[(gr, 'lidar')][cell])
                rec['cells'][e] = o
            np.savez_compressed(f'{OUT}/poses/{name}_c{k}.npz', **poses)
            os.makedirs(f'{OUT}/cells', exist_ok=True)
            np.savez_compressed(f'{OUT}/cells/{name}_c{k}.npz', **cells)
            rec['runtime_s'] = time.time() - t0
            res['chunks'][str(k)] = rec
            json.dump(res, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
            print(name, k, f"{rec['runtime_s']:.0f}s", {gr: {e: (round(v['err'], 3) if v else None) for e, v in rec['groups'][gr]['estimators'].items()} for gr in GROUP_CAMS}, flush=True)
    print('diag done')
