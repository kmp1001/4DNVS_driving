"""Round 2 of the zero-shot dynamic-vehicle check (nothing is trained). Same 12 vehicles, chunks, ownership, source
views, targets, background, composite and metrics as round 1 (dynamic_check/scripts/dyn_check.py, imported unchanged).
usage: dyn2.py   -> round2/results/<instance>.json, round2/results/images/<instance>_<mode>{,_target}.png
Variants (same source views = those with >= 20 owned STRIDE-4 points):
  BG      background only (no object)
  D0      released DGGT Gaussians of every owned pixel, full resolution                              (= round-1 V0)
  D1      released DGGT Gaussians of exactly the owned stride-4 pixels of D2, nothing rescaled
  D2_128  G0 on the owned stride-4 points, object frame, 128-d latent                                (= round-1 V1)
  D2_16   D2 latent -> PCA-16                                                                        (= round-1 V2)
  D3_128  G0 on EVERY owned pixel (stride 1: vehicle mask AND point inside box + 0.5 m), object frame, 128-d
  D3_16   D3 latent -> PCA-16
  D4_128, D4_16  stationary vehicles only: the D2 pixels encoded in the stage-6 scene frame (Scene6.w2s: points, view
          directions, voxel grid), decoded Gaussians moved to object coordinates with ONE reference box per chunk
          (box_at at the CAM_FRONT time of the middle keyframe), then placed like every other variant
LiDAR (both timestamps of round 1 kept for comparison):
  reference cloud  new: panoptic vehicle points of keyframe k in the ANNOTATED box k (same timestamp as the points)
                   old: round 1 (box at the CAM_FRONT exposure time)
  camera depth     raw: stored projection (round 1)
                   comp: vehicle points moved box k -> object frame -> box_at(camera exposure time), re-projected
                   (scripts/lidar_check.py tests this correction against the images and does NOT support it: agent/NOTES.md)"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path.append(f'{B_}/dynamic_check/scripts')
from dyn_check import *
from nus_boxes import quat_R, box_at, inside
from gsplat.rendering import rasterization

R1 = f'{B_}/dynamic_check/results'
OUT = f'{B_}/dynamic_check/round2/results'
CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", 2))
BASE = ['D0', 'D1', 'D2_128', 'D2_16', 'D3_128', 'D3_16']
SHOWN = ['D0', 'D1', 'D2_128', 'D2_16', 'D3_128', 'D3_16', 'D4_16']
PAIRS = [('D0', 'D1'), ('D0', 'D2_16'), ('D0', 'D3_16'), ('D2_16', 'D3_16'), ('D2_128', 'D3_128'), ('D2_16', 'D4_16'),
         ('D2_128', 'D4_128'), ('D0', 'D4_16')]
EDGES = dict(scale_max=np.geomspace(1e-3, 2, 121), scale_gm=np.geomspace(1e-3, 2, 121), opacity=np.linspace(0, 1, 101),
             radius_px=np.geomspace(0.3, 500, 121), alpha=np.linspace(0, 1, 21))             # stage-7 gstats.py bins


def lidar_depth_comp(sc, pano, t, c):
    """Scene.lidar_depth of keyframe (t, c) with the points of every annotated vehicle moved from the annotated box at
    the LiDAR time to box_at(camera time). -> (depth [h,w], vehicle points originally in the image, stored points removed)."""
    p = np.load(sc.path('lidar', t, c, 'npy')).astype(np.float64)
    T, K = sc.c2w[t, c], sc.K[t, c]
    stored = (np.concatenate([p[:, :2], np.ones((len(p), 1))], 1) @ np.linalg.inv(K).T * p[:, 2:]) @ T[:3, :3].T + T[:3, 3]
    pts = pano[str(t)] + sc.origin
    free = np.ones(len(pts), bool)
    old, new = [np.zeros((0, 3))], [np.zeros((0, 3))]
    for a in sc.meta['boxes'][t]['boxes']:
        if not sc.meta['instances'][a['inst']]['vehicle']:
            continue
        sel = free & inside(pts, a, 0.1)
        b = box_at(sc.meta['boxes'], a['inst'], sc.time(t, c))
        if b is None or not sel.any():
            continue
        free &= ~sel
        old.append(pts[sel])
        new.append((pts[sel] - np.array(a['center'])) @ quat_R(a['quat']) @ quat_R(b['quat']).T + np.array(b['center']))
    old, new = np.concatenate(old), np.concatenate(new)
    w, h = sc.size[c]
    w2c = np.linalg.inv(T)

    def project(x):
        q = x @ w2c[:3, :3].T + w2c[:3, 3]
        q = q[q[:, 2] > 1.0]
        uv = q @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return np.concatenate([uv[ok], q[ok, 2:]], 1)
    keep = cKDTree(old).query(stored)[0] > 0.01 if len(old) else np.ones(len(p), bool)
    q = np.concatenate([p[keep], project(new)])
    nh, nw = sc.net_size(c)
    u = np.floor(q[:, 0] * nw / w).astype(int); v = np.floor(q[:, 1] * nh / h).astype(int)
    ok = (u >= 0) & (u < nw) & (v >= 0) & (v < nh)
    u, v, z = u[ok], v[ok], q[ok, 2]
    order = np.argsort(-z)
    d = np.zeros((nh, nw), np.float32)
    d[v[order], u[order]] = z[order]
    return torch.from_numpy(d), len(project(old)), int((~keep).sum())


def references(sc, i, pano):
    """object-frame LiDAR reference with the annotated box of the same timestamp as the points."""
    out = []
    for k in range(sc.meta['n_keyframes']):
        box = {b['inst']: b for b in sc.meta['boxes'][k]['boxes']}.get(i)
        if box is None:
            continue
        pts = pano[str(k)] + sc.origin
        pts = pts[inside(pts, box, 0.1)]
        if len(pts):
            out.append((pts - np.array(box['center'])) @ quat_R(box['quat']))
    return np.concatenate(out)


def point_geometry(x, ref, tree):
    """input points [N,3] (object frame) against the LiDAR reference."""
    x = x.cpu().numpy()
    d_acc = tree.query(x, workers=CPUS)[0]
    d_com = cKDTree(x).query(ref, workers=CPUS)[0]
    return dict(n=len(x), acc_02=float((d_acc < 0.2).mean()), acc_05=float((d_acc < 0.5).mean()), comp_02=float((d_com < 0.2).mean()),
                comp_05=float((d_com < 0.5).mean()), median_dist=float(np.median(d_acc)), voxels_025=int(len(np.unique(np.floor(x / 0.25), axis=0))))


def source_views(sc, i, k, mode, cache, dggt, lidar):
    """round-1 source_views (same views: >= MIN_PTS owned stride-4 points) with stride-4 AND full-resolution points."""
    v4, u4 = torch.meshgrid(torch.arange(STRIDE // 2, H_, STRIDE, device='cuda'), torch.arange(STRIDE // 2, W_, STRIDE, device='cuda'), indexing='ij')
    v4, u4 = v4.flatten(), u4.flatten()
    out, px = [], dict(mask=0, owned=0, full_mask=0, full_owned=0, d0_pixels=0)
    for g in GROUPS[mode]:
        G = cache[g]
        for j, (t, c) in enumerate(G['views']):
            m = vehicle_mask(sc, t, c).get(i)
            box = box_at(sc.meta['boxes'], i, sc.time(t, c))
            if m is None or box is None or not m.any():
                continue
            R, co = R_t(box, sc.origin)
            w2c, K = real_cam(sc, t, c, sc.origin)
            c2w = torch.linalg.inv(w2c.double()).float()
            z_all = G['depth'][j].cuda() * G['view_scale'][j].item()

            def points(vv, uu):
                z = z_all[vv, uu]
                X = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]
                local = (X - co) @ R
                keep = inside_box(local, box)
                own = dict(vv=vv[keep], uu=uu[keep], z=z[keep], X=X[keep], local=local[keep],
                           world_dir=F.normalize(X[keep] - c2w[:3, 3], dim=1))
                own['dir'] = own['world_dir'] @ R
                return own, local
            m4 = m[v4, u4]
            s4, pre4 = points(v4[m4], u4[m4])
            px['mask'] += len(pre4); px['owned'] += len(s4['z'])
            if len(s4['z']) < MIN_PTS:
                continue
            s1, pre1 = points(*m.nonzero(as_tuple=True))
            D = dggt[g]
            pm = D['pm'][0, j].cuda()
            gs = D['gs'][:, j].cuda()
            full = m & inside_box(((pm - co) @ R).reshape(-1, 3), box).reshape(H_, W_)
            sub = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
            sub[s4['vv'], s4['uu']] = True
            e = dict(t=t, c=c, box=box, s4=s4, s1=s1, pre4=pre4, pre1=pre1, dino=cache['dino'][sc.chunks[k].index(t), c], attn=G['attn'][j])
            for name, sel in [('d0', full), ('d1', sub)]:
                rgb, opa, scl, rot = get_split_gs(gs, sel[None])
                e[name] = [(pm[sel] - co) @ R, rgb, opa, scl, quat_mul(mat_to_quat(R.T.double()), rot)]
            px['full_mask'] += len(pre1); px['full_owned'] += len(s1['z']); px['d0_pixels'] += len(e['d0'][0])
            # DGGT depth against the LiDAR depth of the same view, before (all mask pixels) and after the box filter
            z_before = z_all[m]
            own = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
            own[s1['vv'], s1['uu']] = True
            e['depth_err'] = {}
            for tag, lid in zip(['raw', 'comp'], lidar(t, c)):
                for stage, sel in [('before', m), ('after', own)]:
                    ok = sel & (lid > 0) & (lid < 80)
                    err = (z_all[ok] - lid[ok]).abs() / lid[ok]
                    e['depth_err'][f'{tag}_{stage}'] = [float(err.sum()), int(ok.sum())]
            out.append(e)
    return out, px


def g0_entries(cur, key):
    return [dict(e[key], dino=e['dino'], attn=e['attn']) for e in cur]


def render_stats(g, w2c, K, m):
    """the round-1 render() plus: rendering-contribution weight of every Gaussian = summed alpha-blending weight over the
    target-mask pixels (gradient of the rendered colour sum w.r.t. the colour), and gsplat's projected 2D Gaussians."""
    col = g[1].detach().clone().requires_grad_()
    with torch.enable_grad():
        r, a, meta = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=col, viewmats=w2c[None], Ks=K[None],
                                   width=W_, height=H_, render_mode='RGB+ED')
        w, = torch.autograd.grad(r[0, :, :, 0][m].sum(), col)
    r, alpha = r.detach(), a[0, ..., 0].detach()
    con = meta['conics'].detach().double()
    det = (con[:, 0] * con[:, 2] - con[:, 1] ** 2).clamp(min=1e-12)
    tr = (con[:, 0] + con[:, 2]) / det
    radius = ((tr + (tr * tr - 4 / det).clamp(min=0).sqrt()) / 2).sqrt()        # major-axis std in pixels (incl. 0.3 px^2)
    return r[0, ..., :3].permute(2, 0, 1), r[0, ..., 3], alpha, w[:, 0].clamp(min=0).double(), radius, meta['gaussian_ids'].long()


def hist(name, x, w=None):
    """values outside the edges go to the first / last bin."""
    e = torch.tensor(EDGES[name], dtype=torch.float32, device='cuda')
    i = (torch.bucketize(x.float().contiguous(), e, right=True) - 1).clamp(0, len(e) - 2)
    return torch.bincount(i, None if w is None else w.double(), minlength=len(e) - 1).double()


def gauss_values(g):
    return dict(opacity=g[2], scale_max=g[3].amax(1), scale_gm=g[3].clamp(min=1e-9).log().mean(1).exp())


def yaw_deg(box):
    R = quat_R(box['quat'])
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def box_offset(a, ref):
    return [float(np.linalg.norm(np.array(a['center']) - np.array(ref['center']))), abs((yaw_deg(a) - yaw_deg(ref) + 180) % 360 - 180)]


@torch.no_grad()
def run_vehicle(sc, v, g0, codec, var, M, dggt_all, caches, lidar, pano, pool):
    i = v['inst']
    refs = dict(new=references(sc, i, pano), old=lidar_reference(sc, i))
    trees = {n: cKDTree(r) for n, r in refs.items()}
    res = dict(v, lidar_ref_points={n: len(r) for n, r in refs.items()}, rows=[], depth_pairs=[], geometry=[], latent=[], ownership=[],
               inputs=[], input_geometry=[], input_depth=[], gauss_hist=[], render_hist=[], too_few_tokens=[], box_variation=[])
    stationary = v['motion'] == 'stationary'
    if stationary:
        ann = [b for k in sc.meta['boxes'] for b in k['boxes'] if b['inst'] == i]
        off = np.array([box_offset(a, b) for a in ann for b in ann])
        res['box_annotations'] = dict(n=len(ann), max_center_dist_m=float(off[:, 0].max()), max_yaw_diff_deg=float(off[:, 1].max()))
    S = torch.from_numpy(sc.w2s)                                         # global -> scene frame
    origin = torch.from_numpy(sc.origin)
    s2o_R = S[:3, :3].T.float().cuda()                                   # scene -> origin frame (dataset world - origin)
    s2o_t = (-S[:3, :3].T @ S[:3, 3] - origin).float().cuda()
    for mode in ['mono', 'multi']:
        src = {k: source_views(sc, i, k, mode, caches[k], dggt_all[k], lidar) for k in v['chunks']}
        orbit_sets = None
        for n_k, k in enumerate(v['chunks']):
            cur, px = src[k]
            res['ownership'].append(dict(mode=mode, chunk=k, views=len(cur), **px))
            if not cur:
                continue
            key = dict(mode=mode, chunk=k)
            box_ref = box_at(sc.meta['boxes'], i, sc.time(sc.chunks[k][len(sc.chunks[k]) // 2], 0)) or box_at(sc.meta['boxes'], i, sc.time(cur[0]['t'], cur[0]['c']))
            sets = {}
            runs = [('D3', g0_entries(cur, 's1')), ('D2', g0_entries(cur, 's4'))]                       # D3 first
            if stationary:
                scene_entries = []
                for e in g0_entries(cur, 's4'):
                    X = ((e['X'].double() + origin.cuda()) @ S[:3, :3].T.cuda() + S[:3, 3].cuda()).float()
                    scene_entries.append(dict(e, local=X, dir=e['world_dir'] @ S[:3, :3].T.float().cuda()))
                runs.append(('D4', scene_entries))
                off = np.array([box_offset(e['box'], box_ref) for e in cur])
                res['box_variation'].append(dict(**key, source_max_center_dist_m=float(off[:, 0].max()), source_max_yaw_diff_deg=float(off[:, 1].max())))
            for name, entries in runs:
                d, p = g0_input(entries)
                tokens = len(torch.unique(torch.floor(p['X'] / VOXEL).long(), dim=0))
                res['inputs'].append(dict(**key, input=name, points=len(p['X']), voxels_025=tokens))
                if d is None:
                    res['too_few_tokens'].append(dict(**key, input=name))
                    continue
                z, anchor = g0.encode(d, None)
                zh = codec(z)
                res['latent'].append(dict(**key, input=name, tokens=len(z), mse_over_var=float(((zh - z) ** 2).mean()) / var))
                for suffix, latent in [('128', z), ('16', zh)]:
                    g = g0.decode(latent, anchor)[0]
                    if name == 'D4':
                        R, co = R_t(box_ref, sc.origin)
                        g = place(g, s2o_R, s2o_t)
                        g = [(g[0] - co) @ R, g[1], g[2], g[3], quat_mul(mat_to_quat(R.T.double()), g[4])]
                    sets[f'{name}_{suffix}'] = g
                del d, p, z, zh
            if 'D2_128' not in sets:                              # round 1 skips the chunk
                continue
            sets['D0'] = [torch.cat([e['d0'][a] for e in cur]) for a in range(5)]
            sets['D1'] = [torch.cat([e['d1'][a] for e in cur]) for a in range(5)]
            # input points before / after the box filter
            for stride, own, pre in [(4, 's4', 'pre4'), (1, 's1', 'pre1')]:
                for stage, x in [('before', torch.cat([e[pre] for e in cur])), ('after', torch.cat([e[own]['local'] for e in cur]))]:
                    for rn in refs:
                        res['input_geometry'].append(dict(**key, stride=stride, stage=stage, ref=rn, **point_geometry(x, refs[rn], trees[rn])))
            res['input_depth'].append(dict(**key, **{n: [sum(e['depth_err'][n][a] for e in cur) for a in range(2)] for n in cur[0]['depth_err']}))
            for name, g in sets.items():
                for rn in refs:
                    res['geometry'].append(dict(**key, variant=name, ref=rn, gaussians=len(g[0]), gaussians_opa005=int((g[2] > 0.05).sum()),
                                                **geometry(g, refs[rn], trees[rn], box_ref)))
                res['gauss_hist'].append(dict(**key, variant=name, **{n: hist(n, x).cpu().tolist() for n, x in gauss_values(g).items()}))
            # background shared by all variants (round 1)
            bg_sets = []
            for grp in ['front', 'back']:
                D = dggt_all[k][grp]
                bg = D['bg'].clone()
                for j, (t, c) in enumerate(D['views']):
                    m = vehicle_mask(sc, t, c).get(i)
                    if m is not None:
                        bg[0, j] &= ~m.cpu()
                St = static_set(None, D['pm'].cuda(), D['gs'].cuda(), D['dy'].cuda(), D['conf'].cuda(), bg.cuda(), D['ts'].cuda())
                bg_sets.append([St['means'], St['rgb'], St['opa'], St['scl'], St['rot']])
            bg_g = [torch.cat([a[n] for a in bg_sets]) for n in range(5)]
            kfs = sc.chunks[k]
            used = {(e['t'], e['c']) for e in cur}
            targets = [('input_kf', t, c, t) for t, c in sorted(used)]
            targets += [('heldtime', 500 + t, c, t) for t in kfs[:-1] if t in sc.meta['sweeps'] for c in CAMS[mode]]
            if mode == 'mono':
                targets += [('heldcam', t, c, t) for t in kfs for c in range(1, 6)]
            hists, panel = {}, None
            for kind, t, c, kf in targets:
                m = vehicle_mask(sc, t, c).get(i)
                box = box_at(sc.meta['boxes'], i, sc.time(t, c))
                if m is None or box is None or int(m.sum()) < MIN_PX or not ann_ok(sc, kf, i):
                    continue
                R, co = R_t(box, sc.origin)
                w2c, K = real_cam(sc, t, c, sc.origin)
                gt = sc.image(t, c).cuda()
                back = render(bg_g, w2c[None], K[None], H_, W_)[0][0]
                lids = dict(zip(['raw', 'comp'], lidar(t, c))) if t < 500 else {}
                row = dict(**key, kind=kind, t=t, c=c, has_history=any(src[j][0] for j in v['chunks'][:n_k]))
                if stationary:
                    row['box_offset_from_ref'] = box_offset(box, box_ref)
                out = {'BG': (back.clamp(0, 1), None, torch.zeros(H_, W_, device='cuda'), {})}
                for name, g in sets.items():
                    img, depth, alpha, w, radius, ids = render_stats(place(g, R, co), w2c, K, m)
                    comp = (img + (1 - alpha) * back).clamp(0, 1)
                    val = gauss_values(g)
                    wr, wsum = w[ids], float(w.sum())
                    st = dict(alpha_mean=float(alpha[m].mean()), alpha_ge_01=float((alpha[m] >= 0.1).float().mean()),
                              gaussians_in_view=len(ids), contributing=int((w > 0).sum()), contribution=wsum,
                              radius_px_median=float(radius.median()) if len(radius) else None)
                    if wsum > 0:
                        wmean = lambda x, ww: float((x.double() * ww).sum() / ww.sum())
                        st.update(opacity_w=wmean(val['opacity'], w), scale_max_w=float(np.exp(wmean(val['scale_max'].clamp(min=1e-9).log(), w))),
                                  radius_px_w=float(np.exp(wmean(radius.log(), wr))))
                    h = hists.setdefault((name, kind), {})
                    for n, x in val.items():
                        h[f'{n}_w'] = h.get(f'{n}_w', 0) + hist(n, x, w)
                    h['radius_px'] = h.get('radius_px', 0) + hist('radius_px', radius)
                    h['radius_px_w'] = h.get('radius_px_w', 0) + hist('radius_px', radius, wr)
                    h['alpha_mask'] = h.get('alpha_mask', 0) + hist('alpha', alpha[m])
                    out[name] = (comp, depth, alpha, st)
                # SSIM maps on the CPUs in parallel; same definitions as Metrics.masked
                shown = [torch.where(m[None], o[0], gt).clamp(0, 1) for o in out.values()]
                gt_np = gt.permute(1, 2, 0).cpu().numpy()
                ssim = list(pool.map(lambda x: structural_similarity(x, gt_np, channel_axis=2, data_range=1.0, full=True)[1].mean(-1),
                                     [x.permute(1, 2, 0).cpu().numpy() for x in shown]))
                common = torch.stack([out[n][2] >= 0.5 for n in BASE if n in out]).all(0)
                for (name, (comp, depth, alpha, st)), img, sm in zip(out.items(), shown, ssim):
                    lm = M.lp_map(img[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
                    sil = alpha >= 0.5
                    r = dict(px=int(m.sum()), psnr=float(-10 * torch.log10(((img - gt) ** 2).mean(0)[m].mean() + 1e-12)),
                             ssim=float(torch.from_numpy(sm).cuda()[m].mean()), lpips=float(lm[m].mean()), coverage=float(sil[m].float().mean()),
                             iou=float((sil & m).sum() / (sil | m).sum().clamp(min=1)))
                    if name != 'BG':
                        for tag, lid in lids.items():
                            for mname, extra in [('absrel', sil), ('absrel_common', common)]:
                                dm = m & extra & (lid > 0) & (lid < 80)
                                if int(dm.sum()) >= 5 and (mname == 'absrel' or name in BASE):
                                    r[f'{mname}_{tag}'] = float(((depth[dm] - lid[dm]).abs() / lid[dm]).mean())
                    res['rows'].append(dict(**row, variant=name, **r, **st))
                for a, b in PAIRS:
                    if a in out and b in out:
                        for tag, lid in lids.items():
                            dm = m & (out[a][2] >= 0.5) & (out[b][2] >= 0.5) & (lid > 0) & (lid < 80)
                            if int(dm.sum()) >= 5:
                                err = [float(((out[n][1][dm] - lid[dm]).abs() / lid[dm]).mean()) for n in (a, b)]
                                res['depth_pairs'].append(dict(**row, ref=tag, a=a, b=b, n=int(dm.sum()), absrel_a=err[0], absrel_b=err[1]))
                if kind == 'input_kf' and (panel is None or int(m.sum()) > panel[0]):
                    panel = (int(m.sum()), t, c, m, gt, {n: o[0] for n, o in out.items()})
            res['render_hist'] += [dict(**key, variant=n, kind=kind, **{a: b.cpu().tolist() for a, b in h.items()}) for (n, kind), h in hists.items()]
            if orbit_sets is None or any(src[j][0] for j in v['chunks'][:n_k]):          # same chunk as the round-1 figure
                orbit_sets = (k, sets, box_ref, max(cur, key=lambda e: len(e['s4']['z'])), panel)
        if orbit_sets:
            save_images(sc, v, mode, *orbit_sets)
    return res


def save_images(sc, v, mode, k, sets, box, e, panel):
    i = v['inst']
    az = [0, 45, 90, 180, 270]
    W, H = 260, 147
    canvas = Image.new('RGB', (90 + len(az) * W, 18 + len(SHOWN) * H + 200), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 4), f"{v['scene']} {i[:8]} {v['category']} {v['motion']} {mode} chunk {k}; azimuth about the object x (front) axis: " + str(az), fill='black')
    for row, name in enumerate(SHOWN):
        dr.text((4, 18 + row * H + H // 2), name if name in sets else f'{name} n/a', fill='black')
        for col, a in enumerate(az):
            if name in sets:
                canvas.paste(to_pil(orbit(sets[name], box, a)).resize((W, H)), (90 + col * W, 18 + row * H))
    gt = to_pil(sc.image(e['t'], e['c']))
    m = vehicle_mask(sc, e['t'], e['c'])[i].nonzero()
    y0, x0 = m.min(0).values.tolist(); y1, x1 = m.max(0).values.tolist()
    crop = gt.crop((max(0, x0 - 10), max(0, y0 - 10), min(W_, x1 + 10), min(H_, y1 + 10)))
    s = min(400 / crop.width, 190 / crop.height)
    canvas.paste(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s)))), (90, 18 + len(SHOWN) * H + 5))
    dr.text((4, 18 + len(SHOWN) * H + 90), 'source image', fill='black')
    canvas.save(f"{OUT}/images/{i[:8]}_{mode}.png")
    if panel is None:
        return
    # composites at the input keyframe with the largest mask: whole composite (not masked), cropped around the mask
    _, t, c, mask, gt, comps = panel
    yx = mask.nonzero()
    y0, x0 = yx.min(0).values.tolist(); y1, x1 = yx.max(0).values.tolist()
    area = (max(0, x0 - 20), max(0, y0 - 20), min(W_, x1 + 20), min(H_, y1 + 20))
    names = ['image', 'BG'] + [n for n in SHOWN if n in comps]
    crops = [to_pil(gt if n == 'image' else comps[n]).crop(area) for n in names]
    s = min(420 / crops[0].width, 260 / crops[0].height)
    w, h = int(crops[0].width * s), int(crops[0].height * s)
    canvas = Image.new('RGB', (5 * (w + 6), 2 * (h + 18) + 18), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 4), f"{v['scene']} {i[:8]} {mode} input keyframe t={t} cam={c}", fill='black')
    for n, (name, x) in enumerate(zip(names, crops)):
        ox, oy = (n % 5) * (w + 6), 18 + (n // 5) * (h + 18)
        dr.text((ox + 4, oy + 2), name, fill='black')
        canvas.paste(x.resize((w, h), Image.NEAREST), (ox, oy + 16))
    canvas.save(f"{OUT}/images/{i[:8]}_{mode}_target.png")


def reproduction(res):
    """re-rendered D0 / D2 against the stored round-1 rows: same targets, largest absolute difference per metric."""
    old = json.load(open(f"{R1}/{res['inst'][:8]}.json"))
    names = dict(V0='D0', V1='D2_128', V2='D2_16')
    key = lambda r, n: (n, r['mode'], r['chunk'], r['kind'], r['t'], r['c'])
    a = {key(r, names[r['variant']]): r for r in old['rows'] if r['variant'] in names}
    b = {key(r, r['variant']): r for r in res['rows'] if r['variant'] in names.values()}
    assert a.keys() == b.keys(), (len(a), len(b), list(a.keys() ^ b.keys())[:5])
    out = dict(rows=len(a))
    for m, new in [('psnr', 'psnr'), ('ssim', 'ssim'), ('lpips', 'lpips'), ('coverage', 'coverage'), ('iou', 'iou'), ('absrel', 'absrel_raw')]:
        assert all((m in a[k]) == (new in b[k]) for k in a), m
        out[m] = max([abs(a[k][m] - b[k][new]) for k in a if m in a[k]], default=0.0)
    g = {(names[x['variant']], x['mode'], x['chunk']): x for x in old['geometry'] if x['variant'] in names}
    h = {(x['variant'], x['mode'], x['chunk']): x for x in res['geometry'] if x['ref'] == 'old' and x['variant'] in names.values()}
    assert g.keys() == h.keys()
    out['geometry_old_ref_acc05'] = max([abs(g[k]['acc_05'] - h[k]['acc_05']) for k in g if 'acc_05' in g[k]], default=0.0)
    return out


if __name__ == '__main__':
    t0 = time.time()
    os.makedirs(f'{OUT}/images', exist_ok=True)
    scenes = {n: Scene6(n) for n in sorted({m['scene'] for m in manifests(ROOT, 'val')})}
    chosen = json.load(open(f'{R1}/selection.json'))['chosen']
    model, M = load_model('waymo'), Metrics()
    g0 = load_g0()
    pca = torch.load(f'{B_}/stage8/results/a/pca.pt')
    codec = Codec(pca, 16, pca_only=True).cuda()
    pool = ThreadPoolExecutor(CPUS)
    for name in sorted({c['scene'] for c in chosen}):
        todo = [c for c in chosen if c['scene'] == name and not os.path.exists(f"{OUT}/{c['inst'][:8]}.json")]
        if not todo:
            continue
        sc = scenes[name]
        pano = dict(np.load(f'{sc.dir}/panoptic_veh.npz'))
        depth_cache, check = {}, [0, 0]

        def lidar(t, c):
            """(raw, motion-compensated) sparse LiDAR depth of a keyframe camera."""
            if (t, c) not in depth_cache:
                d, n_in, n_removed = lidar_depth_comp(sc, pano, t, c)
                check[0] += n_in; check[1] += n_removed
                depth_cache[(t, c)] = (sc.lidar_depth(t, c).cuda(), d.cuda())
            return depth_cache[(t, c)]
        caches, dggt_all, diffs = {}, {}, {}
        for k in sorted({k for c in todo for k in c['chunks']}):
            d = f'{ROOT}/{name}/c{k}'
            with ThreadPoolExecutor(4) as io:
                caches[k] = dict(zip(['mono', 'front', 'back', 'dino'], io.map(lambda g: torch.load(f'{d}/{g}.pt'), ['mono', 'front', 'back', 'dino'])))
            dggt_all[k], diffs[k] = dggt_chunk(model, sc, k, caches[k])
            print(name, k, 'DGGT done, relative depth difference to cache', diffs[k], f'{time.time() - t0:.0f}s', flush=True)
        for c in todo:
            res = run_vehicle(sc, c, g0, codec, pca['var'], M, dggt_all, caches, lidar, pano, pool)
            res['depth_diff_to_cache'] = {k: diffs[k] for k in c['chunks']}
            res['reproduction'] = reproduction(res)
            res['lidar_comp_check'] = dict(vehicle_points_in_image=check[0], stored_points_removed=check[1])
            tmp = f"{OUT}/{c['inst'][:8]}.tmp"
            json.dump(res, open(tmp, 'w')); os.replace(tmp, f"{OUT}/{c['inst'][:8]}.json")
            print(name, c['inst'][:8], 'rows', len(res['rows']), 'reproduction', res['reproduction'], 'lidar', res['lidar_comp_check'],
                  f'{time.time() - t0:.0f}s', f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    print(f'dyn2 done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
