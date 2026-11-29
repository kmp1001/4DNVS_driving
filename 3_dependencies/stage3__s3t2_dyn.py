"""Task 2, dynamic objects (vehicles). ORACLE inputs: nuScenes 3D box trajectories and instance ids (LiDAR-annotated).
usage: s3t2_dyn.py CKPT SCENE [SCENE ...] -> stage3/results/t2_dyn/<ckpt>/<scene>.json

Mask of an instance in an image = projected box (nearer box wins overlaps) AND SegFormer car/truck/bus/train.
Observations: front-camera keyframes with >= 100 mask pixels; its Gaussians = those mask pixels (raw opacity).
Targets (per chunk k, every chunk): front sweeps between current keyframes and the 5 other cameras at current
keyframes, instance mask >= 400 px there, nuScenes visibility >= 3 and >= 10 LiDAR points at that keyframe, and at
least one observation inside chunk k.
Variants   single      latest observation of chunk k not after the target keyframe          (motion compensated)
           cur_comp    all observations of chunk k                                          (compensated)
           past_comp   all observations of any chunk not after the target keyframe          (compensated)
           full_nocomp all observations of the scene, left at their observed world position
           full_comp   all observations of the scene                                        (compensated)
Compensation: world -> box frame at the observation time -> world at the target time (boxes interpolated).
Crops: 'mask' (all mask pixels) and 'maskbox' (additionally the 3D point inside the observation-time box + 0.5 m).
Composite = static set of chunk k without this instance's pixels + object Gaussians + chunk-k sky.
Metrics on the target mask; 'sil' = pixels where the object's accumulated alpha in the composite is >= 0.5.
Geometry 'ego' and 'lidar' as in s3t2_static.py.
"""
import json, os, sys, time
from s3_nus import *
from torchvision.utils import save_image

VARIANTS = ['single', 'cur_comp', 'past_comp', 'full_nocomp', 'full_comp']


def R_t(box, origin):
    return torch.from_numpy(quat_R(box['quat'])).float().cuda(), torch.from_numpy(np.array(box['center']) - origin).float().cuda()


def vehicle_mask(sc, t, c):
    ids, names = instance_map(sc, t, c)
    veh = torch.isin(sc.seg(t, c).cuda(), torch.tensor(VEH_SEG, device='cuda', dtype=torch.uint8))
    return {i: (ids == n) & veh for n, i in enumerate(names) if sc.meta['instances'][i]['vehicle']}


def appearance(pts, rgb, fid, voxel=0.2):
    """std across frames of the per-frame mean colour in voxels seen by >= 2 frames."""
    _, vid = torch.unique(torch.floor(pts / voxel).long(), dim=0, return_inverse=True)
    pair, pid = torch.unique(torch.stack([vid, fid], 1), dim=0, return_inverse=True)
    cnt = torch.zeros(len(pair), device='cuda').index_add_(0, pid, torch.ones(len(pid), device='cuda'))
    mean = torch.zeros(len(pair), 3, device='cuda').index_add_(0, pid, rgb) / cnt[:, None]
    nv = int(vid.max()) + 1
    k = torch.zeros(nv, device='cuda').index_add_(0, pair[:, 0], torch.ones(len(pair), device='cuda'))
    s = torch.zeros(nv, 3, device='cuda').index_add_(0, pair[:, 0], mean)
    q = torch.zeros(nv, 3, device='cuda').index_add_(0, pair[:, 0], mean ** 2)
    multi = k >= 2
    if not multi.any():
        return dict(std=None, frac_points_multi=0.0)
    var = (q[multi] / k[multi, None] - (s[multi] / k[multi, None]) ** 2).clamp(min=0)
    return dict(std=float(var.sqrt().mean()), frac_points_multi=float(multi[vid].float().mean()))


if __name__ == '__main__':
    ckpt, scenes = sys.argv[1], sys.argv[2:]
    OUT = f'{S3}/results/t2_dyn/{ckpt}'
    os.makedirs(f'{OUT}/images', exist_ok=True)
    model, M = load_model(ckpt), Metrics()
    for name in scenes:
        path = f'{OUT}/{name}.json'
        if os.path.exists(path):
            continue
        t_start = time.time(); torch.cuda.reset_peak_memory_stats()
        sc = NusFull(name)
        Ps = [cached_chunk(model, sc, ckpt, k) for k in range(len(sc.chunks))]
        scales = chunk_scales(Ps, sc)
        boxes = sc.meta['boxes']
        obs = {}                                              # instance -> [(keyframe, chunk, view index, mask)]
        mask_recall = []
        pano = np.load(f'{sc.dir}/panoptic_veh.npz')
        for k, kfs in enumerate(sc.chunks):
            for vi, t in enumerate(kfs):
                vm = vehicle_mask(sc, t, 0)
                bx = boxes_at(sc, t, 0)
                pts = pano[str(t)] + sc.origin
                T = np.linalg.inv(sc.c2w[t, 0])
                for i, m in vm.items():
                    if int(m.sum()) >= 100:
                        obs.setdefault(i, []).append((t, k, vi, m))
                    # spot check against panoptic LiDAR: vehicle points inside the box that fall inside the mask
                    p = pts[inside(pts, bx[i], 0.1)]
                    p = p @ T[:3, :3].T + T[:3, 3]
                    p = p[p[:, 2] > 1]
                    if len(p) < 10:
                        continue
                    q = p @ sc.net_K(0, t).T
                    u, v = (q[:, 0] / q[:, 2]).astype(int), (q[:, 1] / q[:, 2]).astype(int)
                    ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
                    if ok.sum() >= 10:
                        mask_recall.append(float(m[torch.from_numpy(v[ok]).cuda(), torch.from_numpy(u[ok]).cuda()].float().mean()))
        res = dict(scene=name, category=sc.meta['category'], scales=scales, rows=[], appearance=[], mask_panoptic_recall=mask_recall)
        targets = []
        for k, kfs in enumerate(sc.chunks):
            tg = [(k, 'heldtime', 500 + t, 0, t) for t in kfs[:-1] if t in sc.meta['sweeps']]
            tg += [(k, 'heldcam', t, c, t) for t in kfs for c in range(1, 6)]
            for _, split, t, c, kf in tg:
                vm = vehicle_mask(sc, t, c)
                ann = {b['inst']: b for b in boxes[kf]['boxes']}
                for i, m in vm.items():
                    if i in ann and int(m.sum()) >= 400 and ann[i]['visibility'] >= 3 and ann[i]['n_lidar'] >= 10 \
                            and any(o[1] == k for o in obs.get(i, [])):
                        targets.append((k, split, t, c, kf, i, m))
        best = max(targets, key=lambda x: int(x[6].sum()) * sc.meta['instances'][x[5]]['moving'], default=None)
        for geom in ['ego', 'lidar']:
            if scales[geom] is None:
                continue
            G = [real_geometry(P, sc, np.full(len(sc.chunks[k]), scales[geom][k]), sc.origin) for k, P in enumerate(Ps)]
            cache = {}

            def observation(i, o, crop):
                key = (i, o[0], crop)
                if key not in cache:
                    t, k, vi, m = o
                    pm, gs = G[k]
                    box = box_at(boxes, i, sc.time(t, 0))
                    X = pm[0, vi][m]
                    rgb, opa, scl, rot = get_split_gs(gs[:, vi], m[None])
                    img = Ps[k]['images'][0, vi].permute(1, 2, 0)[m]
                    if crop == 'maskbox':
                        keep = torch.from_numpy(inside((X.cpu().numpy().astype(np.float64) + sc.origin), box, 0.5)).cuda()
                        X, rgb, opa, scl, rot, img = X[keep], rgb[keep], opa[keep], scl[keep], rot[keep], img[keep]
                    cache[key] = (X, rgb, opa, scl, rot, img, box, t)
                return cache[key]

            for k, split, t, c, kf, i, m in targets:
                P = Ps[k]
                h, w = sc.net_size(c)
                w2c, K = real_cam(sc, t, c, sc.origin)
                if ('sky', k) not in cache:
                    cache[('sky', k)] = real_sky(model, P, sc, scales[geom][k])
                sw, _ = real_sky_cam(P, sc, t, c, scales[geom][k])
                sky_img = cache[('sky', k)](sw, K, h, w, False)
                bg_mask = P['bg'].clone()
                for o in obs[i]:
                    if o[1] == k:
                        bg_mask[0, o[2]] &= ~o[3]
                S = static_set(P, *G[k], P['dy'], P['gs_conf'], bg_mask, P['timestamps'])
                bg = [S['means'], S['rgb'], S['opa'], S['scl'], S['rot']]
                tbox = box_at(boxes, i, sc.time(t, c))
                gt = sc.image(t, c).cuda()
                sets = dict(single=[o for o in obs[i] if o[1] == k and o[0] <= kf][-1:], cur_comp=[o for o in obs[i] if o[1] == k],
                            past_comp=[o for o in obs[i] if o[0] <= kf], full_nocomp=obs[i], full_comp=obs[i])
                for crop in ['mask', 'maskbox']:
                    covered, shown = {}, []
                    for vn in VARIANTS:
                        parts = []
                        for o in sets[vn]:
                            X, rgb, opa, scl, rot, _, box, _t = observation(i, o, crop)
                            if vn != 'full_nocomp':
                                Ro, co = R_t(box, sc.origin); Rt, ct = R_t(tbox, sc.origin)
                                X = (X - co) @ Ro @ Rt.T + ct
                                rot = quat_mul(mat_to_quat((Rt @ Ro.T).double()), rot)
                            parts.append([X, rgb, opa, scl, rot])
                        obj = [torch.cat([p[a] for p in parts]) for a in range(5)] if parts else [x[:0] for x in bg]
                        g = [torch.cat([bg[a], obj[a]]) for a in range(5)]
                        rgb_, _, alpha = raster(g, w2c, K, h, w)
                        img = (alpha[..., None] * rgb_ + (1 - alpha[..., None]) * sky_img).permute(2, 0, 1).clamp(0, 1)
                        ind = torch.zeros_like(g[1]); ind[len(bg[0]):] = 1
                        contrib = raster([g[0], ind, g[2], g[3], g[4]], w2c, K, h, w)[0][..., 0]
                        sil = contrib >= 0.5
                        covered[vn] = m & sil
                        regions = dict(mask=m)
                        if 'single' in covered:
                            regions.update(newly_vs_single=m & sil & ~covered['single'], common_with_single=m & sil & covered['single'])
                        rec = M.masked(img, gt, regions, contrib, min_px=50)
                        res['rows'].append(dict(geom=geom, crop=crop, variant=vn, k=k, split=split, frame=t, cam=c, inst=i,
                                                moving=sc.meta['instances'][i]['moving'], category=sc.meta['instances'][i]['category'],
                                                mask_px=int(m.sum()), n_obs=len(sets[vn]), n_gauss_obj=len(obj[0]), coverage=float(sil[m].float().mean()),
                                                iou=float((sil & m).sum() / (sil | m).sum()), regions=rec))
                        shown.append(img)
                    if best is not None and (k, split, t, c, i) == (best[0], best[1], best[2], best[3], best[5]):
                        save_image(torch.stack([gt] + shown), f'{OUT}/images/{name}_{geom}_{crop}.png', nrow=3)
            # appearance consistency of all observations of every targeted instance
            for i in sorted({x[5] for x in targets}):
                for crop in ['mask', 'maskbox']:
                    if len(obs[i]) < 2:
                        continue
                    can, world, prgb, irgb, fid = [], [], [], [], []
                    for n, o in enumerate(obs[i]):
                        X, rgb, _, _, _, img, box, _t = observation(i, o, crop)
                        Ro, co = R_t(box, sc.origin)
                        can.append((X - co) @ Ro); world.append(X); prgb.append(rgb); irgb.append(img)
                        fid.append(torch.full((len(X),), n, device='cuda'))
                    prgb, irgb, fid = torch.cat(prgb), torch.cat(irgb), torch.cat(fid)
                    if len(fid) < 50:
                        continue
                    for frame, pts in [('canonical', torch.cat(can)), ('world', torch.cat(world))]:
                        a, b = appearance(pts, prgb, fid), appearance(pts, irgb, fid)
                        res['appearance'].append(dict(geom=geom, crop=crop, inst=i, moving=sc.meta['instances'][i]['moving'], frame=frame,
                                                      n_obs=len(obs[i]), pred_rgb_std=a['std'], image_rgb_std=b['std'],
                                                      frac_points_multi=a['frac_points_multi']))
            del G, cache
            torch.cuda.empty_cache()
            print(name, geom, len(targets), 'targets', flush=True)
        res['runtime_s'] = time.time() - t_start
        res['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 2**30
        json.dump(res, open(path, 'w'))
        print(name, f"{res['runtime_s']:.0f}s", flush=True)
        del Ps
        torch.cuda.empty_cache()
