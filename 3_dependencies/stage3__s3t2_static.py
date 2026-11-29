"""Task 2, static scene: union of per-chunk static Gaussians (front camera only) for different chunk sets.
usage: s3t2_static.py CKPT SCENE [SCENE ...] -> stage3/results/t2_static/<ckpt>/<scene>.json

Geometry: real cameras (calibration + ego pose) + DGGT depth times a per-chunk scale: 'ego' (LiDAR-free) or
'lidar' (oracle). Static Gaussians of a chunk = released static set (DGGT non-sky, dynamic logit < 0.5, opacity x
(1 - p_dyn)); NO lifespan fading across chunks. Sky: that of the current chunk,
sampled with its real cameras. No dynamic Gaussians.
Every interior chunk k is 'current' once. Variants: cur [k], prev_cur [k-1,k], past_all [0..k], cur_future [k..],
full [all].
Targets: input = current keyframes (front); heldtime = front sweeps between them; heldcam = the other 5 cameras at the
current keyframes; shift = front poses moved 1/2 m left/right/up at every 2nd keyframe (no ground truth).
Evaluation pixels (static_eval): see s3_nus.masks_of. ORACLE visibility from the accumulated LiDAR map: a target
pixel with map depth (<= 80 m) is 'seen' by a chunk if its 3D point projects into any input frame of the chunk, not
behind the map surface there (z <= 1.05 z_map + 0.3 m) and not onto a moving-box pixel.
  current / hist_only / fut_only / past_and_fut (both, not current) / never / unknown (no map depth)
PREDICTED coverage: rendered alpha >= 0.5; 'newly' = covered by the variant and not by cur, 'common' = by both.
"""
import json, os, sys, time
from s3_nus import *
from torchvision.utils import save_image

SHIFTS = {'left1': (-1, 0), 'left2': (-2, 0), 'right1': (1, 0), 'right2': (2, 0), 'up1': (0, -1), 'up2': (0, -2)}


def map_depth(cloud, w2c, K, h, w):
    """z-buffer of the map points, 3x3 pixel splat -> [h,w], inf where empty."""
    cam = cloud @ w2c[:3, :3].T + w2c[:3, 3]
    m = (cam[:, 2] > 1.0) & (cam[:, 2] < 80)
    cam = cam[m]
    p = cam @ K.T
    u, v = (p[:, 0] / p[:, 2]).floor().long(), (p[:, 1] / p[:, 2]).floor().long()
    z = torch.full((h * w,), float('inf'), device='cuda')
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            z.scatter_reduce_(0, vv[ok] * w + uu[ok], cam[ok, 2], 'amin')
    return z.reshape(h, w)


def observed(X, frames):
    """X [M,3] -> [M] seen by any of the input frames (w2c, K, map depth, moving mask)."""
    seen = torch.zeros(len(X), dtype=torch.bool, device='cuda')
    for w2c, K, z, moving in frames:
        h, w = z.shape
        cam = X @ w2c[:3, :3].T + w2c[:3, 3]
        p = cam @ K.T
        u, v = (p[:, 0] / p[:, 2].clamp(min=1e-3)).floor().long(), (p[:, 1] / p[:, 2].clamp(min=1e-3)).floor().long()
        ok = (cam[:, 2] > 1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
        seen |= ok & (cam[:, 2] <= 1.05 * z[v, u] + 0.3) & ~moving[v, u]
    return seen


if __name__ == '__main__':
    ckpt, scenes = sys.argv[1], sys.argv[2:]
    OUT = f'{S3}/results/t2_static/{ckpt}'
    os.makedirs(f'{OUT}/images', exist_ok=True)
    model, M = load_model(ckpt), Metrics()
    for name in scenes:
        path = f'{OUT}/{name}.json'
        if os.path.exists(path):
            continue
        t_start = time.time(); torch.cuda.reset_peak_memory_stats()
        sc = NusFull(name)
        N = len(sc.chunks)
        t0 = time.time()
        Ps = [cached_chunk(model, sc, ckpt, k) for k in range(N)]
        t_encode = time.time() - t0
        scales = chunk_scales(Ps, sc)
        cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
        in_frames = []
        for kfs in sc.chunks:
            fr = []
            for t in kfs:
                w2c, K = real_cam(sc, t, 0, sc.origin)
                fr.append((w2c, K, map_depth(cloud, w2c, K, *sc.net_size(0)), masks_of(sc, t, 0)['moving']))
            in_frames.append(fr)
        res = dict(scene=name, category=sc.meta['category'], chunks=sc.chunks, scales=scales, rows=[], size={},
                   t_encode_s=t_encode, feature_floats_per_image=9216 * (sc.net_size(0)[0] // 14) * 37,
                   cache_bytes=sum(os.path.getsize(f'{S3}/cache/chunks/{ckpt}/{name}_c{k}.pt') for k in range(N)))
        for geom in ['ego', 'lidar']:
            if scales[geom] is None:
                res['size'][geom] = 'no ego motion in this scene'
                continue
            sets, occ = [], []
            for k, P in enumerate(Ps):
                pm, gs = real_geometry(P, sc, np.full(len(sc.chunks[k]), scales[geom][k]), sc.origin)
                S = static_set(P, pm, gs, P['dy'], P['gs_conf'], P['bg'], P['timestamps'])
                sets.append([S['means'], S['rgb'], S['opa'], S['scl'], S['rot']])
                st = (P['bg'][0] & (P['dy'][0] < 0.5))[:, 7::14, 7::14]
                occ.append(dict(pix=torch.unique(torch.floor(S['means'] / 0.25).long(), dim=0),
                                pix_opaque=torch.unique(torch.floor(S['means'][S['opa'] > 0.1] / 0.25).long(), dim=0),
                                patch=torch.unique(torch.floor(pm[0][:, 7::14, 7::14][st] / 0.25).long(), dim=0),
                                n_gauss=len(S['means']), n_patches=int(st.sum())))
            res['size'][geom] = dict(
                per_chunk=[{n: (len(v) if torch.is_tensor(v) else v) for n, v in o.items()} for o in occ],
                full={n: len(torch.unique(torch.cat([o[n] for o in occ]), dim=0)) for n in ['pix', 'pix_opaque', 'patch']})
            for k in range(1, N - 1):
                P, kfs, s_cur = Ps[k], sc.chunks[k], scales[geom][k]
                sky = real_sky(model, P, sc, s_cur)
                variants = {'cur': [k], 'prev_cur': [k - 1, k], 'past_all': list(range(k + 1)),
                            'cur_future': list(range(k, N)), 'full': list(range(N))}
                gsets = {v: [torch.cat([sets[j][a] for j in ids]) for a in range(5)] for v, ids in variants.items()}
                targets = [('input', t, 0, None) for t in kfs]
                targets += [('heldtime', 500 + t, 0, None) for t in kfs[:-1] if t in sc.meta['sweeps']]
                targets += [('heldcam', t, c, None) for t in kfs for c in range(1, 6)]
                targets += [('shift', t, 0, n) for t in kfs[::2] for n in SHIFTS]
                mid = kfs[len(kfs) // 2]
                show = {('heldcam', mid, 1, None), ('heldcam', mid, 3, None), ('heldcam', mid, 5, None),
                        ('heldtime', 500 + mid, 0, None), ('shift', mid, 0, 'left2'), ('input', mid, 0, None)}
                for split, t, c, shift in targets:
                    h, w = sc.net_size(c)
                    T = sc.c2w[t, c].copy()
                    if shift:
                        D = np.eye(4); D[0, 3], D[1, 3] = SHIFTS[shift]
                        T = T @ D
                    Tl = T.copy(); Tl[:3, 3] -= sc.origin
                    w2c = torch.from_numpy(np.linalg.inv(Tl)).float().cuda()
                    K = torch.from_numpy(sc.net_K(c, t)).float().cuda()
                    rel = np.linalg.inv(sc.c2w[kfs[0], 0]) @ T
                    rel[:3, 3] /= s_cur
                    sky_img = sky(torch.from_numpy(np.linalg.inv(rel)).float().cuda(), K, h, w, False)
                    z = map_depth(cloud, w2c, K, h, w)
                    msk = masks_of(sc, t, c)
                    ev = msk['static_eval'] if not shift else torch.isfinite(z)
                    known = ev & torch.isfinite(z)
                    v_, u_ = torch.nonzero(known, as_tuple=True)
                    cam = torch.stack([(u_ + 0.5 - K[0, 2]) / K[0, 0], (v_ + 0.5 - K[1, 2]) / K[1, 1],
                                       torch.ones_like(u_, dtype=torch.float32)], 1) * z[v_, u_][:, None]
                    c2w = torch.linalg.inv(w2c.double()).float()
                    X = cam @ c2w[:3, :3].T + c2w[:3, 3]
                    seen = torch.stack([observed(X, f) for f in in_frames])          # [N chunks, M]
                    cur, past, fut = seen[k], seen[:k].any(0), seen[k + 1:].any(0)

                    def region(x):
                        r = torch.zeros_like(ev); r[v_[x], u_[x]] = True
                        return r

                    regions = dict(eval=ev, current=region(cur), hist_only=region(past & ~cur & ~fut), fut_only=region(fut & ~cur & ~past),
                                   past_and_fut=region(past & fut & ~cur), never=region(~(cur | past | fut)), unknown=ev & ~torch.isfinite(z))
                    gt = None if shift else sc.image(t, c).cuda()
                    cur_cov, imgs = None, {}
                    for vn, g in gsets.items():
                        torch.cuda.synchronize(); tr = time.time()
                        rgb, _, alpha = raster(g, w2c, K, h, w)
                        torch.cuda.synchronize(); tr = time.time() - tr
                        img = (alpha[..., None] * rgb + (1 - alpha[..., None]) * sky_img).permute(2, 0, 1).clamp(0, 1)
                        cov = alpha >= 0.5
                        cur_cov = cov if vn == 'cur' else cur_cov
                        R = dict(regions, newly=ev & cov & ~cur_cov, common=ev & cov & cur_cov)
                        row = dict(geom=geom, k=k, variant=vn, split=split, frame=t, cam=c, shift=shift, n_gauss=len(g[0]), t_render_s=tr,
                                   region_px={n: int(m.sum()) for n, m in R.items()},
                                   region_cov={n: float(cov[m].float().mean()) for n, m in R.items() if m.any()})
                        if not shift:
                            row['regions'] = M.masked(img, gt, R, alpha)
                        res['rows'].append(row)
                        imgs[vn] = img
                    if geom == 'ego' or scales['ego'] is None:
                        if k == N // 2 and (split, t, c, shift) in show:
                            row_imgs = ([gt] if gt is not None else [torch.zeros_like(imgs['cur'])]) + list(imgs.values())
                            save_image(torch.stack(row_imgs), f'{OUT}/images/{name}_{geom}_{split}_f{t}_c{c}{"_" + shift if shift else ""}.png', nrow=6)
                print(name, geom, 'chunk', k, flush=True)
            del sets, occ
            torch.cuda.empty_cache()
        res['runtime_s'] = time.time() - t_start
        res['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 2**30
        json.dump(res, open(path, 'w'))
        print(name, f"{res['runtime_s']:.0f}s peak {res['peak_mem_gb']:.1f} GB", flush=True)
        del Ps
        torch.cuda.empty_cache()
