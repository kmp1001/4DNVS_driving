"""Thin wrapper around the DGGT repo: same preprocessing, forward, Gaussian composition and sky handling as
inference.py (--mode 2 / --mode 3), but on an explicit list of (frame, camera) inputs and with arbitrary render cameras.
"""
import json, os, sys, time
W = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path.insert(0, f'{W}/work/dggt_official')   # pristine repo + the 4 edits in work/official.diff
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat.rendering import rasterization
from datasets.dataset import load_and_preprocess_images
from dggt.models.vggt import VGGT
from dggt.utils.pose_enc import pose_encoding_to_extri_intri
from dggt.utils.geometry import unproject_depth_map_to_point_map
from dggt.utils.gs import concat_list, get_split_gs
from inference import compute_metrics, alpha_t          # official functions, unchanged

CKPT = {k: f'{W}/weights/model_latest_{k}.pt' for k in ['waymo', 'nuscenes', 'argoverse']}
SKY_CLASS, MOVABLE = 10, [11, 12, 13, 14, 15, 16, 17, 18]


def load_model(name):
    model = VGGT().cuda()
    model.load_state_dict(torch.load(CKPT[name], map_location='cpu'), strict=True)
    return model.eval()


# ------------------------------------------------------------------------------------------------ data
class Scene:
    def __init__(self, name):
        self.name, self.dir = name, f'{W}/data/prepared/{name}'
        self.meta = json.load(open(f'{self.dir}/meta.json'))
        c = np.load(f'{self.dir}/calib.npz')
        self.K, self.c2w, self.size = c['K'], c['c2w'], c['size']

    def path(self, sub, t, c, ext):
        return f'{self.dir}/{sub}/{t:03d}_{c}.{ext}'

    def net_size(self, c):
        """(height, width) the official loader produces for camera c."""
        w, h = self.size[c]
        return int(round(h * (518 / w) / 14) * 14), 518

    def net_K(self, c, t, pad=(0, 0)):
        nh, nw = self.net_size(c)
        w, h = self.size[c]
        K = np.diag([nw / w, nh / h, 1.0]) @ self.K[t, c]
        K[0, 2] += pad[1]; K[1, 2] += pad[0]
        return K

    def image(self, t, c):
        """Ground-truth image at network resolution, [3,h,w] in [0,1] (official loader)."""
        return load_and_preprocess_images([self.path('images', t, c, 'jpg')])[0]

    def seg(self, t, c):
        nh, nw = self.net_size(c)
        return torch.from_numpy(np.array(Image.open(self.path('seg', t, c, 'png')).resize((nw, nh), Image.NEAREST)))

    def lidar_depth(self, t, c):
        """Sparse LiDAR z-depth (metres) on the network grid, 0 = no return."""
        nh, nw = self.net_size(c)
        w, h = self.size[c]
        p = np.load(self.path('lidar', t, c, 'npy'))
        u = np.floor(p[:, 0] * nw / w).astype(int); v = np.floor(p[:, 1] * nh / h).astype(int)
        ok = (u >= 0) & (u < nw) & (v >= 0) & (v < nh)
        u, v, z = u[ok], v[ok], p[ok, 2]
        order = np.argsort(-z)                      # nearest return wins
        d = np.zeros((nh, nw), np.float32)
        d[v[order], u[order]] = z[order]
        return torch.from_numpy(d)


def timestamps_for(frames, n_views):
    idx = np.array(frames) - frames[0]
    ts = idx / idx[-1] * (len(frames) / 4)                     # datasets/dataset.py
    return torch.from_numpy(np.repeat(ts, n_views))


def load_inputs(sc, frames, cams):
    views = [(t, c) for t in frames for c in cams]             # frame-major, as in datasets/dataset.py
    images = load_and_preprocess_images([sc.path('images', t, c, 'jpg') for t, c in views])
    masks = load_and_preprocess_images([sc.path('sky_masks', t, c, 'png') for t, c in views])
    H, Wd = images.shape[-2:]
    pads = [((H - sc.net_size(c)[0]) // 2, 0) for _, c in views]
    return dict(views=views, frames=list(frames), cams=list(cams), images=images, masks=masks, pads=pads,
                timestamps=timestamps_for(list(frames), len(cams)))


# ------------------------------------------------------------------------------------------------ forward
@torch.no_grad()
def predict(model, inp):
    images = inp['images'][None].cuda()
    sky = inp['masks'][None].cuda().permute(0, 1, 3, 4, 2)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.cuda.amp.autocast(dtype=torch.float32):
        pred = model(images)
    torch.cuda.synchronize()
    t_fwd = time.time() - t0
    P = assemble(pred, sky, images, inp['timestamps'].cuda())
    torch.cuda.synchronize()
    P['t_forward'], P['t_assemble'] = t_fwd, time.time() - t0 - t_fwd
    P['mem_alloc_gb'] = torch.cuda.max_memory_allocated() / 2**30
    P['mem_reserved_gb'] = torch.cuda.max_memory_reserved() / 2**30
    P['views'], P['pads'] = inp['views'], inp['pads']
    return P


def assemble(pred, sky, images, timestamps):
    """inference.py: cameras, depth unprojection, masks."""
    H, Wd = images.shape[-2:]
    ext, intr = pose_encoding_to_extri_intri(pred['pose_enc'], (H, Wd))
    bottom = torch.tensor([0., 0., 0., 1.], device=ext.device).view(1, 1, 4).expand(ext.shape[1], 1, 4)
    extrinsic = torch.cat([ext[0], bottom], dim=1)
    depth = pred['depth'][0]
    pm = unproject_depth_map_to_point_map(depth, ext[0], intr[0])[None, ...]
    pm = torch.from_numpy(pm).to(depth.device).float()
    return dict(w2c=extrinsic, K=intr[0], depth=depth[..., 0], point_map=pm, gs_map=pred['gs_map'],
                gs_conf=pred['gs_conf'], dy=pred['dynamic_conf'].squeeze(-1), bg=(sky == 0).any(dim=-1),
                images=images, timestamps=timestamps)


def static_set(P, point_map=None, gs_map=None, dy=None, conf=None, bg=None, timestamps=None):
    point_map = P['point_map'] if point_map is None else point_map
    gs_map = P['gs_map'] if gs_map is None else gs_map
    dy = P['dy'] if dy is None else dy
    conf = P['gs_conf'] if conf is None else conf
    bg = P['bg'] if bg is None else bg
    timestamps = P['timestamps'] if timestamps is None else timestamps
    m = bg & (dy < 0.5)                                         # raw logit threshold, as released
    rgb, opa, scl, rot = get_split_gs(gs_map, m)
    opa = opa * (1 - dy[m].sigmoid())
    frame = torch.nonzero(m, as_tuple=False)[:, 1]
    return dict(means=point_map[m].reshape(-1, 3), rgb=rgb, opa=opa, scl=scl, rot=rot, conf=conf[m], ts=timestamps[frame])


def dynamic_set(point_map, gs_map, dy, bg, i):
    m = bg[:, i]
    rgb, opa, scl, rot = get_split_gs(gs_map[:, i], m)
    return [point_map[:, i][m].reshape(-1, 3), rgb, opa * dy[:, i][m].sigmoid(), scl, rot]


def compose(S, t0, dyn_sets):
    g = [S['means'], S['rgb'], alpha_t(S['ts'], t0, S['opa'], gamma0=S['conf']), S['scl'], S['rot']]
    for d in dyn_sets:
        g = concat_list(g, d)
    return g


def raster(g, w2c, K, h, w):
    r, a, _ = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=g[1], viewmats=w2c[None].float(),
                            Ks=K[None].float(), width=w, height=h, render_mode='RGB+ED')
    return r[0, ..., :3], r[0, ..., 3], a[0, ..., 0]


class Sky:
    """model.sky_model: colours sampled from the input images once, then rendered for any camera."""
    def __init__(self, model, images, w2c, K):
        sm = model.sky_model
        K4 = torch.eye(4, device=K.device).repeat(len(K), 1, 1)
        K4[:, :3, :3] = K
        with torch.no_grad():
            col, mask, res = sm._get_background_color(source_images=images, source_extrinsics=w2c, intrinsics=K4)
        self.g = (sm.bg_pcd[mask], sm.bg_quat[mask], torch.exp(sm.bg_scales)[mask] + res,
                  sm.bg_opacity.squeeze(-1)[mask], col)
        # min / max over the input-view sky renders (inference.py --mode 2 renormalises the sky with these)
        base = torch.cat([self.render_raw(w2c[i:i + 4], K[i:i + 4], *images.shape[-2:]) for i in range(0, len(K), 4)])
        self.lo, self.hi = base.min(), base.max()

    def render_raw(self, w2c, K, h, w):
        m, q, s, o, c = self.g
        return rasterization(means=m, quats=q, scales=s, opacities=o, colors=c, viewmats=w2c.float(), Ks=K.float(),
                             width=w, height=h)[0]

    def __call__(self, w2c, K, h, w, minmax):
        x = self.render_raw(w2c[None], K[None], h, w)[0]
        return (x - self.lo) / (self.hi - self.lo + 1e-8) if minmax else x


def render_view(P, sky, S, dyn_sets, t0, w2c, K, h, w, minmax):
    g = compose(S, t0, dyn_sets)
    rgb, depth, alpha = raster(g, w2c, K, h, w)
    bg = sky(w2c, K, h, w, minmax)
    img = alpha[..., None] * rgb + (1 - alpha[..., None]) * bg
    return img.permute(2, 0, 1), depth, alpha, len(g[0])


# ------------------------------------------------------------------------------------------------ alignment with real calibration
def inv(T):
    return torch.linalg.inv(T)


def align(P, sc):
    """Metric scale s [metres per predicted unit] and camera errors against the real calibration."""
    views = P['views']
    ratios, per_view = [], []
    for i, (t, c) in enumerate(views):
        d = sc.lidar_depth(t, c).cuda()
        top = P['pads'][i][0]
        pred = P['depth'][i, top:top + d.shape[0]]
        m = (d > 0) & (d < 80) & (sc.seg(t, c).cuda() != SKY_CLASS)
        r = d[m] / pred[m]
        ratios.append(r); per_view.append(float(r.median()))
    s = float(torch.cat(ratios).median())
    c2w_pred = inv(P['w2c'].double())
    gt = torch.from_numpy(np.stack([sc.c2w[t, c] for t, c in views])).cuda()
    rel_p = inv(c2w_pred[0]) @ c2w_pred
    rel_g = inv(gt[0]) @ gt
    rot = [float(torch.rad2deg(torch.arccos(((torch.trace(rel_p[i, :3, :3].T @ rel_g[i, :3, :3]) - 1) / 2).clamp(-1, 1))))
           for i in range(len(views))]
    tp, tg = rel_p[:, :3, 3], rel_g[:, :3, 3]
    ng, np_ = tg.norm(dim=1), tp.norm(dim=1)
    moved = ng > 0.5
    s_traj = float(ng[moved].sum() / np_[moved].sum()) if moved.any() else None
    terr = (tp * s - tg).norm(dim=1)
    tdir = [float(torch.rad2deg(torch.arccos((F.cosine_similarity(tp[i], tg[i], dim=0)).clamp(-1, 1)))) if moved[i] else None
            for i in range(len(views))]
    fx_err, fy_err = [], []
    for i, (t, c) in enumerate(views):
        K = sc.net_K(c, t)
        fx_err.append(float(P['K'][i, 0, 0]) / K[0, 0] - 1); fy_err.append(float(P['K'][i, 1, 1]) / K[1, 1] - 1)
    return dict(scale_lidar=s, scale_lidar_per_view=per_view, scale_traj=s_traj, rot_err_deg=rot,
                trans_err_m=terr.tolist(), gt_trans_m=ng.tolist(), trans_dir_err_deg=tdir, fx_rel_err=fx_err, fy_rel_err=fy_err)


def pose_from_gt(P, sc, anchor, target_c2w, s):
    """w2c (predicted frame) of a real camera: predicted pose of input view `anchor` composed with the real relative pose
    anchor -> target, translation converted to predicted units with the metric scale s."""
    t, c = P['views'][anchor]
    rel = np.linalg.inv(sc.c2w[t, c]) @ target_c2w
    rel[:3, 3] /= s
    c2w = inv(P['w2c'][anchor].double()) @ torch.from_numpy(rel).cuda()
    return inv(c2w).float()


def nearest_input(P, sc, t, c):
    """input view of the same frame whose real viewing direction is closest to camera c."""
    cand = [i for i, (tt, _) in enumerate(P['views']) if tt == t]
    z = sc.c2w[t, c][:3, 2]
    return max(cand, key=lambda i: float(sc.c2w[t, P['views'][i][1]][:3, 2] @ z))


# ------------------------------------------------------------------------------------------------ metrics
def view_metrics(img, gt, alpha, depth_units, s, sc, t, c, lpips_fn):
    img, gt = img.clamp(0, 1), gt.cuda()
    psnr, ssim, lp = compute_metrics(img[None], gt[None], lpips_fn)
    seg = sc.seg(t, c).cuda()
    nonsky, cov = seg != SKY_CLASS, alpha >= 0.5
    se = ((img - gt) ** 2).mean(0)
    mp = lambda m: float(-10 * torch.log10(se[m].mean() + 1e-12)) if m.any() else None
    rec = dict(psnr=float(psnr), ssim=float(ssim), lpips=float(lp), psnr_nonsky=mp(nonsky), psnr_covered=mp(cov),
               coverage=float(cov.float().mean()), coverage_nonsky=float(cov[nonsky].float().mean()),
               sky_alpha=float(alpha[~nonsky].mean()) if (~nonsky).any() else None)
    gt_d = sc.lidar_depth(t, c).cuda()
    m = (gt_d > 0) & (gt_d < 80) & nonsky & cov
    pairs = None
    if m.any():
        d, g = depth_units[m] * s, gt_d[m]
        rec.update(abs_rel=float(((d - g).abs() / g).mean()), rmse=float(((d - g) ** 2).mean().sqrt()),
                   delta1=float((torch.maximum(d / g, g / d) < 1.25).float().mean()), n_depth=int(m.sum()),
                   depth_valid_frac=float(m.sum() / ((gt_d > 0) & (gt_d < 80) & nonsky).sum()))
        pairs = (depth_units[m].double().cpu(), g.double().cpu())
    return rec, pairs


def linear_aligned_rmse(pairs):
    """paper's D-RMSE: least-squares scale + shift (here one fit per window and split)."""
    if not pairs:
        return None
    p = torch.cat([a for a, _ in pairs]); g = torch.cat([b for _, b in pairs])
    A = torch.stack([p, torch.ones_like(p)], 1)
    x = torch.linalg.lstsq(A, g[:, None]).solution[:, 0]
    return float(((A @ x - g) ** 2).mean().sqrt())
