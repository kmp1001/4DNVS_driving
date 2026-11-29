"""Stage 3 shared code. Reuses scripts/dggt_lib.py and scripts/t2_common.py of Stage 0-2 unchanged.

Geometry variants
  pred  : released DGGT geometry (predicted cameras, predicted depth units). Real target cameras are brought into the
          predicted frame with one scale s [m / unit] (dggt_lib.pose_from_gt).
  real  : real intrinsics + real camera poses (dataset calibration + ego pose); DGGT supplies only per-pixel depth and
          Gaussian attributes (see real_geometry). World = dataset world minus `origin`.
  s_i is either from LiDAR (oracle) or from the ratio of real/predicted camera translations (ego, LiDAR-free input).
Sky is the released SkyGaussian of the encoded window, WITHOUT the mode-2 min-max renormalisation (as in mode 3):
'pred' samples and renders it with the predicted cameras; 'real' samples and renders it with the real cameras.
"""
import sys
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts')
from t2_common import *
import lpips
from skimage.metrics import structural_similarity

S3 = f'{W}/stage3'


@torch.no_grad()
def predict_full(model, inp):
    """dggt_lib.predict + depth_conf."""
    images = inp['images'][None].cuda()
    sky = inp['masks'][None].cuda().permute(0, 1, 3, 4, 2)
    with torch.cuda.amp.autocast(dtype=torch.float32):
        pred = model(images)
    P = assemble(pred, sky, images, inp['timestamps'].cuda())
    P['depth_conf'] = pred['depth_conf'][0]
    P['views'], P['pads'] = inp['views'], inp['pads']
    return P


def mat_to_quat(R):
    """rotation matrix -> (w,x,y,z)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R.cpu().numpy()).as_quat()
    return torch.from_numpy(q[[3, 0, 1, 2]]).float().cuda()


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def real_cam(sc, t, c, origin, pad=(0, 0)):
    """(w2c, K) of a real camera at network resolution, world = dataset world - origin."""
    T = sc.c2w[t, c].copy()
    T[:3, 3] -= origin
    return (torch.from_numpy(np.linalg.inv(T)).float().cuda(),
            torch.from_numpy(sc.net_K(c, t, pad)).float().cuda())


def unproject(depth, K):
    """depth [H,W] -> camera-frame points [H,W,3]; pixel convention of the DGGT utility (integer pixel coordinates)."""
    H, Wd = depth.shape
    v, u = torch.meshgrid(torch.arange(H, device='cuda'), torch.arange(Wd, device='cuda'), indexing='ij')
    return torch.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)


def mats_to_quat(R):
    """batched rotation matrices [M,3,3] -> (w,x,y,z), Shepperd's method (largest of the four branches)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    t = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    a, b, c = R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]
    d, e, f = R[:, 0, 1] + R[:, 1, 0], R[:, 0, 2] + R[:, 2, 0], R[:, 1, 2] + R[:, 2, 1]
    cand = torch.stack([torch.stack([t[:, 0], a, b, c], 1), torch.stack([a, t[:, 1], d, e], 1),
                        torch.stack([b, d, t[:, 2], f], 1), torch.stack([c, e, f, t[:, 3]], 1)], 1)
    k = t.argmax(1)
    return F.normalize(cand[torch.arange(len(R), device=R.device), k], dim=1)


def quat_to_mats(q):
    w, x, y, z = F.normalize(q, dim=1).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def real_geometry(P, sc, scales, origin, shape='affine'):
    """point_map [1,N,H,W,3] (metres, real frame) and gs_map with transformed Gaussians. scales: [N] m/unit.
    Centres: X' = s unproject(D, K_real) = A (s=scale) X_cam with A = s K_real^-1 K_pred (same pixel, same z).
    shape 'affine' : covariance transformed by the same map, cov' = (R_real A R_wc) cov (...)^T, re-diagonalised.
          'iso'    : rotation by R_real R_pred^T, scales x s x sqrt(fx_p fy_p / (fx_r fy_r)).
          'none'   : rotation by R_real R_pred^T, scales x s."""
    pm, gs = [], P['gs_map'][0].clone()
    for i, (t, c) in enumerate(P['views']):
        w2c, K = real_cam(sc, t, c, origin, P['pads'][i])
        c2w = torch.linalg.inv(w2c.double()).float()
        X = unproject(P['depth'][i] * scales[i], K)
        pm.append(X @ c2w[:3, :3].T + c2w[:3, 3])
        R_wc = P['w2c'][i, :3, :3].double()
        if shape == 'affine':
            A = float(scales[i]) * torch.linalg.inv(K.double()) @ P['K'][i].double()
            J = (c2w[:3, :3].double() @ A @ R_wc).float()
            g = gs[i].reshape(-1, gs.shape[-1])
            q, sg = g[:, 7:11], g[:, 4:7]
            new_q, new_s = [], []
            for a in range(0, len(g), 100000):
                M_ = J @ quat_to_mats(q[a:a + 100000]) * sg[a:a + 100000][:, None, :]
                val, vec = torch.linalg.eigh(M_ @ M_.transpose(1, 2))
                vec = vec * torch.linalg.det(vec).sign()[:, None, None]
                new_q.append(mats_to_quat(vec)); new_s.append(val.clamp(min=0).sqrt())
            g[:, 7:11] = torch.cat(new_q); g[:, 4:7] = torch.cat(new_s)
        else:
            R = c2w[:3, :3].double() @ R_wc
            gs[i, ..., 7:11] = quat_mul(mat_to_quat(R), gs[i, ..., 7:11])
            f = float((P['K'][i, 0, 0] * P['K'][i, 1, 1] / (K[0, 0] * K[1, 1])) ** 0.5) if shape == 'iso' else 1.0
            gs[i, ..., 4:7] *= float(scales[i]) * f
    return torch.stack(pm)[None], gs[None]


def real_sky_cam(P, sc, t, c, s, pad=(0, 0)):
    """real camera (t,c) in the sky frame: relative to input view 0, translation in predicted units (metres / s)."""
    t0, c0 = P['views'][0]
    rel = np.linalg.inv(sc.c2w[t0, c0]) @ sc.c2w[t, c]
    rel[:3, 3] /= s
    return (torch.from_numpy(np.linalg.inv(rel)).float().cuda(), torch.from_numpy(sc.net_K(c, t, pad)).float().cuda())


def real_sky(model, P, sc, s):
    """released SkyGaussian whose colours are sampled from the input images with the REAL cameras."""
    cams = [real_sky_cam(P, sc, t, c, s, P['pads'][i]) for i, (t, c) in enumerate(P['views'])]
    return Sky(model, P['images'], torch.stack([a for a, _ in cams]), torch.stack([b for _, b in cams]))


def seg_of(P, sc, i):
    """cityscapes classes of input view i on the (possibly padded) network grid; padding = sky."""
    t, c = P['views'][i]
    s = sc.seg(t, c)
    out = torch.full(P['depth'].shape[1:], SKY_CLASS, dtype=s.dtype)
    top = P['pads'][i][0]
    out[top:top + s.shape[0]] = s
    return out.cuda()


def static_pixels(P, sc):
    """[N,H,W]: DGGT non-sky and not a SegFormer movable class."""
    seg = torch.stack([seg_of(P, sc, i) for i in range(len(P['views']))])
    return P['bg'][0] & ~torch.isin(seg, torch.tensor(MOVABLE + [SKY_CLASS], device='cuda', dtype=seg.dtype))


class Metrics:
    def __init__(self):
        self.lp = lpips.LPIPS(net='alex').cuda()
        self.lp_map = lpips.LPIPS(net='alex', spatial=True).cuda()

    def grad_err(self, a, b):
        """mean |Sobel(grey a) - Sobel(grey b)| (x and y)."""
        k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=a.device) / 8
        k = torch.stack([k, k.T])[:, None]
        g = lambda x: F.conv2d(x.mean(0)[None, None], k)
        return float((g(a) - g(b)).abs().mean())

    @torch.no_grad()
    def full(self, img, gt):
        img = img.clamp(0, 1)
        p, s, l = compute_metrics(img[None], gt[None], self.lp)
        return dict(psnr=float(p), ssim=float(s), lpips=float(l), grad=self.grad_err(img, gt))

    @torch.no_grad()
    def masked(self, img, gt, masks, alpha, min_px=200):
        """per named region: PSNR / SSIM / LPIPS averaged over the region's pixels (maps computed on the full images),
        coverage = share of region pixels with alpha >= 0.5. Regions below min_px pixels are omitted."""
        img = img.clamp(0, 1)
        se = ((img - gt) ** 2).mean(0)
        lm = self.lp_map(img[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
        ssim = torch.from_numpy(structural_similarity(img.permute(1, 2, 0).cpu().numpy(), gt.permute(1, 2, 0).cpu().numpy(),
                                                      channel_axis=2, data_range=1.0, full=True)[1].mean(-1)).cuda()
        out = {}
        for n, m in masks.items():
            k = int(m.sum())
            if k < min_px:
                continue
            out[n] = dict(px=k, psnr=float(-10 * torch.log10(se[m].mean() + 1e-12)), ssim=float(ssim[m].mean()),
                          lpips=float(lm[m].mean()), coverage=float((alpha[m] >= 0.5).float().mean()))
        return out
