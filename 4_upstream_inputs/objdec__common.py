"""Object-decoder stage: shared definitions (imported by prep / train / eval).
Fixed representation (user, 2026-11-28): vehicles stride 1 (every owned pixel), object-local metric frame, 0.25 m voxels,
frozen G0 (stage-7 R3) encoder, frozen PCA-16 (stage 8); only a copy of the G0 Gaussian head is trained.
Timestamps: ownership and rendering use the box interpolated at the camera exposure time."""
import sys
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path[:0] = [f'{B_}/dynamic_check/scripts', f'{B_}/stage8/scripts', f'{B_}/stage6/scripts']
from dyn_check import *                       # ROOT, MARGIN, MIN_PTS, MIN_PX, ann_ok, inside_box, g0_input, place, R_t, ...
from s3_nus import box_polygon
import cv2

OD = f'{B_}/objdec'
CACHE = f'{OD}/cache'
PCA = f'{B_}/stage8/results/a/pca.pt'
BG_SEG = [0, 1, 9, 10]                        # cityscapes road, sidewalk, terrain, sky: cannot hide a vehicle above ground
RING = 32                                     # px: background supervision only this close to the projected box
HISTORY = 2                                   # cross-chunk input: up to this many earlier chunks


def dilate(m, r):
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def supervision_masks(sc, i, t, c, vm):
    """reliable foreground / background of vehicle i in view (t, c); everything else is ignored.
    fg: visible vehicle pixels (instance AND vehicle class) eroded by 1 px.
    bg: within RING px of the projected box and either outside the box silhouette (dilated 3 px) or a BG_SEG pixel; never
        within 2 px of the visible vehicle. Other pixels inside the box (possible occluders) are ignored."""
    box = box_at(sc.meta['boxes'], i, sc.time(t, c))
    p = box_polygon(sc, box, t, c)
    hull = np.zeros((H_, W_), np.uint8)
    cv2.fillConvexPoly(hull, p[0], 1)
    hull = torch.from_numpy(hull).bool().cuda()
    seg = sc.seg(t, c).cuda()
    fg = ~dilate(~vm, 1)
    bg = dilate(hull, RING) & (~dilate(hull, 3) | torch.isin(seg, torch.tensor(BG_SEG, device='cuda', dtype=seg.dtype))) & ~dilate(vm, 2)
    return fg, bg


def entries_of(sc, i, k, mode, cache, masks):
    """round-1 source views (>= 20 owned STRIDE-4 points) with EVERY owned pixel (stride 1), in the object frame.
    masks(t, c) -> {instance: vehicle mask}."""
    v4, u4 = torch.meshgrid(torch.arange(STRIDE // 2, H_, STRIDE, device='cuda'), torch.arange(STRIDE // 2, W_, STRIDE, device='cuda'), indexing='ij')
    out = []
    for g in GROUPS[mode]:
        G = cache[g]
        for j, (t, c) in enumerate(G['views']):
            m = masks(t, c).get(i)
            box = box_at(sc.meta['boxes'], i, sc.time(t, c))
            if m is None or box is None or not m.any():
                continue
            R, co = R_t(box, sc.origin)
            w2c, K = real_cam(sc, t, c, sc.origin)
            c2w = torch.linalg.inv(w2c.double()).float()
            vv, uu = m.nonzero(as_tuple=True)
            z = (G['depth'][j].cuda() * G['view_scale'][j].item())[vv, uu]
            X = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]
            local = (X - co) @ R
            keep = inside_box(local, box)
            if int((keep & (vv % STRIDE == STRIDE // 2) & (uu % STRIDE == STRIDE // 2)).sum()) < MIN_PTS:
                continue
            out.append(dict(t=t, c=c, local=local[keep], z=z[keep], vv=vv[keep], uu=uu[keep], dir=F.normalize(X[keep] - c2w[:3, 3], dim=1) @ R,
                            dino=cache['dino'][sc.chunks[k].index(t), c], attn=G['attn'][j],
                            distance=float((co - c2w[:3, 3]).norm())))
    return out


def vehicle_gaussians(decoder, z, anchor):
    """the G0 Gaussian head (or its trained copy) on reconstructed latents -> object-frame Gaussians."""
    return gaussian_params(decoder(z).reshape(len(z), N_GS, 14), anchor)
