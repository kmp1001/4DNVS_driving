"""Stage 9 shared definitions: frozen representation, scene / object coordinates, point ownership, G0 encoding of an
arbitrary point set, visibility tests against observed depth.

Representation (fixed, not trained here):
  static  stride-4 pixels, stage-6 scene frame, frozen G0 encoder (stage-7 R3), PCA-16 (stage 8), original G0 decoder
  vehicle stride-1 pixels, object frame (box frame, metric, x = length axis, z up), vehicle Object Encoder + Object
          Decoder (objenc/results/frozen/model.pt, representation tag OBJ_TAG), same PCA-16
Caches are versioned: static evidence (cache/evidence), static teacher (cache/teacher_v2, distance-aware conflicts),
vehicle evidence / teacher under *_obj_<OBJ_TAG> (never mixed with codes of another vehicle representation).
  voxel 0.25 m: index v = floor(p / 0.25), centre (v + 0.5) 0.25, anchor offset = mean point - centre
Pixel convention everywhere: a depth pixel (u, v) is the ray through integer pixel coordinates (as DGGT / model.build),
so a 3D point is looked up at round(projection)."""
import sys
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path[:0] = [f'{B_}/stage8/scripts', f'{B_}/stage6/scripts']
from codec import *                                    # SceneAE / model.build, Scene6, load_g0, knn, render, Metrics, ...
from s3t2_dyn import vehicle_mask                      # projected box (nearer wins) AND SegFormer car/truck/bus/train
from nus_boxes import box_at, quat_R
sys.path.append(f'{B_}/objenc/scripts')
from objenc import ObjectModel, load_object_model, view_pack
from common import supervision_masks                 # reliable foreground / background of a vehicle in a view (objdec)
from types import SimpleNamespace

S9 = f'{B_}/stage9'
CACHE = f'{S9}/cache'
ROOT = '/scratch1/jlin1219/dggt_s6_cache_s1'           # stage-6 training cache (train + val chunks only)
PCA_PATH = f'{B_}/stage8/results/a/pca.pt'
OBJ_TAG = 'oe1'                                        # vehicle representation of the caches and decoders
OBJ_WEIGHTS = f'{B_}/objenc/results/frozen/model.pt'   # accepted and frozen Object Encoder + Decoder
RT = '/fs/nexus-scratch/jlin1219/dggt_s9_runtime'      # targets / multi-view depth copied from the stage-6 cache
VETO = 1.25                                            # an observation may veto a point seen at d_src only within 1.25 d_src
K_PCA = 16
VOX = 0.25
EPS_ROOT = 0.5                                         # box margin of vehicle point ownership (as the object decoder)
OBJ_MARGIN = 0.5                                       # object grid margin around the reference box
SEG_SKY, SEG_GROUND, SEG_PERSON, SEG_MOVABLE_VEH = 10, [0, 1, 9], [11, 12], [13, 14, 15, 16, 17, 18]
VEH_CLASSES = ['vehicle.car', 'vehicle.truck', 'vehicle.bus.bendy', 'vehicle.bus.rigid', 'vehicle.trailer',
               'vehicle.construction', 'vehicle.emergency.ambulance', 'vehicle.emergency.police']
SPLITS = json.load(open(f'{B_}/stage6/data/splits_v2.json'))
SPLIT_OF = {x['scene'].replace('scene-', 'nus_'): s for s, v in SPLITS.items() for x in v}
LOCATION = {x['scene'].replace('scene-', 'nus_'): x['location'] for v in SPLITS.values() for x in v}


def scene_names(split):
    assert split in ('train', 'val'), 'the test split stays isolated'
    return sorted(s for s, v in SPLIT_OF.items() if v == split)


def tau(d):
    """depth margin of every visibility test (initial setting of the specification, not searched)."""
    return torch.clamp(0.05 * d, min=0.25)


def pca16():
    p = torch.load(PCA_PATH)
    return p['mu'].float().cuda(), p['V'][:, :K_PCA].float().cuda()


PREFETCHED = {}                                        # path -> Future of torch.load, filled by prefetch() (cache builds)


def read_cache(path):
    return PREFETCHED[path].result() if path in PREFETCHED else torch.load(path)


def load_chunk(scene, k, groups):
    """{group: cached dict} + dino [8, 6, 777, 1024] of a chunk."""
    d = f'{ROOT}/{scene}/c{k}'
    out = {g: read_cache(f'{d}/{g}.pt') for g in groups}
    out['dino'] = read_cache(f'{d}/dino.pt')
    return out


def prefetch(sc, groups, pool):
    """pure reading in threads, no change of any result: the scene's chunk files and the segmentation maps of all
    keyframe cameras (sc.seg then serves them from memory)."""
    PREFETCHED.clear()
    for k in sorted(sc.chunks):
        for g in groups + ['dino']:
            path = f'{ROOT}/{sc.name}/c{k}/{g}.pt'
            PREFETCHED[path] = pool.submit(torch.load, path)
    read = type(sc).seg.__get__(sc)
    segs = {(t, c): pool.submit(read, t, c) for k in sc.chunks for t in sc.chunks[k] for c in range(6)}
    sc.seg = lambda t, c: segs[(t, c)].result() if (t, c) in segs else read(t, c)


def metric_depth(G, j):
    return G['depth'][j].cuda() * G['view_scale'][j].item()


# ------------------------------------------------------------------------------------------------- poses and boxes
BOXES = {}                                             # memo of box_scene


def box_scene(sc, i, t, c):
    """(R, centre) of vehicle i in the scene frame at the exposure time of image (t, c); None outside its track."""
    key = (sc.name, i, t, c)
    if key not in BOXES:
        BOXES[key] = _box_scene(sc, i, t, c)
    return BOXES[key]


def _box_scene(sc, i, t, c):
    b = box_at(sc.meta['boxes'], i, sc.time(t, c))
    if b is None:
        return None
    w = torch.from_numpy(sc.w2s).cuda()
    R = w[:3, :3] @ torch.from_numpy(quat_R(b['quat'])).cuda()
    centre = w[:3, :3] @ torch.tensor(b['center'], dtype=torch.float64, device='cuda') + w[:3, 3]
    return R.float(), centre.float()


def vehicle_sizes(sc):
    """fixed reference box (length, width, height) of every vehicle instance: median over its annotations."""
    out = {}
    for kf in sc.meta['boxes']:
        for b in kf['boxes']:
            if sc.meta['instances'][b['inst']]['vehicle']:
                w, l, h = b['size']
                out.setdefault(b['inst'], []).append((l, w, h))
    return {i: np.median(np.array(v), axis=0) for i, v in out.items()}


def object_grid(size):
    """object voxel grid covering the reference box + OBJ_MARGIN, padded to even size (patch 2):
    -> (lowest voxel index [3], shape [3])."""
    half = torch.tensor(size, dtype=torch.float64) / 2 + OBJ_MARGIN
    lo = torch.floor(-half / VOX).long()
    n = torch.ceil(half / VOX).long() - lo
    return lo, n + n % 2


# ------------------------------------------------------------------------------------------------- ownership
def unproject_pixels(vv, uu, z, w2c, K):
    c2w = torch.linalg.inv(w2c.double()).float()
    Xc = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1)
    return Xc @ c2w[:3, :3].T + c2w[:3, 3]


def ownership(sc, t, c, depth, w2c, K, sizes):
    """Splits the pixels of one view (full resolution) into
      owned[i]  vehicle i: instance mask (projected box AND vehicle class) AND 3D point inside its box + 0.5 m
      static    candidate static pixels: not owned, not a person / rider, not ambiguous
    ambiguous (used by neither): a point inside some vehicle box + 0.5 m that is not ground (road / sidewalk / terrain),
    or a vehicle / two-wheeler class pixel that no tracked box claims."""
    seg = sc.seg(t, c).cuda()
    vm = vehicle_mask(sc, t, c)
    vv, uu = torch.meshgrid(torch.arange(H_, device='cuda'), torch.arange(W_, device='cuda'), indexing='ij')
    X = unproject_pixels(vv.flatten(), uu.flatten(), depth.flatten(), w2c, K)
    in_any = torch.zeros(H_ * W_, dtype=torch.bool, device='cuda')
    owned = {}
    for i, m in vm.items():
        box = box_scene(sc, i, t, c)
        if box is None:
            continue
        R, centre = box
        half = torch.tensor(sizes[i], dtype=torch.float32, device='cuda') / 2 + EPS_ROOT
        inside = (((X - centre) @ R).abs() <= half).all(1)
        in_any |= inside
        o = m & inside.reshape(H_, W_)
        if o.any():
            owned[i] = o
    anyo = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    for o in owned.values():
        anyo |= o
    isin = lambda v: torch.isin(seg, torch.tensor(v, device='cuda', dtype=seg.dtype))
    ambiguous = ~anyo & ((in_any.reshape(H_, W_) & ~isin(SEG_GROUND)) | isin(SEG_MOVABLE_VEH))
    static = ~anyo & ~ambiguous & ~isin(SEG_PERSON) & (seg != SEG_SKY)
    return dict(owned=owned, static=static, ambiguous=ambiguous, sky=seg == SEG_SKY)


# ------------------------------------------------------------------------------------------------- frozen G0 on points
@torch.no_grad()
def encode_points(g0, parts, tile=20.0, halo=2.25, full_limit=150000):
    """the frozen G0 encoder (stage-8 model.SceneAE.encode, G0 branch) on an arbitrary set of points.
    parts: one entry per source image: X [P,3] in the voxelisation frame, dir [P,3] in that frame, z [P] observed camera
    depth, vv, uu pixels, dino [777,1024], attn [777,2048], plus any per-point tensors to be averaged per token in 'avg'.
    Per-image point embeddings -> 0.25 m voxel mean -> two local attention layers (16 nearest tokens within 1 m). Large
    sets run the attention in xy tiles with a 2.25 m halo (>= two hops of the 1 m radius), so the tile cores equal the
    full computation (checks.py tiles). -> z [M,128], anchor [M,3], idx [M,3], count [M], avg {name: [M, ...]}."""
    f = g0.fine
    X = torch.cat([p['X'] for p in parts])
    idx, vid = torch.unique(torch.floor(X / VOX).long(), dim=0, return_inverse=True)
    n = len(idx)
    cnt = torch.bincount(vid, minlength=n).float()
    anchor = torch.zeros(n, 3, device='cuda').index_add_(0, vid, X) / cnt[:, None]
    x = torch.zeros(n, 128, device='cuda')
    a = 0
    for p in parts:
        m = len(p['X'])
        v = vid[a:a + m]
        vv, uu = p['vv'], p['uu']
        geo = torch.cat([(p['X'] - anchor[v]) / VOXEL, p['dir'], p['z'].clamp(min=1e-3).log()[:, None]], 1)
        sub = dict(off=torch.stack([(uu % 14 + 0.5) / 14, (vv % 14 + 0.5) / 14], 1), dino=p['dino'].cuda().float(), pid=(vv // 14) * GW + uu // 14)
        grid = torch.stack([(uu + 0.5) / W_ * 2 - 1, (vv + 0.5) / H_ * 2 - 1], 1).float()
        maps = p['attn'].cuda().float().T.reshape(2048, GH, GW)
        s = F.grid_sample(maps[None], grid[None, None], mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T
        att = f.att(torch.cat([F.layer_norm(s[:, :1024], (1024,)), F.layer_norm(s[:, 1024:], (1024,))], 1))
        x.index_add_(0, v, f.fuse(f.appearance(sub) + f.geo(geo) + att))
        a += m
    x /= cnt[:, None]
    out = local_attention(f, x, anchor, tile, halo, full_limit)
    avg = {}
    for name in parts[0].get('avg', {}):
        val = torch.cat([p['avg'][name] for p in parts]).float()
        s = torch.zeros((n,) + val.shape[1:], device='cuda').index_add_(0, vid, val)
        avg[name] = s / cnt.view((n,) + (1,) * (val.dim() - 1))
    return dict(z=out, anchor=anchor, idx=idx, count=cnt, avg=avg)


def attention_layers(f, x, anchor):
    dist, nb = knn(anchor, anchor, K_NB, chunk=1000)
    valid = dist <= RADIUS
    rel = (anchor[nb] - anchor[:, None]) / RADIUS
    rel = torch.cat([rel, (dist / RADIUS)[..., None]], -1) * valid[..., None]
    for layer in f.attn:
        x = layer(x, nb, valid, rel)
    return x


def local_attention(f, x, anchor, tile, halo, full_limit):
    if len(x) < K_NB:                          # fewer tokens than neighbours: pad with far-away zero tokens (masked)
        pad = K_NB - len(x)
        far = anchor.new_full((pad, 3), 1e4) + 10 * torch.arange(pad, device='cuda')[:, None]
        return attention_layers(f, torch.cat([x, x.new_zeros(pad, x.shape[1])]), torch.cat([anchor, far]))[:len(x)]
    if len(x) <= full_limit:
        return attention_layers(f, x, anchor)
    out = torch.empty_like(x)
    cell = torch.floor(anchor[:, :2] / tile).long()
    for c in torch.unique(cell, dim=0):
        core = (cell == c).all(1)
        lo, hi = c.float() * tile - halo, (c.float() + 1) * tile + halo
        sel = torch.nonzero((anchor[:, :2] >= lo).all(1) & (anchor[:, :2] < hi).all(1))[:, 0]
        y = local_attention(f, x[sel], anchor[sel], tile, halo, len(sel))
        out[sel[core[sel]]] = y[core[sel]]
    return out


@torch.no_grad()
def encode_object(model, parts):
    """vehicle tokens of the frozen Object Encoder; parts as encode_points (X in the object frame). Same voxelisation,
    point inputs and frozen local attention as in its training (objenc.ObjectModel)."""
    views = [view_pack(dict(local=p['X'], dir=p['dir'], z=p['z'], vv=p['vv'], uu=p['uu']), p['attn'], p['dino']) for p in parts]
    X = torch.cat([p['X'] for p in parts])
    idx, vid = torch.unique(torch.floor(X / VOX).long(), dim=0, return_inverse=True)
    n = len(idx)
    cnt = torch.bincount(vid, minlength=n).float()
    anchor = torch.zeros(n, 3, device='cuda').index_add_(0, vid, X) / cnt[:, None]
    h, a = [], 0
    for v in views:
        m = len(v['z'])
        h.append(model.points(v, vid[a:a + m], anchor))
        a += m
    x = torch.zeros(n, 128, device='cuda').index_add_(0, vid, torch.cat(h)) / cnt[:, None]
    z = local_attention(SimpleNamespace(attn=model.attn), x, anchor, 20.0, 2.25, 150000)
    avg = {}
    for name in parts[0].get('avg', {}):
        val = torch.cat([p['avg'][name] for p in parts]).float()
        s = torch.zeros((n,) + val.shape[1:], device='cuda').index_add_(0, vid, val)
        avg[name] = s / cnt.view((n,) + (1,) * (val.dim() - 1))
    return dict(z=z, anchor=anchor, idx=idx, count=cnt, avg=avg)


def codes(z, anchor, idx, mu, V):
    """latent -> (PCA-16 code, anchor offset from the voxel centre)."""
    return (z - mu) @ V, anchor - (idx.float() + 0.5) * VOX


# ------------------------------------------------------------------------------------------------- observed depth
def project(X, w2c, K):
    """-> (camera depth, u, v, inside) with u, v the nearest depth pixel."""
    q = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = q[:, 2]
    u = (q[:, 0] / z.clamp(min=1e-3) * K[0, 0] + K[0, 2]).round().long()
    v = (q[:, 1] / z.clamp(min=1e-3) * K[1, 1] + K[1, 2]).round().long()
    inside = (z > 0.5) & (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
    return z, u.clamp(0, W_ - 1), v.clamp(0, H_ - 1), inside


VIEW_BATCH, VIEW_POINTS = 16, 8_000_000


def visibility_votes(X, views, half=0.0, veto_max=None):
    """X [N,3]; views: list of (w2c, K, depth [H,W], valid [H,W]) in the frame of X.
    per point: surface = views whose observed depth agrees (|z - D| <= tau), front = views that see THROUGH the point
    (z < D - tau - half: it lies in observed free space). Points behind a surface or outside are neither.
    veto_max [N]: a view counts as 'front' only if it sees the point at a camera depth <= veto_max (distance-aware veto)."""
    surface = torch.zeros(len(X), dtype=torch.int16, device='cuda')
    front = torch.zeros_like(surface)
    batch = max(1, min(VIEW_BATCH, VIEW_POINTS // max(len(X), 1)))       # views projected per GPU operation
    for a in range(0, len(views), batch):
        w2c, K, D, valid = (torch.stack(x) for x in zip(*views[a:a + batch]))
        q = X @ w2c[:, :3, :3].transpose(1, 2) + w2c[:, None, :3, 3]       # [B,N,3], as project()
        z = q[..., 2]
        u = (q[..., 0] / z.clamp(min=1e-3) * K[:, None, 0, 0] + K[:, None, 0, 2]).round().long()
        v = (q[..., 1] / z.clamp(min=1e-3) * K[:, None, 1, 1] + K[:, None, 1, 2]).round().long()
        inside = (z > 0.5) & (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
        pix = v.clamp(0, H_ - 1) * W_ + u.clamp(0, W_ - 1)
        d = D.flatten(1).gather(1, pix)
        ok = inside & valid.flatten(1).gather(1, pix)
        margin = tau(d)
        surface += (ok & ((z - d).abs() <= margin)).sum(0, dtype=torch.int16)
        through = ok & (z < d - margin - half)
        front += (through if veto_max is None else through & (z <= veto_max)).sum(0, dtype=torch.int16)
    return surface, front
