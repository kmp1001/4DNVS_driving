"""LiDAR ray evidence for the support labels (Surface Support Completion, user 2026-11-29). Labels only - never a model
input. Every LIDAR_TOP sweep of a scene (all chunks, as the teacher): a ray from the sensor to each return. Per voxel
hit = returns ending in it, pas = rays crossing it more than RAY_MARGIN before their return.
  empty   (reliable free) no static return within EMPTY_RADIUS voxels (Chebyshev) and crossed by >= EMPTY_PASSES rays
          (the rule measured in results/geo_checks/ray_tolerance.json, key r2_K3; no further search)
  static  returns inside a vehicle / pedestrian box (+0.2 m) at the sweep time are no static surface (their ray still
          marks free space in front)
  vehicle rays moved into the object frame with the box pose at the sweep time; surface = returns inside the box +0.1 m
          and higher than 0.2 m above its bottom (ground excluded)
  python geo.py <scenes ...> [--shard i n]  -> cache/lidar_empty/<scene>.pt {lo, shape (label_volume),
  bits (packed), objects {instance: bool grid}}  (needs cache/lidar_rays from geo_sweeps.py)"""
import argparse, os, time
from dataset import *

RAY_STEP, RAY_MARGIN = 0.1, 0.25                      # m; sample spacing along a ray, free space ends this far before the return
EMPTY_RADIUS, EMPTY_PASSES = 2, 3
RAY_DIR, EMPTY_DIR = f'{CACHE}/lidar_rays', f'{CACHE}/lidar_empty'


def load_rays(sc):
    """-> list per sweep of (time, origin [3], points [N,3]) on the GPU, scene frame."""
    z = np.load(f'{RAY_DIR}/{sc.name}.npz')
    wd = torch.from_numpy(sc.w2s).cuda()
    shift = torch.from_numpy(sc.origin).double().cuda()
    to_scene = lambda x: ((x.double() + shift) @ wd[:3, :3].T + wd[:3, 3]).float()
    sweep = torch.from_numpy(z['sweep']).long().cuda()
    origin = to_scene(torch.from_numpy(z['origin']).cuda())
    xyz = to_scene(torch.from_numpy(z['xyz']).cuda())
    counts = torch.bincount(sweep, minlength=len(origin)).tolist()
    return [(float(t), o, p) for t, o, p in zip(z['time'], origin, xyz.split(counts))]


def sweep_boxes(sc, time):
    """boxes of vehicles and pedestrians at a time, scene frame: {instance: (R, centre, half [l,w,h]/2)}."""
    w = torch.from_numpy(sc.w2s).cuda()
    out = {}
    for i, meta in sc.meta['instances'].items():
        if not (meta['vehicle'] or meta['category'].startswith('human')):
            continue
        b = box_at(sc.meta['boxes'], i, time)
        if b is None:
            continue
        R = (w[:3, :3] @ torch.from_numpy(quat_R(b['quat'])).cuda()).float()
        c = (w[:3, :3] @ torch.tensor(b['center'], dtype=torch.float64, device='cuda') + w[:3, 3]).float()
        wdt, lng, hgt = b['size']
        out[i] = (R, c, torch.tensor([lng, wdt, hgt], device='cuda').float() / 2)
    return out


def cast(o, p, surface, lo, shape, hit, pas):
    """add the rays o [N,3] -> p [N,3] (grid frame, metres) to the per-voxel counts hit / pas [prod(shape)] (float).
    surface [N]: the return counts as a hit of this grid."""
    a = lo.cuda().float() * VOX
    b = a + shape.cuda().float() * VOX
    d = p - o
    length = d.norm(dim=1)
    d = d / length[:, None].clamp(min=1e-6)
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (a - o) * inv, (b - o) * inv
    near = torch.minimum(t1, t2).amax(1).clamp(min=0)
    far = torch.minimum(torch.maximum(t1, t2).amin(1), length - RAY_MARGIN)
    sel = far > near
    if sel.any():
        o_, d_, near, far = o[sel], d[sel], near[sel], far[sel]
        n = int(((far - near).max() / RAY_STEP).ceil())
        t = near[:, None] + (torch.arange(n, device='cuda') + 0.5) * RAY_STEP
        v = torch.floor((o_[:, None] + t[..., None] * d_[:, None]) / VOX).long() - lo.cuda()
        ok = (t < far[:, None]) & ((v >= 0) & (v < shape.cuda())).all(-1)
        key = (v[..., 0] * shape[1] + v[..., 1]) * shape[2] + v[..., 2]
        key = torch.where(ok, key, -1)
        first = torch.ones_like(ok)
        first[:, 1:] = key[:, 1:] != key[:, :-1]                 # a ray counts once per voxel
        k = key[ok & first]
        pas.index_add_(0, k, torch.ones(len(k), device='cuda'))
    q = p[surface]
    v = torch.floor(q / VOX).long()
    v = v[in_grid(v, lo, shape)]
    j = flat_key(v, lo, shape)
    hit.index_add_(0, j, torch.ones(len(j), device='cuda'))


def static_rays(rays, boxes, lo, shape, chunk=20000):
    N = int(shape.prod())
    hit, pas = torch.zeros(N, device='cuda'), torch.zeros(N, device='cuda')
    for (_, o, p), b in zip(rays, boxes):
        surface = torch.ones(len(p), dtype=torch.bool, device='cuda')
        for R, c, half in b.values():
            surface &= ~((((p - c) @ R).abs() <= half + 0.2).all(1))
        for a in range(0, len(p), chunk):
            cast(o.expand(len(p[a:a + chunk]), 3), p[a:a + chunk], surface[a:a + chunk], lo, shape, hit, pas)
    return hit, pas


def object_rays(rays, boxes, grids):
    """grids: {instance: (lo, shape)} -> {instance: (hit, pas)}."""
    out = {i: (torch.zeros(int(s.prod()), device='cuda'), torch.zeros(int(s.prod()), device='cuda')) for i, (_, s) in grids.items()}
    for (_, o, p), b in zip(rays, boxes):
        for i, (lo, shape) in grids.items():
            if i not in b:
                continue
            R, c, half = b[i]
            q, oo = (p - c) @ R, (o - c) @ R
            reach = float((shape.float() * VOX).norm())
            d = F.normalize(q - oo, dim=1)                     # only rays passing within the grid's radius of the box centre
            s = ((-oo) * d).sum(1).clamp(min=0)
            near = (oo + s[:, None] * d).norm(dim=1) <= reach
            if not near.any():
                continue
            q = q[near]
            surface = (q.abs() <= half + 0.1).all(1) & (q[:, 2] > -half[2] + 0.2)
            cast(oo.expand(len(q), 3), q, surface, lo, shape, *out[i])
    return out


def empty_volume(hit, pas, shape):
    """-> bool [shape] (see the module docstring), from the counts of a grid."""
    n = shape.tolist()
    near = F.max_pool3d((hit.reshape(n) > 0).float()[None, None], 2 * EMPTY_RADIUS + 1, 1, EMPTY_RADIUS)[0, 0] > 0
    return ~near & (pas.reshape(n) >= EMPTY_PASSES)


def label_volume(sc):
    """static voxel box that every training / evaluation domain can reach: x, y around the evidence tokens and the ego
    path + half a domain + 8 m; z over the domain z ranges of the chunks (dataset.domain_origin)."""
    bank = torch.load(f'{CACHE}/evidence/{sc.name}.pt')
    path = np.stack([(sc.w2s @ sc.c2w[t, 0])[:2, 3] for k in sc.chunks for t in sc.chunks[k]])
    xy = torch.cat([bank['static']['idx'][:, :2].long(), torch.from_numpy(np.floor(path / VOX)).long()])
    margin = int((DOMAIN[0] * VOX / 2 + 8) / VOX)
    heights = [float(np.mean([(sc.w2s @ sc.c2w[t, 0])[2, 3] for t in sc.chunks[k]])) for k in sc.chunks]
    z = [int(np.floor((h - CAM_HEIGHT - 0.5) / VOX)) for h in heights]
    lo = torch.tensor([*(xy.min(0).values - margin).tolist(), min(z)])
    hi = torch.tensor([*(xy.max(0).values + margin + 1).tolist(), max(z) + DOMAIN[2]])
    return lo, hi - lo


@torch.no_grad()
def build_empty(scene):
    sc = Scene6(scene)
    rays = load_rays(sc)
    boxes = [sweep_boxes(sc, r[0]) for r in rays]
    lo, shape = label_volume(sc)
    r = EMPTY_RADIUS
    hit, pas = static_rays(rays, boxes, lo - r, shape + 2 * r)             # returns up to r voxels outside count as near
    empty = empty_volume(hit, pas, shape + 2 * r)[r:-r, r:-r, r:-r]
    grids = {i: object_grid(size) for i, size in vehicle_sizes(sc).items()}
    big = {i: (g_lo - r, g_shape + 2 * r) for i, (g_lo, g_shape) in grids.items()}
    counts = object_rays(rays, boxes, big)
    objects = {i: empty_volume(*counts[i], big[i][1])[r:-r, r:-r, r:-r].cpu() for i in grids}
    return dict(lo=lo, shape=shape, bits=torch.from_numpy(np.packbits(empty.reshape(-1).cpu().numpy())), objects=objects,
                share=float(empty.float().mean()), voxels=int(shape.prod()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    A = ap.parse_intermixed_args()
    scenes = A.scenes or scene_names('train') + scene_names('val')
    assert all(SPLIT_OF[s] in ('train', 'val') for s in scenes)
    os.makedirs(EMPTY_DIR, exist_ok=True)
    for scene in scenes[A.shard[0]::A.shard[1]]:
        t0 = time.time()
        out = build_empty(scene)
        torch.save(out, f'{EMPTY_DIR}/{scene}.pt.tmp')
        os.replace(f'{EMPTY_DIR}/{scene}.pt.tmp', f'{EMPTY_DIR}/{scene}.pt')
        print(scene, 'static volume', out['shape'].tolist(), 'empty share %.3f' % out['share'], 'objects', len(out['objects']), '%.0fs' % (time.time() - t0), flush=True)
