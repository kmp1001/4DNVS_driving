"""Full nuScenes scenes: loader, chunks (8 keyframes at 2 Hz; a remainder >= 4 keyframes is its own chunk), cached
head outputs per chunk, per-chunk metric scales, projected box masks."""
import json, os
import cv2
from s3_common import *
from nus_boxes import quat_R, box_at, inside, corners

CHUNK = 8
VEH_SEG = [13, 14, 15, 16]                                   # cityscapes car, truck, bus, train


class NusFull(Scene):
    def __init__(self, name):
        self.name, self.dir = name, f'{W}/data/prepared_s3/{name}'
        self.meta = json.load(open(f'{self.dir}/meta.json'))
        c = np.load(f'{self.dir}/calib.npz')
        self.K, self.c2w, self.size = c['K'], c['c2w'], c['size']
        self.origin = np.array(self.meta['origin'])
        n = self.meta['n_keyframes']
        self.chunks = [list(range(a, min(a + CHUNK, n))) for a in range(0, n, CHUNK) if min(a + CHUNK, n) - a >= 4]

    def time(self, t, c):
        return self.meta['times'][f'{t}_{c}']


@torch.no_grad()
def cached_chunk(model, sc, ckpt, k):
    """head outputs of chunk k (front camera keyframes encoded together), computed once and cached to disk."""
    path = f'{S3}/cache/chunks/{ckpt}/{sc.name}_c{k}.pt'
    keys = ['w2c', 'K', 'depth', 'gs_map', 'gs_conf', 'dy', 'bg', 'timestamps']
    inp = load_inputs(sc, sc.chunks[k], [0])
    if not os.path.exists(path):
        P = predict_full(model, inp)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({n: P[n].cpu() for n in keys}, path)
    P = {n: v.cuda() for n, v in torch.load(path).items()}
    P['images'] = inp['images'][None].cuda()
    P['views'], P['pads'] = inp['views'], inp['pads']
    return P


def chunk_scales(Ps, sc):
    """per chunk: LiDAR-oracle scale and ego-motion scale (translation ratio). A chunk without motion (> 0.5 m from its
    first frame) takes the median ego scale of the other chunks of the scene; None if the scene never moves."""
    A = [align(P, sc) for P in Ps]
    lidar = [a['scale_lidar'] for a in A]
    raw = [a['scale_traj'] for a in A]
    have = [x for x in raw if x is not None]
    ego = [x if x is not None else (float(np.median(have)) if have else None) for x in raw]
    return dict(lidar=lidar, ego=ego if have else None, ego_raw=raw)


def box_polygon(sc, box, t, c):
    """projected convex hull (net pixels) of a box clipped at z = 0.5 m, and its centre depth; None if not visible."""
    T = np.linalg.inv(sc.c2w[t, c])
    X = corners(box) @ T[:3, :3].T + T[:3, 3]
    pts = [p for p in X if p[2] >= 0.5]
    for a in range(8):                                       # edges: corner indices differing in exactly one bit
        for bit in (1, 2, 4):
            b = a ^ bit
            if X[a, 2] >= 0.5 > X[b, 2]:
                w = (X[a, 2] - 0.5) / (X[a, 2] - X[b, 2])
                pts.append(X[a] + w * (X[b] - X[a]))
    if len(pts) < 3:
        return None
    p = np.array(pts) @ sc.net_K(c, t).T
    uv = p[:, :2] / p[:, 2:]
    nh, nw = sc.net_size(c)
    if uv[:, 0].max() < 0 or uv[:, 0].min() > nw or uv[:, 1].max() < 0 or uv[:, 1].min() > nh:
        return None
    uv = np.clip(uv, -4000, 4000)
    z = (np.array(box['center']) @ T[:3, :3].T + T[:3, 3])[2]
    return cv2.convexHull(np.round(uv).astype(np.int32)), float(z)


def boxes_at(sc, t, c):
    """{instance: box} interpolated to the exposure time of image (t, c)."""
    tm = sc.time(t, c)
    near = {b['inst'] for k in sc.meta['boxes'] if abs(k['time'] - tm) < 0.75 for b in k['boxes']}
    out = {i: box_at(sc.meta['boxes'], i, tm) for i in sorted(near)}
    return {i: b for i, b in out.items() if b is not None}


def instance_map(sc, t, c):
    """[nh,nw] index into the returned instance list (-1 = none); overlaps go to the box with the nearer centre."""
    nh, nw = sc.net_size(c)
    polys = []
    for i, b in boxes_at(sc, t, c).items():
        p = box_polygon(sc, b, t, c)
        if p is not None and p[1] > 0:
            polys.append((p[1], i, p[0]))
    ids = np.full((nh, nw), -1, np.int32)
    names = []
    for z, i, hull in sorted(polys, key=lambda x: -x[0]):
        cv2.fillConvexPoly(ids, hull, len(names))
        names.append(i)
    return torch.from_numpy(ids).cuda(), names


def masks_of(sc, t, c):
    """moving: pixels of any moving-instance box. static_eval: non-sky, outside moving boxes, and a movable
    segmentation class only where a static-instance box covers it (parked vehicles stay in)."""
    nh, nw = sc.net_size(c)
    moving, static = np.zeros((nh, nw), np.uint8), np.zeros((nh, nw), np.uint8)
    for i, b in boxes_at(sc, t, c).items():
        p = box_polygon(sc, b, t, c)
        if p is not None:
            cv2.fillConvexPoly(moving if sc.meta['instances'][i]['moving'] else static, p[0], 1)
    moving, static = torch.from_numpy(moving).bool().cuda(), torch.from_numpy(static).bool().cuda()
    seg = sc.seg(t, c).cuda()
    movable = torch.isin(seg, torch.tensor(MOVABLE, device='cuda', dtype=seg.dtype))
    return dict(moving=moving, static_eval=(seg != SKY_CLASS) & ~moving & (~movable | static))
