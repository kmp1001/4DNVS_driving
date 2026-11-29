"""Task 5 / 7 / 9.5: one joint training sample = a static voxel domain + all tracked vehicles intersecting it, with
conditions (current evidence, retrieved history, scenario), teacher labels and (render steps) target views.
Everything that goes INTO the model comes from inputs available at inference (ego poses, front-camera evidence banks,
HD map, tracked boxes); teacher content and target images are used for labels and losses only."""
from teacher import *

DOMAIN = (64, 64, 16)                      # static domain in voxels (16 x 16 x 4 m), benchmark value, not final
CAM_HEIGHT = 1.5                           # nuScenes front camera above ground (m), only to place the domain in z
PRESENCE_C, MAP_C = 2, 10                  # (vehicles, pedestrians) presence; map 8 + relative height + validity
OBJ_LOCAL_C, OBJ_VEC_C, TRAJ_C = 8, len(VEH_CLASSES) + 3 + 5, 6
NORM = f'{CACHE}/norm.pt'
CONTEXT_RADIUS = 30.0                      # real evidence outside the domain used as fixed rendering context


class SceneData:
    """everything of one scene needed to assemble samples (GPU)."""

    def __init__(self, scene, teacher_scope='global'):
        self.sc = Scene6(scene)
        bank = torch.load(f'{CACHE}/evidence/{scene}.pt')
        gpu = lambda d: {n: x.cuda() for n, x in d.items()}
        self.static = gpu(bank['static'])
        self.objects = {i: gpu(t) for i, t in bank['objects'].items()}
        self.sizes = bank['sizes']
        self.views = {k: [{n: (x.cuda() if torch.is_tensor(x) else x) for n, x in v.items()} for v in vs] for k, vs in bank['views'].items()}
        self.teacher = load_teacher(f'{CACHE}/teacher/{scene}_{teacher_scope}.pt')
        m = np.load(f'{CACHE}/scenario/{scene}.npz')
        self.bev, self.bev_lo = torch.from_numpy(m['bev']).float().cuda(), torch.tensor([int(m['i0']), int(m['j0'])])
        self.chunks = sorted(self.views)
        self._mv, self._targets = {}, {}

    # observed views as (w2c, K, depth, valid) tuples
    def obs(self, chunks):
        return [(v['w2c'], v['K'], v['depth'], v['valid']) for k in chunks for v in self.views[k]]

    def mid_time(self, k):
        return float(np.mean([v['time'] for v in self.views[k]]))

    def ego(self, k):
        """front camera of the chunk's middle keyframe: (position, heading) in the scene frame; mean camera height."""
        kfs = self.sc.chunks[k]
        w2c = self.sc.w2s @ self.sc.c2w[kfs[len(kfs) // 2], 0]
        pos = torch.tensor(w2c[:3, 3], dtype=torch.float32, device='cuda')
        heading = float(np.arctan2(w2c[1, 2], w2c[0, 2]))
        height = float(np.mean([(self.sc.w2s @ self.sc.c2w[t, 0])[2, 3] for t in kfs]))
        return pos, heading, height

    def mv_view(self, k, t, c):
        """multi-view (teacher) depth of target keyframe (t, c): used for supervision masks and evaluation only."""
        if k not in self._mv:
            load = lambda g: torch.load(f'{ROOT}/{self.sc.name}/c{k}/{g}.pt', mmap=True)
            self._mv[k] = {g: {n: v for n, v in load(g).items() if n in ('views', 'depth', 'view_scale')} for g in GROUPS_MV}
        for g in GROUPS_MV:
            views = [tuple(v) for v in self._mv[k][g]['views']]
            if (t, c) in views:
                return metric_depth(self._mv[k][g], views.index((t, c)))
        raise KeyError((t, c))

    def target(self, k, t, c):
        """cached target view: image [3,H,W] in [0,1], w2c, K (scene frame), sparse LiDAR depth (keyframes)."""
        if k not in self._targets:
            self._targets[k] = torch.load(f'{ROOT}/{self.sc.name}/c{k}/targets.pt', mmap=True)
        T = self._targets[k]
        n = T['keys'].index((t, c))
        lidar = torch.zeros(H_ * W_)
        lidar[T['lidar_idx'][n].long()] = T['lidar_z'][n]
        return dict(image=T['image'][n].cuda().float() / 255, w2c=T['w2c'][n].cuda(), K=T['K'][n].cuda(), lidar=lidar.reshape(H_, W_).cuda(), t=t, c=c)


# ------------------------------------------------------------------------------------------------- domain
def choose_domain(data, k, rng, shape=DOMAIN):
    """origin voxel of the static domain, x / y snapped to the 2 m global cells. Centre drawn from inference-time
    information only: 50 % around a current static evidence token, 25 % around a voxel seen only by history, 25 %
    relative to a keyframe pose (forward U(-8, 32) m, lateral U(-16, 16) m). Categories without any voxel are redrawn."""
    cur = data.static['idx'][data.static['chunk'] == k]
    past = data.static['idx'][data.static['chunk'] < k]
    if len(past):
        lo = torch.minimum(past.min(0).values, cur.min(0).values).long()
        shp = torch.maximum(past.max(0).values, cur.max(0).values).long() - lo + 1
        past = past[~torch.isin(flat_key(past, lo, shp), flat_key(cur, lo, shp))]
    while True:
        kind = ['current', 'history', 'ego'][rng.choice(3, p=[0.5, 0.25, 0.25])]
        if kind == 'ego':
            t = data.sc.chunks[k][rng.integers(len(data.sc.chunks[k]))]
            T = data.sc.w2s @ data.sc.c2w[t, 0]
            yaw = np.arctan2(T[1, 2], T[0, 2])
            f, l = rng.uniform(-8, 32), rng.uniform(-16, 16)
            centre = T[:2, 3] + f * np.array([np.cos(yaw), np.sin(yaw)]) + l * np.array([-np.sin(yaw), np.cos(yaw)])
            break
        pool = cur if kind == 'current' else past
        if len(pool):
            centre = (pool[rng.integers(len(pool))][:2].cpu().numpy() + 0.5) * VOX + rng.uniform(-4, 4, 2)
            break
    xy = np.floor((centre - np.array(shape[:2]) * VOX / 2) / 2).astype(int) * 8
    return domain_origin(data, k, xy), kind


def domain_origin(data, k, xy_voxel):
    """z origin: 0.5 m below the ground under the chunk's mean camera height."""
    height = data.ego(k)[2]
    return torch.tensor([int(xy_voxel[0]), int(xy_voxel[1]), int(np.floor((height - CAM_HEIGHT - 0.5) / VOX))])


def ego_domain(sc, k, shape=DOMAIN, forward=4.0):
    """fixed domain of evaluation / benchmarks: centred `forward` metres ahead of the chunk's middle ego pose."""
    kfs = sc.chunks[k]
    T = sc.w2s @ sc.c2w[kfs[len(kfs) // 2], 0]
    yaw = np.arctan2(T[1, 2], T[0, 2])
    centre = T[:2, 3] + forward * np.array([np.cos(yaw), np.sin(yaw)])
    xy = np.floor((centre - np.array(shape[:2]) * VOX / 2) / 2).astype(int) * 8
    height = float(np.mean([(sc.w2s @ sc.c2w[t, 0])[2, 3] for t in kfs]))
    return torch.tensor([int(xy[0]), int(xy[1]), int(np.floor((height - CAM_HEIGHT - 0.5) / VOX))])


def inside_domain(X, lo, shape):
    a = lo.to(X.device).float() * VOX
    return ((X >= a) & (X < a + shape.to(X.device).float() * VOX)).all(-1)


# ------------------------------------------------------------------------------------------------- static conditions
def centre_votes(centres, views):
    return visibility_votes(centres, views, half=VOX / 2)


def static_evidence(data, k, lo, shape, norm):
    cur_views, past_views = data.obs([k]), data.obs([j for j in data.chunks if j < k])
    current, history, stats = retrieve(data.static, k, lo, shape, lambda a: visibility_votes(a, cur_views))
    centres = grid_centres(lo, shape)
    cur = evidence_grid(current, centre_votes(centres, cur_views), len(cur_views), lo, shape, norm)
    his = evidence_grid(history, centre_votes(centres, past_views), len(past_views), lo, shape, norm, now=data.mid_time(k))
    return cur, his, dict(current=current, history=history, stats=stats)


def map_condition(data, k, lo, shape):
    nx, ny, nz = shape.tolist()
    offset = lo[:2] - data.bev_lo
    out = torch.zeros(9, nx, ny, device='cuda')
    x0, y0 = max(0, -int(offset[0])), max(0, -int(offset[1]))
    x1, y1 = min(nx, data.bev.shape[1] - int(offset[0])), min(ny, data.bev.shape[2] - int(offset[1]))
    if x1 > x0 and y1 > y0:
        out[:, x0:x1, y0:y1] = data.bev[:, int(offset[0]) + x0:int(offset[0]) + x1, int(offset[1]) + y0:int(offset[1]) + y1]
    out = out.permute(1, 2, 0)[:, :, None].expand(-1, -1, nz, -1)
    z = (torch.arange(nz, device='cuda') + int(lo[2]) + 0.5) * VOX
    rel = ((z - data.ego(k)[2]) / 4).reshape(1, 1, nz, 1).expand(nx, ny, -1, -1)
    return torch.cat([out[..., :8], rel, out[..., 8:]], -1)


def boxes_of_chunk(data, k):
    """tracked boxes of the chunk's keyframes in the scene frame: [(keyframe position, instance, R, centre, half, vehicle)]."""
    out = []
    w = torch.from_numpy(data.sc.w2s).cuda()
    for n, t in enumerate(data.sc.chunks[k]):
        for b in data.sc.meta['boxes'][t]['boxes']:
            meta = data.sc.meta['instances'][b['inst']]
            if not (meta['vehicle'] or meta['category'].startswith('human')):
                continue
            bt = box_at(data.sc.meta['boxes'], b['inst'], data.sc.time(t, 0))
            if bt is None:
                continue
            R = (w[:3, :3] @ torch.from_numpy(quat_R(bt['quat'])).cuda()).float()
            c = (w[:3, :3] @ torch.tensor(bt['center'], dtype=torch.float64, device='cuda') + w[:3, 3]).float()
            wdt, lng, hgt = bt['size']
            out.append((n, b['inst'], R, c, torch.tensor([lng, wdt, hgt], device='cuda').float() / 2, meta['vehicle']))
    return out


def presence_condition(boxes, lo, shape, n_kf):
    """per voxel: share of the chunk's keyframes in which a vehicle (channel 0) / pedestrian (1) box covers the centre."""
    centres = grid_centres(lo, shape)
    mid = centres.mean(0)
    reach = float((shape.float() * VOX).norm()) / 2
    hit = torch.zeros(n_kf, 2, len(centres), dtype=torch.bool, device='cuda')
    for n, _, R, c, half, vehicle in boxes:
        if float((c - mid).norm()) < reach + float(half.norm()):
            hit[n, 0 if vehicle else 1] |= (((centres - c) @ R).abs() <= half).all(1)
    return hit.float().mean(0).T.reshape(*shape.tolist(), 2)


def objects_in_domain(boxes, lo, shape):
    """vehicles whose box (any keyframe of the chunk) reaches into the domain."""
    a = lo[:2].cuda().float() * VOX
    b = a + shape[:2].cuda().float() * VOX
    out = []
    for _, i, _, c, half, vehicle in boxes:
        d = (c[:2] - torch.maximum(torch.minimum(c[:2], b), a)).norm()
        if vehicle and i not in out and float(d) <= float(half[:2].norm()):
            out.append(i)
    return sorted(out)


# ------------------------------------------------------------------------------------------------- object conditions
def object_posed_views(data, i, views):
    """[(view dict, R, centre)] of the observed views in which instance i has a pose."""
    out = []
    for v in views:
        box = box_scene(data.sc, i, v['t'], v['c'])
        if box is not None:
            out.append((v, box[0], box[1]))
    return out


def object_sample(data, k, i, norm, ego):
    size = data.sizes[i]
    lo, shape = object_grid(size)
    posed_cur = object_posed_views(data, i, data.views[k])
    posed_past = object_posed_views(data, i, [v for j in data.chunks if j < k for v in data.views[j]])
    tok = data.objects.get(i)
    if tok is None:                          # never observed by the front camera: still generated, no evidence
        tok = {n: x[:0] for n, x in data.static.items()}
    current, history, stats = retrieve(tok, k, lo, shape, lambda a: object_votes(a, posed_cur))
    centres = grid_centres(lo, shape)
    cur = evidence_grid(current, object_votes(centres, posed_cur, half=VOX / 2), len(posed_cur), lo, shape, norm)
    his = evidence_grid(history, object_votes(centres, posed_past, half=VOX / 2), len(posed_past), lo, shape, norm, now=data.mid_time(k))
    half = torch.tensor(size, device='cuda').float() / 2
    raw = torch.ceil((half + OBJ_MARGIN) / VOX).long() - lo.cuda()            # voxels before padding to an even size
    rel = torch.stack(torch.meshgrid(*[torch.arange(int(n), device='cuda') for n in shape], indexing='ij'), -1)
    local = centres.reshape(*shape.tolist(), 3)
    local_c = torch.cat([local / 5, local / half, (local.abs() <= half).all(-1, keepdim=True).float(), (rel < raw).all(-1, keepdim=True).float()], -1)
    pos, heading, _ = ego
    c_h, s_h = np.cos(heading), np.sin(heading)
    to_ego = torch.tensor([[c_h, s_h, 0], [-s_h, c_h, 0], [0, 0, 1]], dtype=torch.float32, device='cuda')
    traj = torch.zeros(len(data.sc.chunks[k]), TRAJ_C, device='cuda')
    seen = torch.zeros(len(data.sc.chunks[k]), dtype=torch.bool, device='cuda')
    poses = []
    for n, t in enumerate(data.sc.chunks[k]):
        box = box_scene(data.sc, i, t, 0)
        if box is None:
            continue
        R, c = box
        p = to_ego @ (c - pos)
        yaw = float(torch.atan2(R[1, 0], R[0, 0])) - heading
        traj[n] = torch.tensor([*(p / 20).tolist(), np.sin(yaw), np.cos(yaw), (data.sc.time(t, 0) - data.sc.time(data.sc.chunks[k][0], 0)) / 5],
                               device='cuda')
        seen[n] = True
        poses.append((n, p, yaw))
    _, p, yaw = min(poses, key=lambda x: abs(x[0] - len(data.sc.chunks[k]) // 2))
    cat = VEH_CLASSES.index(data.sc.meta['instances'][i]['category'])
    vec = torch.cat([F.one_hot(torch.tensor(cat, device='cuda'), len(VEH_CLASSES)).float(), torch.tensor(size, device='cuda').float() / 10,
                     p / 20, torch.tensor([np.sin(yaw), np.cos(yaw)], dtype=torch.float32, device='cuda')])
    t = data.teacher['objects'].get(i)
    if t is None:
        label = torch.full((int(shape.prod()),), -1, dtype=torch.int8, device='cuda')
        y = torch.zeros(len(label), K_PCA + 3, device='cuda')
    else:
        label, y = object_labels(t, lo, shape)
    valid = (rel < raw).all(-1).reshape(-1)
    label[~valid] = -1                                          # padding voxels are never supervised
    return dict(inst=i, lo=lo, shape=shape, current=cur, history=his, local=local_c, vector=vec, category=cat, size=size, traj=traj,
                traj_mask=seen, ref_pos=p / 20, label=label.reshape(*shape.tolist()), y=y.reshape(*shape.tolist(), -1),
                tokens=dict(current=current, history=history), stats=stats)


# ------------------------------------------------------------------------------------------------- targets
def render_target(data, k, t, c, lo, shape, objects):
    """supervision of one target view: pixels the domain is responsible for = static pixels whose multi-view depth point
    lies inside the domain, plus the owned pixels of the included vehicles."""
    view = data.target(k, t, c)
    D = data.mv_view(k, t, c)
    own = ownership(data.sc, t, c, D, view['w2c'], view['K'], data.sizes)
    vv, uu = own['static'].nonzero(as_tuple=True)
    X = unproject_pixels(vv, uu, D[vv, uu], view['w2c'], view['K'])
    mask = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    mask[vv, uu] = inside_domain(X, lo, shape)
    vehicle = torch.zeros_like(mask)
    for i in objects:
        if i in own['owned']:
            vehicle |= own['owned'][i]
    poses = {i: box_scene(data.sc, i, t, c) for i in set(objects) | set(data.objects)}
    return dict(view, mask=mask | vehicle, static_mask=mask, vehicle_mask=vehicle, poses=poses, mv_depth=D, own=own)


def choose_targets(data, k, rng, lo, shape, objects, n=2, min_px=2000):
    keys = [(t, c) for t in data.sc.chunks[k] for c in range(6)]
    out = []
    for j in rng.permutation(len(keys)):
        tgt = render_target(data, k, *keys[j], lo, shape, objects)
        if int(tgt['mask'].sum()) >= min_px:
            out.append(tgt)
        if len(out) == n:
            break
    return out


def context_tokens(data, k, lo, shape, objects):
    """fixed rendering context from REAL evidence only (chunks <= k): static tokens outside the domain within 30 m of its
    centre (the latest observation per voxel) and the tokens of vehicles not generated in this sample."""
    s = data.static
    centre = (lo.cuda().float() + shape.cuda().float() / 2) * VOX
    sel = (s['chunk'] <= k) & ~in_grid(s['idx'].long(), lo, shape) & ((s['anchor'][:, :2] - centre[:2]).norm(dim=1) < CONTEXT_RADIUS)
    t = {n: x[sel] for n, x in s.items()}
    if len(t['idx']):
        base = t['idx'].long().min(0).values
        pick = best_per_voxel(flat_key(t['idx'], base, t['idx'].long().max(0).values - base + 1), [(t['chunk'], True)])
        t = {n: x[pick] for n, x in t.items()}
    other = {}
    for i, o in data.objects.items():
        if i not in objects and bool((o['chunk'] <= k).any()):
            o = {n: x[o['chunk'] <= k] for n, x in o.items()}
            base = o['idx'].long().min(0).values
            pick = best_per_voxel(flat_key(o['idx'], base, o['idx'].long().max(0).values - base + 1), [(o['chunk'], True)])
            other[i] = {n: x[pick] for n, x in o.items()}
    return dict(static=t, objects=other)


@torch.no_grad()
def assemble(data, k, rng, norm, shape=DOMAIN, render=False, lo=None):
    shape = torch.tensor(shape)
    kind = 'given'
    if lo is None:
        lo, kind = choose_domain(data, k, rng, tuple(shape.tolist()))
    cur, his, ev = static_evidence(data, k, lo, shape, norm)
    boxes = boxes_of_chunk(data, k)
    ego = data.ego(k)
    ids = objects_in_domain(boxes, lo, shape)
    label, y = static_labels(data.teacher, lo, shape)
    out = dict(scene=data.sc.name, chunk=k, domain=kind, lo=lo, shape=shape, ego_pos=ego[0], ego_heading=ego[1],
               current=cur, history=his, map=map_condition(data, k, lo, shape), presence=presence_condition(boxes, lo, shape, len(data.sc.chunks[k])),
               label=label.reshape(*shape.tolist()), y=y.reshape(*shape.tolist(), -1), evidence=ev,
               objects=[object_sample(data, k, i, norm, ego) for i in ids])
    if render:
        out['targets'] = choose_targets(data, k, rng, lo, shape, ids)
        out['context'] = context_tokens(data, k, lo, shape, ids)
    return out


def pairs(split):
    """(scene, chunk) pairs of the split that are in the evidence cache."""
    return [(s, k) for s in scene_names(split) for k in sorted(Scene6(s).chunks)]


def compute_norm(scenes, path=NORM):
    """mean / std of (offset / voxel, PCA code) over the occupied teacher tokens of the TRAINING scenes (static and
    vehicles pooled)."""
    rows = []
    for s in scenes:
        assert SPLIT_OF[s] == 'train'
        t = torch.load(f'{CACHE}/teacher/{s}_global.pt')
        for tok in [t['static']] + list(t['objects'].values()):
            rows.append(torch.cat([tok['off'] / VOX, tok['code']], 1).double())
    x = torch.cat(rows)
    mean, std = x.mean(0).float(), x.std(0).float()
    torch.save(dict(y_mean=mean, y_std=std, code_mean=mean[3:], code_std=std[3:], tokens=len(x), scenes=list(scenes)), path)
    print('norm from', len(x), 'tokens of', len(scenes), 'training scenes; code std', [round(float(v), 3) for v in std[3:]])


def load_norm(path=NORM):
    return {n: (v.cuda() if torch.is_tensor(v) else v) for n, v in torch.load(path).items()}
