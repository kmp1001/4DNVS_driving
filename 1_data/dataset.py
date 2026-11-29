"""Task 5 / 7 / 9.5: one joint training sample = a static voxel domain + all tracked vehicles intersecting it, with
conditions (current evidence, retrieved history, scenario), teacher labels and (render steps) target views.
Everything that goes INTO the model comes from inputs available at inference (ego poses, front-camera evidence banks,
HD map, tracked boxes); teacher content and target images are used for labels and losses only."""
from teacher import *

DOMAIN = (192, 192, 16)                    # static domain in voxels: 48 x 48 x 4 m
CAM_HEIGHT = 1.5                           # nuScenes front camera above ground (m), only to place the domain in z
PADDING = -2                               # label of padding voxels of the vehicle grids
PRESENCE_C, MAP_C = 2, 10                  # (vehicles, pedestrians) presence; map 8 + relative height + validity
OBJ_LOCAL_C, OBJ_VEC_C, TRAJ_C = 8, len(VEH_CLASSES) + 3 + 5, 6
NORM = f'{CACHE}/norm_{OBJ_TAG}.pt'
CONTEXT_MARGIN = 22.0                      # real evidence up to this far outside the domain is fixed rendering context (m)


class SceneData:
    """everything of one scene needed to assemble samples (GPU)."""

    def __init__(self, scene, teacher_scope='global', vehicles=True):
        """vehicles = False: static inputs only (static teacher checks before the vehicle representation exists)."""
        self.sc = Scene6(scene)
        bank = torch.load(f'{CACHE}/evidence/{scene}.pt')
        obj = torch.load(f'{CACHE}/evidence_obj_{OBJ_TAG}/{scene}.pt') if vehicles else dict(objects={}, repr=OBJ_TAG)
        assert obj['repr'] == OBJ_TAG, 'vehicle evidence of another representation'
        gpu = lambda d: {n: x.cuda() for n, x in d.items()}
        self.static = gpu(bank['static'])
        self.objects = {i: gpu(t) for i, t in obj['objects'].items()}
        self.sizes = bank['sizes']
        self.views = {k: [{n: (x.cuda() if torch.is_tensor(x) else x) for n, x in v.items()} for v in vs] for k, vs in bank['views'].items()}
        self.teacher = load_teacher(scene, teacher_scope) if vehicles else None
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
            self._mv[k] = torch.load(f'{RT}/{self.sc.name}/c{k}/mv.pt', mmap=True)
        for g in GROUPS_MV:
            views = [tuple(v) for v in self._mv[k][g]['views']]
            if (t, c) in views:
                return metric_depth(self._mv[k][g], views.index((t, c)))
        raise KeyError((t, c))

    def target(self, k, t, c):
        """cached target view: image [3,H,W] in [0,1], w2c, K (scene frame), sparse LiDAR depth (keyframes)."""
        if k not in self._targets:
            self._targets[k] = torch.load(f'{RT}/{self.sc.name}/c{k}/targets.pt', mmap=True)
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


def fuse(current, history, lo, shape):
    """current tokens + history tokens inside the grid whose voxel has no current token."""
    h = {n: x[in_grid(history['idx'].long(), lo, shape)] for n, x in history.items() if n in current}
    if len(h['idx']) and len(current['idx']):
        free = ~torch.isin(flat_key(h['idx'], lo, shape), flat_key(current['idx'], lo, shape))
        h = {n: x[free] for n, x in h.items()}
    return {n: torch.cat([current[n], h[n]]) for n in h}


def fixed_state(current, history, lo, shape, norm, branch, views_cur, views_all):
    """V2 fixed real evidence of one grid, for both history states {use_history: dict}:
      keep  [X,Y,Z] voxels with a real token (current first, retrieved history in voxels without a current one)
      y_ev  [X,Y,Z,19] its clean normalised variables (zero elsewhere); tok: the raw tokens (decoded for rendering)
      free  [X,Y,Z] conservative student free space outside keep (evidence.reliable_free), from the views of that state."""
    n = shape.tolist()
    N = int(shape.prod())
    centres = grid_centres(lo, shape)
    out = {}
    for use in (True, False):
        tok = fuse(current, history, lo, shape) if use else current
        inside = in_grid(tok['idx'].long(), lo, shape)
        tok = {name: tok[name][inside] for name in ('idx', 'code', 'anchor', 'off')}
        j = flat_key(tok['idx'], lo, shape)
        keep = torch.zeros(N, dtype=torch.bool, device='cuda')
        keep[j] = True
        assert int(keep.sum()) == len(j), 'one kept token per voxel'
        y_ev = torch.zeros(N, K_PCA + 3, device='cuda')
        y_ev[j] = (torch.cat([tok['off'] / VOX, tok['code']], 1) - norm['y_mean']) / norm['y_std']
        free = reliable_free(centres, views_all if use else views_cur, branch) & ~keep
        out[use] = dict(keep=keep.reshape(n), y_ev=y_ev.reshape(*n, -1), tok=tok, free=free.reshape(n))
    return out


def static_evidence(data, k, lo, shape, norm):
    cur_views, past_views = data.obs([k]), data.obs([j for j in data.chunks if j < k])
    current, history, stats = retrieve(data.static, k, lo, shape, lambda a, d: visibility_votes(a, cur_views, veto_max=d))
    centres = grid_centres(lo, shape)
    cur = evidence_grid(current, centre_votes(centres, cur_views), len(cur_views), lo, shape, norm['static'])
    his = evidence_grid(history, centre_votes(centres, past_views), len(past_views), lo, shape, norm['static'], now=data.mid_time(k))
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
    current, history, stats = retrieve(tok, k, lo, shape, lambda a, d: object_votes(a, posed_cur, veto_max=d))
    centres = grid_centres(lo, shape)
    cur = evidence_grid(current, object_votes(centres, posed_cur, half=VOX / 2), len(posed_cur), lo, shape, norm['object'])
    his = evidence_grid(history, object_votes(centres, posed_past, half=VOX / 2), len(posed_past), lo, shape, norm['object'], now=data.mid_time(k))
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
    fix = fixed_state(current, history, lo, shape, norm['object'], 'object', posed_cur, posed_cur + posed_past)
    t = data.teacher['objects'].get(i)
    if t is None:
        label = torch.full((int(shape.prod()),), -1, dtype=torch.int8, device='cuda')
        y, weight = torch.zeros(len(label), K_PCA + 3, device='cuda'), torch.ones(len(label), device='cuda')
    else:
        label, y, weight = object_labels(t, lo, shape)
    valid = (rel < raw).all(-1)
    for state in fix.values():
        state['free'] &= valid
    label[~valid.reshape(-1)] = PADDING                         # fixed zero: never updated, supervised, decoded or stored
    return dict(inst=i, lo=lo, shape=shape, current=cur, history=his, local=local_c, vector=vec, category=cat, size=size, traj=traj,
                traj_mask=seen, ref_pos=p / 20, label=label.reshape(*shape.tolist()), y=y.reshape(*shape.tolist(), -1),
                weight=weight.reshape(*shape.tolist()), valid=valid, tokens=dict(current=current, history=history), stats=stats, fix=fix)


# ------------------------------------------------------------------------------------------------- targets
def render_target(data, k, t, c, lo, shape, objects):
    """supervision of one target view: static pixels whose multi-view depth point lies inside the domain, plus the pixels
    of the included vehicles from the instance mask (projected box AND vehicle segmentation) - independent of whether the
    DGGT depth passes the box test. vehicle_fit = that mask eroded by 1 px (training loss)."""
    view = data.target(k, t, c)
    D = data.mv_view(k, t, c)
    own = ownership(data.sc, t, c, D, view['w2c'], view['K'], data.sizes)
    masks = vehicle_mask(data.sc, t, c)
    every = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    for m in masks.values():
        every |= m
    vv, uu = (own['static'] & ~every).nonzero(as_tuple=True)
    X = unproject_pixels(vv, uu, D[vv, uu], view['w2c'], view['K'])
    static = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    static[vv, uu] = inside_domain(X, lo, shape)
    vehicle, fit, back = torch.zeros_like(static), torch.zeros_like(static), torch.zeros_like(static)
    for i in objects:
        if i in masks:
            vehicle |= masks[i]
            fit |= ~(F.max_pool2d((~masks[i])[None, None].float(), 3, 1, 1)[0, 0] > 0.5)
            back |= supervision_masks(data.sc, i, t, c, masks[i])[1]
    back &= ~(F.max_pool2d(every[None, None].float(), 5, 1, 2)[0, 0] > 0.5)         # never within 2 px of any tracked vehicle
    poses = {i: box_scene(data.sc, i, t, c) for i in set(objects) | set(data.objects)}
    return dict(view, mask=static | vehicle, loss_mask=static | fit, static_mask=static, vehicle_mask=vehicle, vehicle_fit=fit, vehicle_back=back,
                vehicles={i: masks[i] for i in objects if i in masks}, poses=poses, mv_depth=D)


def region_masks(data, k, s, target):
    """A visible in the current student views, B only in earlier ones, C seen by no student view so far."""
    D, w2c, K = target['mv_depth'], target['w2c'], target['K']
    cur = data.views[k]
    past = [v for j in data.chunks if j < k for v in data.views[j]]
    seen_cur = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    seen_past = torch.zeros_like(seen_cur)
    tup = lambda vs: [(v['w2c'], v['K'], v['depth'], v['valid']) for v in vs]
    vv, uu = target['static_mask'].nonzero(as_tuple=True)
    X = unproject_pixels(vv, uu, D[vv, uu], w2c, K)
    seen_cur[vv, uu] = visibility_votes(X, tup(cur))[0] >= 1
    seen_past[vv, uu] = visibility_votes(X, tup(past))[0] >= 1
    for o in s['objects']:
        i = o['inst']
        if i not in target['vehicles']:
            continue
        vv, uu = target['vehicles'][i].nonzero(as_tuple=True)
        R, c = target['poses'][i]
        p = (unproject_pixels(vv, uu, D[vv, uu], w2c, K) - c) @ R
        seen_cur[vv, uu] = object_votes(p, object_posed_views(data, i, cur))[0] >= 1
        seen_past[vv, uu] = object_votes(p, object_posed_views(data, i, past))[0] >= 1
    m = target['mask']
    out = dict(all=m, static=target['static_mask'], vehicle=target['vehicle_mask'], A=m & seen_cur, B=m & ~seen_cur & seen_past,
               C=m & ~seen_cur & ~seen_past)
    for r in 'ABC':
        out[f'{r}_static'], out[f'{r}_vehicle'] = out[r] & target['static_mask'], out[r] & target['vehicle_mask']
    return out


def side_rear_unseen(t, min_px=2000):
    """V2: a side / rear camera view with enough never-seen (region C) pixels."""
    return t['c'] != 0 and int(t['regions']['C'].sum()) >= min_px


def choose_targets(data, k, rng, lo, shape, objects, n=2, min_px=2000):
    """V2: n random target views of the chunk, one of them a side / rear view with never-seen pixels (if one exists)."""
    keys = [(t, c) for t in data.sc.chunks[k] for c in range(6)]
    side, other = [], []
    for j in rng.permutation(len(keys)):
        tgt = render_target(data, k, *keys[j], lo, shape, objects)
        if int(tgt['mask'].sum()) < min_px:
            continue
        tgt['regions'] = region_masks(data, k, dict(objects=[dict(inst=i) for i in objects]), tgt)
        if not side and side_rear_unseen(tgt, min_px):
            side.append(tgt)
        elif len(other) < n:
            other.append(tgt)
        if side and len(other) >= n - 1:
            break
    return side + other[:n - len(side)]


def pick_targets(targets, rng, n=2, min_px=2000):
    """the same rule on an already rendered pool (overfit samples: all views of the chunk)."""
    pool = [t for t in targets if int(t['mask'].sum()) >= min_px]
    side = [t for t in pool if side_rear_unseen(t, min_px)]
    first = [side[rng.integers(len(side))]] if side else []
    rest = [t for t in pool if not any(t is f for f in first)]
    return first + [rest[j] for j in rng.permutation(len(rest))[:n - len(first)]]


def context_tokens(data, k, lo, shape, objects, history=True):
    """fixed rendering context from REAL evidence only (chunks <= k; history = False: chunk k only): static tokens outside
    the domain within CONTEXT_MARGIN of its sides (the latest observation per voxel) and the tokens of vehicles not
    generated here."""
    s = data.static
    a = lo[:2].cuda().float() * VOX
    b = a + shape[:2].cuda().float() * VOX
    near = ((s['anchor'][:, :2] >= a - CONTEXT_MARGIN) & (s['anchor'][:, :2] < b + CONTEXT_MARGIN)).all(1)
    allowed = lambda c: (c <= k) if history else (c == k)
    sel = allowed(s['chunk']) & ~in_grid(s['idx'].long(), lo, shape) & near
    t = {n: x[sel] for n, x in s.items()}
    if len(t['idx']):
        base = t['idx'].long().min(0).values
        pick = best_per_voxel(flat_key(t['idx'], base, t['idx'].long().max(0).values - base + 1), [(t['chunk'], True)])
        t = {n: x[pick] for n, x in t.items()}
    other = {}
    for i, o in data.objects.items():
        if i not in objects and bool(allowed(o['chunk']).any()):
            keep = allowed(o['chunk'])
            o = {n: x[keep] for n, x in o.items()}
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
    label, y, weight = static_labels(data.teacher, lo, shape)
    out = dict(scene=data.sc.name, chunk=k, domain=kind, lo=lo, shape=shape, ego_pos=ego[0], ego_heading=ego[1],
               current=cur, history=his, map=map_condition(data, k, lo, shape), presence=presence_condition(boxes, lo, shape, len(data.sc.chunks[k])),
               label=label.reshape(*shape.tolist()), y=y.reshape(*shape.tolist(), -1), weight=weight.reshape(*shape.tolist()), evidence=ev,
               objects=[object_sample(data, k, i, norm, ego) for i in ids],
               fix=fixed_state(ev['current'], ev['history'], lo, shape, norm['static'], 'static', data.obs([k]),
                               data.obs([j for j in data.chunks if j <= k])))
    if render:
        out['targets'] = choose_targets(data, k, rng, lo, shape, ids)
        out['context'] = context_tokens(data, k, lo, shape, ids)
        out['context_cur'] = context_tokens(data, k, lo, shape, ids, history=False)
    return out


def pairs(split):
    """(scene, chunk) pairs of the split that are in the evidence cache."""
    return [(s, k) for s in scene_names(split) for k in sorted(Scene6(s).chunks)]


def compute_norm(scenes, path=NORM):
    """mean / std of (offset / voxel, PCA code) over the occupied teacher tokens of the TRAINING scenes (static and
    vehicles pooled, confidence-weighted equally)."""
    rows = []
    for s in scenes:
        assert SPLIT_OF[s] == 'train'
        static, objects = teacher_files(s)
        t, o = torch.load(static), torch.load(objects)
        assert o['repr'] == OBJ_TAG
        for tok in [t['static']] + list(o['objects'].values()):
            rows.append(torch.cat([tok['off'] / VOX, tok['code']], 1).double())
    x = torch.cat(rows)
    mean, std = x.mean(0).float(), x.std(0).float()
    branch = {}
    for name in ['static', 'object']:
        part = []
        for s in scenes:
            static, objects = teacher_files(s)
            toks = [torch.load(static)['static']] if name == 'static' else list(torch.load(objects)['objects'].values())
            part += [torch.cat([t['off'] / VOX, t['code']], 1).double() for t in toks]
        part = torch.cat(part)
        branch[name] = dict(tokens=len(part), mean=part.mean(0).float(), std=part.std(0).float(),
                            normalised_mean=((part - mean.double()) / std.double()).mean(0).float(), normalised_std=((part - mean.double()) / std.double()).std(0).float())
    torch.save(dict(y_mean=mean, y_std=std, code_mean=mean[3:], code_std=std[3:], tokens=len(x), scenes=list(scenes), repr=OBJ_TAG, branches=branch), path)
    for name, b in branch.items():
        print(name, b['tokens'], 'tokens | raw std', [round(float(v), 3) for v in b['std']], '| normalised mean', [round(float(v), 2) for v in b['normalised_mean']],
              '| normalised std', [round(float(v), 2) for v in b['normalised_std']])
    print('norm from', len(x), 'tokens of', len(scenes), 'training scenes; code std', [round(float(v), 3) for v in std[3:]])


def load_norm(path=NORM):
    """normalisation statistics of the final training teacher, SEPARATE for the static and the vehicle branch (the vehicle
    codes are distributed differently): -> {'static' / 'object': {y_mean, y_std, code_mean, code_std}}. Checked: right
    representation, exactly the training scenes, finite non-zero std."""
    n = torch.load(path)
    assert n['repr'] == OBJ_TAG, 'statistics of another vehicle representation'
    assert sorted(n['scenes']) == scene_names('train'), 'statistics must come from exactly the training scenes'
    out = {}
    for branch in ['static', 'object']:
        mean, std = n['branches'][branch]['mean'], n['branches'][branch]['std']
        assert torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all(), branch
        out[branch] = dict(y_mean=mean.cuda(), y_std=std.cuda(), code_mean=mean[3:].cuda(), code_std=std[3:].cuda())
    return out
