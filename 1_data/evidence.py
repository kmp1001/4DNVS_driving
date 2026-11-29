"""Task 3 / 4: Real Evidence Banks (static and per object) built ONLY from the student inputs (front camera, mono encoding
group of every chunk), historical retrieval onto an aligned grid, free space from observed depth, and the separate
Generated Memory. Nothing generated is ever written into a bank."""
from s9 import *


def chunk_views(sc, k, G, groups):
    """observed views of one chunk: metric depth, non-sky validity, camera (scene frame), time (s from scene start)."""
    out = []
    for g in groups:
        for j, (t, c) in enumerate(G[g]['views']):
            w2c, K = sc.cam(t, c)
            out.append(dict(chunk=k, group=g, j=j, t=t, c=c, w2c=w2c, K=K, depth=metric_depth(G[g], j), valid=sc.seg(t, c).cuda() != SEG_SKY,
                            time=sc.time(t, c) - sc.time(0, 0)))
    return out


def view_points(sc, G, view, own, sizes):
    """owned static points (stride 4, additionally the cached non-sky & dynamic-logit mask) and vehicle points
    (stride 1, object frame) of one view -> (static part or None, {instance: part})."""
    g, j, t, c, w2c, K, D = view['group'], view['j'], view['t'], view['c'], view['w2c'], view['K'], view['depth']
    cached = unpack(G[g]['static'], len(G[g]['views']))[j].cuda()
    origin = torch.linalg.inv(w2c.double()).float()[:3, 3]
    kf = sorted({t_ for t_, _ in G[g]['views']}).index(t)
    dino, attn = G['dino'][kf, c], G[g]['attn'][j]

    def part(vv, uu, X, frame_R=None, frame_c=None):
        z = D[vv, uu]
        d = F.normalize(X - origin, dim=1)
        if frame_R is not None:
            X, d = (X - frame_c) @ frame_R, d @ frame_R
        return dict(X=X, dir=d, z=z, vv=vv, uu=uu, dino=dino, attn=attn)

    s4 = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
    s4[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE] = True
    vv, uu = (own['static'] & cached & s4).nonzero(as_tuple=True)
    static = part(vv, uu, unproject_pixels(vv, uu, D[vv, uu], w2c, K)) if len(vv) else None
    objects = {}
    for i, m in own['owned'].items():
        if int((m & s4).sum()) < 20:                      # a view is used for a vehicle if it owns >= 20 stride-4 points
            continue
        vv, uu = m.nonzero(as_tuple=True)
        R, centre = box_scene(sc, i, t, c)
        objects[i] = part(vv, uu, unproject_pixels(vv, uu, D[vv, uu], w2c, K), R, centre)
    return static, objects


def object_frame_views(sc, i, views):
    """the views in which instance i has a pose, with that pose: object points -> world = p R^T + c."""
    out = []
    for v in views:
        box = box_scene(sc, i, v['t'], v['c'])
        if box is not None:
            out.append((v, box[0], box[1]))
    return out


def object_votes(X, posed, half=0.0, veto_max=None):
    """visibility_votes for object-frame points: each view sees them at the object's pose of that view's time."""
    surface = torch.zeros(len(X), dtype=torch.int16, device='cuda')
    front = torch.zeros_like(surface)
    for v, R, centre in posed:
        s, f = visibility_votes(X @ R.T + centre, [(v['w2c'], v['K'], v['depth'], v['valid'])], half, veto_max)
        surface += s
        front += f
    return surface, front


def in_grid(idx, lo, shape):
    rel = idx - lo.to(idx.device)
    return ((rel >= 0) & (rel < shape.to(idx.device))).all(1)


@torch.no_grad()
def build_bank(sc, what, encoder, mu, V):
    """evidence bank of one scene from the mono views, per chunk, never merged across chunks.
    what = 'static' (encoder: frozen G0) -> {static tokens, views, sizes};
    what = 'object' (encoder: the vehicle ObjectModel) -> {objects {instance: tokens}, sizes, repr}."""
    sizes = vehicle_sizes(sc)
    static, objects, views_out = [], {}, {}
    for k in sorted(sc.chunks):
        G = load_chunk(sc.name, k, ['mono'])
        views = chunk_views(sc, k, G, ['mono'])
        parts, oparts = [], {}
        for view in views:
            own = ownership(sc, view['t'], view['c'], view['depth'], view['w2c'], view['K'], sizes)
            s, o = view_points(sc, G, view, own, sizes)
            if s is not None:
                s['avg'] = dict(dist=s['z'], dir=s['dir'], time=torch.full_like(s['z'], view['time']))
                parts.append(s)
            for i, p in o.items():
                p['avg'] = dict(dist=p['z'], dir=p['dir'], time=torch.full_like(p['z'], view['time']))
                oparts.setdefault(i, []).append(p)
        if what == 'static':
            e = encode_points(encoder, parts)
            code, off = codes(e['z'], e['anchor'], e['idx'], mu, V)
            surface, front = visibility_votes(e['anchor'], [(v['w2c'], v['K'], v['depth'], v['valid']) for v in views])
            static.append(dict(chunk=torch.full((len(code),), k), idx=e['idx'].int(), code=code, off=off, anchor=e['anchor'], count=e['count'],
                               ncons=surface, nviol=front, **e['avg']))
            views_out[k] = [dict(t=v['t'], c=v['c'], time=v['time'], w2c=v['w2c'].cpu(), K=v['K'].cpu(), depth=v['depth'].cpu(),
                                 valid=v['valid'].cpu()) for v in views]
        else:
            for i, ps in oparts.items():
                lo, shape = object_grid(sizes[i])
                e = encode_object(encoder, ps)
                keep = in_grid(e['idx'], lo, shape)
                if not keep.any():
                    continue
                code, off = codes(e['z'], e['anchor'], e['idx'], mu, V)
                surface, front = object_votes(e['anchor'], object_frame_views(sc, i, views))
                rec = dict(chunk=torch.full((len(code),), k), idx=e['idx'].int(), code=code, off=off, anchor=e['anchor'], count=e['count'],
                           ncons=surface, nviol=front, **e['avg'])
                objects.setdefault(i, []).append({n: x[keep.to(x.device)] for n, x in rec.items()})
        print(sc.name, 'chunk', k, what, len(static[-1]['idx']) if what == 'static' else f'vehicles {len(oparts)}', flush=True)
    cat = lambda rs: {n: torch.cat([r[n].cpu() for r in rs]) for n in rs[0]}
    if what == 'static':
        return dict(static=cat(static), views=views_out, sizes=sizes)
    return dict(objects={i: cat(r) for i, r in objects.items()}, sizes=sizes, repr=OBJ_TAG)


# ------------------------------------------------------------------------------------------------- retrieval
def flat_key(idx, lo, shape):
    r = idx.long() - lo.to(idx.device)
    shape = shape.to(idx.device)
    return (r[:, 0] * shape[1] + r[:, 1]) * shape[2] + r[:, 2]


def best_per_voxel(key, priorities):
    """index of the best candidate of every voxel; priorities: list of (tensor, descending), most important first."""
    order = torch.arange(len(key), device=key.device)
    for value, descending in reversed(priorities):            # stable sorts, least important first
        order = order[torch.sort(value[order], descending=descending, stable=True).indices]
    order = order[torch.sort(key[order], stable=True).indices]
    k = key[order]
    first = torch.ones_like(k, dtype=torch.bool)
    first[1:] = k[1:] != k[:-1]
    return order[first]


def retrieve(tokens, k, lo, shape, votes):
    """tokens of one bank (static, or one object; on the GPU), current chunk k, grid [lo, lo + shape).
    votes(anchors, veto_max) -> (surface, eligible see-through) against the CURRENT chunk's observed depth.
    current: the chunk's own tokens inside the grid.
    history: all earlier chunks, grid + 1 voxel halo, positions unchanged: drop invalid; drop geometric conflicts with
    distance-aware evidence: a current view may veto a history token only if it sees it at a depth <= 1.25 x the token's
    own source depth, and the token is dropped only if the eligible see-through views are >= 2 AND >= 2 x the supporting
    evidence (its own source + the current views that see it on a surface). Per voxel keep the best by current-view
    support (surface - eligible see-through), own consistency (ncons - nviol), log2 observation count, observation
    distance (5 m bins, nearer), recency.  -> (current, history, statistics)."""
    idx = tokens['idx'].long()
    cur = (tokens['chunk'] == k) & in_grid(idx, lo, shape)
    halo = (tokens['chunk'] < k) & in_grid(idx, lo - 1, shape + 2)
    current = {n: x[cur] for n, x in tokens.items()}
    h = {n: x[halo] for n, x in tokens.items()}
    stats = dict(candidates=int(halo.sum()), invalid=0, conflicts=0, contested=0, selected=0)
    if not stats['candidates']:
        return current, h, stats
    valid = (h['count'] >= 1) & torch.isfinite(h['code']).all(1)
    stats['invalid'] = int((~valid).sum())
    h = {n: x[valid] for n, x in h.items()}
    surface, front = votes(h['anchor'], VETO * h['dist'])
    conflict = (front >= 2) & (front >= 2 * (surface + 1))
    stats['conflicts'] = int(conflict.sum())
    stats['contested'] = int(((front >= 1) & ~conflict).sum())
    h = {n: x[~conflict] for n, x in h.items()}
    support = (surface - front)[~conflict]
    pick = best_per_voxel(flat_key(h['idx'], lo - 1, shape + 2),
                          [(support, True), ((h['ncons'] - h['nviol']), True), (torch.floor(torch.log2(h['count'])), True),
                           (torch.floor(h['dist'] / 5), False), (h['chunk'], True)])
    h = {n: x[pick] for n, x in h.items()}
    h['support'] = support[pick]
    stats['selected'] = len(pick)
    return current, h, stats


# feature layout of the condition grids
CUR_C = K_PCA + 3 + 1 + 3 + 4                      # code, offset, presence, state(surface/free/unknown), conf, dist, count, free share
HIS_C = CUR_C + 2                                  # + age (s / 10), retrieval support (views / 8)


def evidence_grid(tok, centres_votes, n_views, lo, shape, norm, now=None):
    """aligned condition grid [Nx, Ny, Nz, C] of retrieved tokens (inside the grid) plus the free-space evidence of the
    same observation set. centres_votes = (surface, free) vote counts of every voxel centre (flattened); missing voxels
    are zero and flagged by presence = 0 and the state channels."""
    N = int(shape.prod())
    C = CUR_C if now is None else HIS_C
    grid = torch.zeros(N, C, device='cuda')
    surface, free = centres_votes
    grid[:, CUR_C - 1] = free.float() / max(n_views, 1)
    present = torch.zeros(N, dtype=torch.bool, device='cuda')
    inside = in_grid(tok['idx'].long(), lo, shape) if len(tok['idx']) else torch.zeros(0, dtype=torch.bool, device='cuda')
    t = {n: x[inside] for n, x in tok.items()}
    if len(t['idx']):
        j = flat_key(t['idx'], lo, shape)
        present[j] = True
        grid[j, :K_PCA] = (t['code'] - norm['code_mean']) / norm['code_std']
        grid[j, K_PCA:K_PCA + 3] = t['off'] / VOX
        grid[j, K_PCA + 3] = 1
        seen = (t['ncons'] + t['nviol']).float()
        grid[j, K_PCA + 7] = torch.where(seen > 0, t['ncons'].float() / seen.clamp(min=1), torch.zeros_like(seen))
        grid[j, K_PCA + 8] = t['dist'] / 50
        grid[j, K_PCA + 9] = torch.log1p(t['count']) / 8
        if now is not None:
            grid[j, CUR_C] = (now - t['time']) / 10
            grid[j, CUR_C + 1] = t['support'].float() / 8          # current-view support minus eligible see-through
    is_free = ~present & (free >= 1) & (free > surface)
    grid[:, K_PCA + 4] = present.float()
    grid[:, K_PCA + 5] = is_free.float()
    grid[:, K_PCA + 6] = (~present & ~is_free).float()
    return grid.reshape(*shape.tolist(), C)


FREE_VIEWS = dict(static=3, object=5)              # views that must see through the voxel centre (none may see a surface)
FREE_HALF = dict(static=VOX / 2, object=VOX)       # extra depth margin on top of tau(D); vehicles more conservative


@torch.no_grad()
def reliable_free(centres, views, branch):
    """V2 conservative student free space of voxel centres from observed student views only (inference information).
    views: static -> (w2c, K, depth, valid) tuples; object -> posed views [(view, R, centre)]."""
    if branch == 'static':
        surface, front = visibility_votes(centres, views, half=FREE_HALF[branch])
    else:
        surface, front = object_votes(centres, views, half=FREE_HALF[branch])
    return (front >= FREE_VIEWS[branch]) & (surface == 0)


def grid_centres(lo, shape):
    g = torch.meshgrid(*[torch.arange(int(a), int(a + n), device='cuda') for a, n in zip(lo, shape)], indexing='ij')
    return (torch.stack(g, -1).reshape(-1, 3).float() + 0.5) * VOX


class GeneratedMemory:
    """generated content of earlier chunks, kept apart from the real evidence banks: world voxel index (static) or
    (instance, local voxel index) -> (normalised variables, occupied). Real observations always take priority: a voxel
    with real evidence is never read from the memory and its entry is removed."""

    def __init__(self):
        self.static, self.objects = {}, {}

    def write(self, store, idx, y, occupied, real):
        """store: self.static or self.objects.setdefault(instance, {}); idx [N,3], y [N,19], occupied [N], real [N]
        (voxel has real evidence)."""
        for key, value, occ, r in zip(map(tuple, idx.tolist()), y.cpu(), occupied.tolist(), real.tolist()):
            if r:
                store.pop(key, None)
            else:
                store[key] = (value, occ)

    def read(self, store, idx, real):
        """-> (mask [N] of voxels held by the memory and without real evidence, y [N,19], occupied [N])."""
        hit = torch.zeros(len(idx), dtype=torch.bool)
        y = torch.zeros(len(idx), 3 + K_PCA)
        occ = torch.zeros(len(idx), dtype=torch.bool)
        for n, (key, r) in enumerate(zip(map(tuple, idx.tolist()), real.tolist())):
            if not r and key in store:
                hit[n] = True
                y[n], occ[n] = store[key]
        return hit, y, occ
