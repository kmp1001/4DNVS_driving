"""Task 6: scene-level multi-view teacher {static GSF, canonical vehicle GSFs, trajectories} from all cached chunks
(front and rear camera groups were encoded SEPARATELY per chunk by DGGT; nothing here is one joint pass).
The same function restricted to one chunk gives the per-chunk multi-view teacher used for comparison.

Candidates are grouped per voxel by their source (chunk, camera group). Reliability of a candidate = visibility votes of
its mean point against the observed depth of every OTHER group's views (vehicles: moved to each view's object pose).
Conflicting candidates (front >= 1 and front > surface) are dropped; per voxel the best group by consistency
(surface - front), then observation distance (5 m bins, nearer), then point count is kept - points of different groups
are never averaged - and the selected points go through the frozen G0 encoder (spatially tiled with halo).
Labels: occupied = teacher token; free = voxel centre seen through by >= 3 views and never on a surface, and (static)
holding no LiDAR map point; everything else unknown. LiDAR is used here only (supervision), never as a student input."""
from evidence import *

GROUPS_MV = ['front', 'back']


def collect(sc, chunks):
    """per view of the chunks: observed view + owned static / vehicle points tagged with the source group id."""
    sizes = vehicle_sizes(sc)
    views, static, objects = [], [], {}
    for k in chunks:
        G = load_chunk(sc.name, k, GROUPS_MV)
        for view in chunk_views(sc, k, G, GROUPS_MV):
            view['gid'] = k * 2 + GROUPS_MV.index(view['group'])
            own = ownership(sc, view['t'], view['c'], view['depth'], view['w2c'], view['K'], sizes)
            s, o = view_points(sc, G, view, own, sizes)
            to_cpu = lambda p: {n: x.cpu() for n, x in p.items()} | dict(gid=view['gid'])
            if s is not None:
                static.append(to_cpu(s))
            for i, p in o.items():
                objects.setdefault(i, []).append(to_cpu(p))
            views.append(view)
    return sizes, views, static, objects


def select(parts, votes_all, votes_own):
    """parts (CPU) -> per part a bool mask of the points whose (voxel, group) candidate wins its voxel, + statistics and
    the winning candidates {idx, ncons, nviol, gid}."""
    X = torch.cat([p['X'] for p in parts]).cuda()
    z = torch.cat([p['z'] for p in parts]).cuda()
    gid = torch.cat([torch.full((len(p['X']),), p['gid']) for p in parts]).cuda()
    idx = torch.floor(X / VOX).long()
    uniq, cid = torch.unique(torch.cat([idx, gid[:, None]], 1), dim=0, return_inverse=True)
    n = len(uniq)
    cnt = torch.bincount(cid, minlength=n).float()
    mean = torch.zeros(n, 3, device='cuda').index_add_(0, cid, X) / cnt[:, None]
    dist = torch.zeros(n, device='cuda').index_add_(0, cid, z) / cnt
    surface, front = votes_all(mean)
    own_s, own_f = votes_own(mean, uniq[:, 3])
    surface, front = surface - own_s, front - own_f
    ok = ~((front >= 1) & (front > surface))
    vox, vid = torch.unique(uniq[:, :3], dim=0, return_inverse=True)
    keep = torch.nonzero(ok)[:, 0]
    win = keep[best_per_voxel(vid[keep], [((surface - front)[keep], True), (torch.floor(dist[keep] / 5), False), (cnt[keep], True)])]
    chosen = torch.zeros(n, dtype=torch.bool, device='cuda')
    chosen[win] = True
    point_ok = chosen[cid].cpu()
    masks, a = [], 0
    for p in parts:
        masks.append(point_ok[a:a + len(p['X'])])
        a += len(p['X'])
    stats = dict(candidates=n, conflicting=int((~ok).sum()), voxels=len(vox), voxels_all_conflicting=len(vox) - len(win))
    winners = dict(idx=uniq[win, :3], ncons=surface[win], nviol=front[win], gid=uniq[win, 3])
    return masks, stats, winners


def encode_selected(g0, parts, masks, winners, mu, V):
    sel = []
    for p, m in zip(parts, masks):
        if m.any():
            q = {n: p[n][m].cuda() for n in ['X', 'dir', 'z', 'vv', 'uu']}
            q.update(dino=p['dino'], attn=p['attn'], avg=dict(dist=q['z']))
            sel.append(q)
    e = encode_points(g0, sel)
    code, off = codes(e['z'], e['anchor'], e['idx'], mu, V)
    pos = lookup(winners['idx'], e['idx'])
    assert bool((pos >= 0).all()), 'every encoded voxel has exactly one winning candidate'
    return dict(idx=e['idx'].int().cpu(), code=code.cpu(), off=off.cpu(), anchor=e['anchor'].cpu(), count=e['count'].cpu(),
                dist=e['avg']['dist'].cpu(), ncons=winners['ncons'][pos].cpu(), nviol=winners['nviol'][pos].cpu(), gid=winners['gid'][pos].cpu())


def lookup(table_idx, query_idx):
    """position of every query voxel in table_idx (-1 if absent)."""
    lo = torch.minimum(table_idx.min(0).values, query_idx.min(0).values)
    shape = torch.maximum(table_idx.max(0).values, query_idx.max(0).values) - lo + 1
    a, b = flat_key(table_idx, lo, shape), flat_key(query_idx, lo, shape)
    order = torch.argsort(a)
    pos = torch.searchsorted(a[order], b).clamp(max=len(a) - 1)
    return torch.where(a[order][pos] == b, order[pos], torch.full_like(pos, -1))


@torch.no_grad()
def build_teacher(sc, g0, mu, V, chunks):
    sizes, views, static, objects = collect(sc, chunks)
    tup = lambda vs: [(v['w2c'], v['K'], v['depth'], v['valid']) for v in vs]
    by_gid = {}
    for v in views:
        by_gid.setdefault(v['gid'], []).append(v)

    def own_votes(X, gid):
        s = torch.zeros(len(X), dtype=torch.int16, device='cuda')
        f = torch.zeros_like(s)
        for g, vs in by_gid.items():
            m = gid == g
            if m.any():
                s[m], f[m] = visibility_votes(X[m], tup(vs))
        return s, f

    masks, stats, winners = select(static, lambda X: visibility_votes(X, tup(views)), own_votes)
    tok = encode_selected(g0, static, masks, winners, mu, V)
    # free-space volume over the token extent
    lo = tok['idx'].min(0).values.long() - torch.tensor([16, 16, 8])
    shape = tok['idx'].max(0).values.long() + torch.tensor([17, 17, 9]) - lo
    cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
    w = torch.from_numpy(sc.w2s).float().cuda()
    cloud = (cloud + torch.from_numpy(sc.origin).float().cuda()) @ w[:3, :3].T + w[:3, 3]
    lidar_idx = torch.floor(cloud / VOX).long() - lo.cuda()
    lidar_idx = lidar_idx[((lidar_idx >= 0) & (lidar_idx < shape.cuda())).all(1)]
    occupied_lidar = torch.zeros(int(shape.prod()), dtype=torch.bool, device='cuda')
    occupied_lidar[(lidar_idx[:, 0] * shape[1] + lidar_idx[:, 1]) * shape[2] + lidar_idx[:, 2]] = True
    free = torch.zeros_like(occupied_lidar)
    step = 2_000_000
    for a in range(0, len(free), step):
        j = torch.arange(a, min(a + step, len(free)), device='cuda')
        r = torch.stack([j // (shape[1] * shape[2]), (j // shape[2]) % shape[1], j % shape[2]], 1)
        s, f = visibility_votes((r + lo.cuda()).float() * VOX + VOX / 2, tup(views), half=VOX / 2)
        free[j] = (f >= 3) & (s == 0) & ~occupied_lidar[j]
    out = dict(chunks=list(chunks), static=tok, static_stats=stats, free_lo=lo, free_shape=shape,
               free=torch.from_numpy(np.packbits(free.cpu().numpy())), objects={}, object_stats={}, sizes=sizes)
    for i, parts in objects.items():
        posed = object_frame_views(sc, i, views)
        glo, gshape = object_grid(sizes[i])
        posed_by = {}
        for v, R, c in posed:
            posed_by.setdefault(v['gid'], []).append((v, R, c))

        def own_obj(X, gid):
            s = torch.zeros(len(X), dtype=torch.int16, device='cuda')
            f = torch.zeros_like(s)
            for g, vs in posed_by.items():
                m = gid == g
                if m.any():
                    s[m], f[m] = object_votes(X[m], vs)
            return s, f

        parts = [{**p, **{n: p[n][in_grid(torch.floor(p['X'] / VOX).long(), glo, gshape)] for n in ['X', 'dir', 'z', 'vv', 'uu']}} for p in parts]
        parts = [p for p in parts if len(p['X'])]
        if not parts:
            continue
        masks, st, winners = select(parts, lambda X: object_votes(X, posed), own_obj)
        if not len(winners['idx']):
            continue
        t = encode_selected(g0, parts, masks, winners, mu, V)
        s, f = object_votes(grid_centres(glo, gshape), posed, half=VOX / 2)
        t['free'] = ((f >= 3) & (s == 0)).reshape(*gshape.tolist()).cpu()
        t['grid_lo'], t['grid_shape'] = glo, gshape
        out['objects'][i] = t
        out['object_stats'][i] = st
    return out


def static_labels(teacher, lo, shape):
    """-> occupancy label [N] (1 occupied, 0 free, -1 unknown) and (code, offset) of occupied voxels over the grid."""
    N = int(shape.prod())
    centres = torch.floor(grid_centres(lo, shape) / VOX).long()
    flo, fshape = teacher['free_lo'].cuda(), teacher['free_shape'].cuda()
    r = centres - flo
    inside = ((r >= 0) & (r < fshape)).all(1)
    free = teacher['free_gpu']
    label = torch.full((N,), -1, dtype=torch.int8, device='cuda')
    j = (r[:, 0] * fshape[1] + r[:, 1]) * fshape[2] + r[:, 2]
    label[inside] = torch.where(free[j[inside]], 0, -1).to(torch.int8)
    return fill_tokens(label, teacher['static'], lo, shape)


def object_labels(t, lo, shape):
    assert bool((t['grid_lo'] == lo.cpu()).all() and (t['grid_shape'] == shape.cpu()).all()), 'object grid mismatch'
    label = torch.where(t['free'].cuda().reshape(-1), 0, -1).to(torch.int8)
    return fill_tokens(label, t, lo, shape)


def fill_tokens(label, tok, lo, shape):
    y = torch.zeros(len(label), K_PCA + 3, device='cuda')
    idx = tok['idx'].cuda().long()
    inside = in_grid(idx, lo, shape)
    j = flat_key(idx[inside], lo, shape)
    label[j] = 1
    y[j, :3] = tok['off'].cuda()[inside] / VOX
    y[j, 3:] = tok['code'].cuda()[inside]
    return label, y


def load_teacher(path):
    t = torch.load(path)
    n = int(t['free_shape'].prod())
    t['free_gpu'] = torch.from_numpy(np.unpackbits(t['free'].numpy(), count=n).astype(bool)).cuda()
    return t
