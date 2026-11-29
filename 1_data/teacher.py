"""Task 6: scene-level multi-view teacher {static GSF, canonical vehicle GSFs, trajectories} from all cached chunks
(front and rear camera groups were encoded SEPARATELY per chunk by DGGT; nothing here is one joint pass).
The same function restricted to one chunk gives the per-chunk multi-view teacher used for comparison.

Candidates are grouped per voxel by their source (chunk, camera group); d_src = mean camera depth of the candidate's
points. Every OTHER group votes with its views (vehicles: moved to each view's object pose): a view supports the
surface if its depth agrees (any distance); it supports free space only if it sees through the point at a depth
<= 1.25 d_src. A group supports free if its eligible see-through views outnumber its surface views, and supports the
surface if it has surface views at least as many. With n_free / n_surf = supporting groups (own group counts in n_surf):
  deleted    n_free >= 2 and n_free >= 2 n_surf
  ambiguous  otherwise n_free >= 2 and n_free >= n_surf          (voxel unknown)
  low        otherwise n_free >= 1                               confidence 0.25
  high       n_free == 0                                         confidence 1.0
Per voxel the best remaining candidate (high first, then n_surf - n_free, depth in 5 m bins nearer, point count) is
kept - points of different groups are never averaged - and encoded (static: frozen G0, spatially tiled; vehicles: the
frozen Object Encoder).
Labels: occupied = teacher token (weight = its confidence); free = voxel centre seen through by >= 3 views, never on a
surface, (static) no LiDAR map point, and NO candidate of any kind in the voxel (a deleted candidate never turns into
free); everything else unknown. LiDAR is used here only (supervision), never as a student input."""
from evidence import *

GROUPS_MV = ['front', 'back']
LOW_CONF = 0.25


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


def select(parts, group_votes):
    """parts (CPU) -> per part a bool mask of the points whose (voxel, group) candidate wins its voxel, + statistics, the
    winning candidates {idx, conf, ncons, nviol, gid} and all candidate voxels.
    group_votes: {group id: function(X, veto_max) -> (surface views, eligible see-through views)}."""
    X = torch.cat([p['X'] for p in parts]).cuda()
    z = torch.cat([p['z'] for p in parts]).cuda()
    gid = torch.cat([torch.full((len(p['X']),), p['gid']) for p in parts]).cuda()
    idx = torch.floor(X / VOX).long()
    uniq, cid = torch.unique(torch.cat([idx, gid[:, None]], 1), dim=0, return_inverse=True)
    n = len(uniq)
    cnt = torch.bincount(cid, minlength=n).float()
    mean = torch.zeros(n, 3, device='cuda').index_add_(0, cid, X) / cnt[:, None]
    dist = torch.zeros(n, device='cuda').index_add_(0, cid, z) / cnt
    n_surf = torch.ones(n, dtype=torch.int16, device='cuda')
    n_free = torch.zeros(n, dtype=torch.int16, device='cuda')
    for g, votes in group_votes.items():
        m = uniq[:, 3] != g
        if m.any():
            s, f = votes(mean[m], VETO * dist[m])
            n_free[m] += ((f >= 1) & (f > s)).short()
            n_surf[m] += ((s >= 1) & (s >= f)).short()
    deleted = (n_free >= 2) & (n_free >= 2 * n_surf)
    ambiguous = ~deleted & (n_free >= 2) & (n_free >= n_surf)
    high = n_free == 0
    vox, vid = torch.unique(uniq[:, :3], dim=0, return_inverse=True)
    keep = torch.nonzero(~deleted & ~ambiguous)[:, 0]
    win = keep[best_per_voxel(vid[keep], [(high[keep].int(), True), ((n_surf - n_free)[keep], True), (torch.floor(dist[keep] / 5), False), (cnt[keep], True)])]
    chosen = torch.zeros(n, dtype=torch.bool, device='cuda')
    chosen[win] = True
    point_ok = chosen[cid].cpu()
    masks, a = [], 0
    for p in parts:
        masks.append(point_ok[a:a + len(p['X'])])
        a += len(p['X'])
    stats = dict(candidates=n, deleted=int(deleted.sum()), ambiguous=int(ambiguous.sum()), low=int((~deleted & ~ambiguous & ~high).sum()), high=int(high.sum()),
                 voxels=len(vox), voxels_occupied=len(win), occupied_low_confidence=int((~high[win]).sum()))
    winners = dict(idx=uniq[win, :3], conf=torch.where(high[win], 1.0, LOW_CONF), ncons=n_surf[win], nviol=n_free[win], gid=uniq[win, 3])
    return masks, stats, winners, vox


def encode_selected(encode, parts, masks, winners, mu, V):
    sel = []
    for p, m in zip(parts, masks):
        if m.any():
            q = {n: p[n][m].cuda() for n in ['X', 'dir', 'z', 'vv', 'uu']}
            q.update(dino=p['dino'], attn=p['attn'], avg=dict(dist=q['z']))
            sel.append(q)
    e = encode(sel)
    code, off = codes(e['z'], e['anchor'], e['idx'], mu, V)
    pos = lookup(winners['idx'], e['idx'])
    assert bool((pos >= 0).all()), 'every encoded voxel has exactly one winning candidate'
    return dict(idx=e['idx'].int().cpu(), code=code.cpu(), off=off.cpu(), anchor=e['anchor'].cpu(), count=e['count'].cpu(),
                dist=e['avg']['dist'].cpu(), conf=winners['conf'][pos].cpu(), ncons=winners['ncons'][pos].cpu(), nviol=winners['nviol'][pos].cpu(),
                gid=winners['gid'][pos].cpu())


def lookup(table_idx, query_idx):
    """position of every query voxel in table_idx (-1 if absent)."""
    lo = torch.minimum(table_idx.min(0).values, query_idx.min(0).values)
    shape = torch.maximum(table_idx.max(0).values, query_idx.max(0).values) - lo + 1
    a, b = flat_key(table_idx, lo, shape), flat_key(query_idx, lo, shape)
    order = torch.argsort(a)
    pos = torch.searchsorted(a[order], b).clamp(max=len(a) - 1)
    return torch.where(a[order][pos] == b, order[pos], torch.full_like(pos, -1))


def mark(idx, lo, shape):
    """bool volume [prod(shape)] of the voxels idx lying inside it."""
    out = torch.zeros(int(shape.prod()), dtype=torch.bool, device='cuda')
    idx = idx[in_grid(idx, lo, shape)]
    out[flat_key(idx, lo, shape)] = True
    return out


def by_group(views):
    out = {}
    for v in views:
        out.setdefault(v['gid'], []).append(v)
    return out


@torch.no_grad()
def build_teacher(sc, what, encoder, mu, V, chunks):
    """what = 'static' (encoder: frozen G0) or 'object' (encoder: the vehicle ObjectModel)."""
    sizes, views, static, objects = collect(sc, chunks)
    tup = lambda vs: [(v['w2c'], v['K'], v['depth'], v['valid']) for v in vs]
    if what == 'static':
        votes = {g: (lambda X, d, vs=tup(vs): visibility_votes(X, vs, veto_max=d)) for g, vs in by_group(views).items()}
        masks, stats, winners, candidates = select(static, votes)
        tok = encode_selected(lambda p: encode_points(encoder, p), static, masks, winners, mu, V)
        # free-space volume over the token extent
        lo = tok['idx'].min(0).values.long() - torch.tensor([16, 16, 8])
        shape = tok['idx'].max(0).values.long() + torch.tensor([17, 17, 9]) - lo
        cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
        w = torch.from_numpy(sc.w2s).float().cuda()
        cloud = (cloud + torch.from_numpy(sc.origin).float().cuda()) @ w[:3, :3].T + w[:3, 3]
        blocked = mark(torch.floor(cloud / VOX).long(), lo.cuda(), shape.cuda()) | mark(candidates, lo.cuda(), shape.cuda())
        free = torch.zeros_like(blocked)
        step = 2_000_000
        for a in range(0, len(free), step):
            j = torch.arange(a, min(a + step, len(free)), device='cuda')
            r = torch.stack([j // (shape[1] * shape[2]), (j // shape[2]) % shape[1], j % shape[2]], 1)
            s, f = visibility_votes((r + lo.cuda()).float() * VOX + VOX / 2, tup(views), half=VOX / 2)
            free[j] = (f >= 3) & (s == 0) & ~blocked[j]
        return dict(chunks=list(chunks), static=tok, static_stats=stats, free_lo=lo, free_shape=shape,
                    free=torch.from_numpy(np.packbits(free.cpu().numpy())), sizes=sizes)
    out = dict(chunks=list(chunks), objects={}, object_stats={}, sizes=sizes, repr=OBJ_TAG)
    for i, parts in objects.items():
        posed = object_frame_views(sc, i, views)
        glo, gshape = object_grid(sizes[i])
        posed_by = {}
        for v, R, c in posed:
            posed_by.setdefault(v['gid'], []).append((v, R, c))
        parts = [{**p, **{n: p[n][in_grid(torch.floor(p['X'] / VOX).long(), glo, gshape)] for n in ['X', 'dir', 'z', 'vv', 'uu']}} for p in parts]
        parts = [p for p in parts if len(p['X'])]
        if not parts:
            continue
        votes = {g: (lambda X, d, vs=vs: object_votes(X, vs, veto_max=d)) for g, vs in posed_by.items()}
        masks, st, winners, candidates = select(parts, votes)
        out['object_stats'][i] = st
        if not len(winners['idx']):
            continue
        t = encode_selected(lambda p: encode_object(encoder, p), parts, masks, winners, mu, V)
        s, f = object_votes(grid_centres(glo, gshape), posed, half=VOX / 2)
        free = (f >= 3) & (s == 0) & ~mark(candidates, glo.cuda(), gshape.cuda())
        t['free'] = free.reshape(*gshape.tolist()).cpu()
        t['grid_lo'], t['grid_shape'] = glo, gshape
        out['objects'][i] = t
    return out


def static_labels(teacher, lo, shape):
    """-> label [N] (1 occupied, 0 free, -1 unknown), variables (offset / voxel, code) of occupied voxels, loss weight."""
    N = int(shape.prod())
    centres = torch.floor(grid_centres(lo, shape) / VOX).long()
    flo, fshape = teacher['free_lo'].cuda(), teacher['free_shape'].cuda()
    r = centres - flo
    inside = ((r >= 0) & (r < fshape)).all(1)
    bits = teacher['free_bits']                        # packed (np.packbits, big endian): one bit per voxel on the GPU
    label = torch.full((N,), -1, dtype=torch.int8, device='cuda')
    j = ((r[:, 0] * fshape[1] + r[:, 1]) * fshape[2] + r[:, 2])[inside]
    free = ((bits[j >> 3] >> (7 - (j & 7)).to(torch.uint8)) & 1).bool()
    label[inside] = torch.where(free, 0, -1).to(torch.int8)
    return fill_tokens(label, teacher['static'], lo, shape)


def object_labels(t, lo, shape):
    assert bool((t['grid_lo'] == lo.cpu()).all() and (t['grid_shape'] == shape.cpu()).all()), 'object grid mismatch'
    label = torch.where(t['free'].cuda().reshape(-1), 0, -1).to(torch.int8)
    return fill_tokens(label, t, lo, shape)


def fill_tokens(label, tok, lo, shape):
    y = torch.zeros(len(label), K_PCA + 3, device='cuda')
    weight = torch.ones(len(label), device='cuda')
    idx = tok['idx'].cuda().long()
    inside = in_grid(idx, lo, shape)
    j = flat_key(idx[inside], lo, shape)
    label[j] = 1
    y[j, :3] = tok['off'].cuda()[inside] / VOX
    y[j, 3:] = tok['code'].cuda()[inside]
    weight[j] = tok['conf'].cuda()[inside]
    return label, y, weight


def teacher_files(scene, scope='global'):
    return f'{CACHE}/teacher_v2/{scene}_{scope}.pt', f'{CACHE}/teacher_obj_{OBJ_TAG}/{scene}_{scope}.pt'


def load_teacher(scene, scope='global'):
    static, objects = teacher_files(scene, scope)
    t, o = torch.load(static), torch.load(objects)
    assert o['repr'] == OBJ_TAG and o['chunks'] == t['chunks'], 'vehicle teacher of another representation'
    t.update(objects=o['objects'], object_stats=o['object_stats'])
    t['free_bits'] = t['free'].cuda()
    return t
