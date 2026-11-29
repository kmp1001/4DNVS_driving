"""Compact-bottleneck capacity test on ONE chunk (nus_0092 chunk 2; F3, stride 4, ego geometry, fixed Gaussian scale).
usage: compact.py B0|B1|B2|B3|B4 [--steps N] -> stage5/results/<run>/

B0  Stage-4 model unchanged: ~36.8k fine tokens (128-d) -> 16 Gaussians each.
B1  FPS 8000 coarse anchors, B2 FPS 4000, B3 FPS 2000 (farthest point sampling on the fine anchors, start = fine token 0)
B4  fixed grid: occupied 1.5 m cells of the scene frame (dataset world - scene origin); anchor = CELL CENTRE,
    identified by its integer index.

Encoder  = Stage-4 fine encoder (point streams -> 0.25 m voxel mean -> 2 local attention layers) -> each fine token
           joins its coarse anchor (nearest FPS anchor / containing cell) -> cross-attention (query = member mean, 4
           heads, relative position in bias and added to the values) -> FFN -> 2 coarse local attention layers
           (K=16, radius = 4 x median nearest-coarse-anchor distance).
Bottleneck = z [M,128] + coarse anchor xyz [M,3]. NOTHING ELSE reaches the decoder: Decoder.forward(z, anchor_xyz).
Decoder  C = 36000 children split over the M anchors (floor((i+1)C/M) - floor(iC/M) each); child = MLP(z, child-index
           embedding) -> 128-d feature and position = anchor + r_i tanh(), r_i = distance to the 8th nearest coarse
           anchor; 1 local attention layer among the predicted children (K=16, radius 1.0 m); the Stage-4 Gaussian MLP,
           16 Gaussians per child -> 576000 Gaussians, position = child + 0.25 tanh, scale 0.25 sigmoid.
Training = Stage 4 (L1 + 0.05 LPIPS + 0.1 depth, AdamW 1e-3, 4 of 8 keyframes, seed 0), 6000 steps; full evaluation and
checkpoint at 1000/2000/3000/4500/6000. No Chamfer or any other geometry supervision.

METRICS: regions are subsets of static_eval. PSNR, gradient error, coverage and depth use ONLY the pixels of the region
of the raw render. SSIM / LPIPS maps need a full image: they are computed after replacing pixels outside static_eval by
ground truth and then averaged over the region pixels only.
"""
import argparse, json, os, sys, time
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage4/scripts')
from ae import *

S5 = f'{W}/stage5'
C_CHILD, U_MAX, GRID, CHILD_RADIUS = 36000, 18, 1.5, 1.0
CKPTS = [1000, 2000, 3000, 4500, 6000]
RUNS = {'B0': None, 'B1': ('fps', 8000), 'B2': ('fps', 4000), 'B3': ('fps', 2000), 'B4': ('grid', GRID)}


def knn(a, b, k, chunk=4000, extra=16):
    """for every row of a the k nearest rows of b -> (distance, index), ascending. k + extra candidates from the
    matrix-product squared distance (coordinates centred), then exact distances of the candidates (brute-force
    torch.cdist is 40x slower; same neighbour sets in scripts/bench_knn.py)."""
    o = b.mean(0)
    a, b = a - o, b - o
    bb = (b * b).sum(1)
    d, j = [], []
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk]
        cand = ((x * x).sum(1, keepdim=True) + bb - 2 * x @ b.T).topk(min(k + extra, len(b)), largest=False).indices
        e, i = (b[cand] - x[:, None]).norm(dim=-1).topk(k, largest=False)
        d.append(e); j.append(cand.gather(1, i))
    return torch.cat(d), torch.cat(j)


def fps(x, m):
    idx = torch.zeros(m, dtype=torch.long, device=x.device)
    dist = torch.full((len(x),), float('inf'), device=x.device)
    far = torch.zeros((), dtype=torch.long, device=x.device)
    for i in range(m):
        idx[i] = far
        dist = torch.minimum(dist, ((x - x[far]) ** 2).sum(1))
        far = dist.argmax()
    return idx


def coarse_set(fine_anchor, T0, kind, par):
    """coarse anchors (chunk frame), member id of every fine token, and (grid) the integer cell index."""
    if kind == 'fps':
        a = fine_anchor[fps(fine_anchor, par)]
        cid = knn(fine_anchor, a, 1)[1][:, 0]
        assert int(torch.bincount(cid, minlength=par).min()) > 0
        return a, cid, None
    world = fine_anchor @ T0[:3, :3].T + T0[:3, 3]
    cell, cid = torch.unique(torch.floor(world / par).long(), dim=0, return_inverse=True)
    centre = (cell.float() + 0.5) * par
    return to_chunk(centre, T0), cid, cell


def neighbourhood(pos, radius):
    d, nb = knn(pos, pos, K_NB)
    valid = (d <= radius) | (nb == torch.arange(len(pos), device=pos.device)[:, None])
    rel = (pos[nb] - pos[:, None]) / radius
    rel = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1) * valid[..., None]
    return nb, valid, rel


class Down(nn.Module):
    """fine tokens -> coarse latent."""
    def __init__(self, D=128, heads=4):
        super().__init__()
        self.h = heads
        self.nk, self.nq = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.kv, self.o = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)
        self.bias, self.pos = mlp(4, 32, heads), mlp(4, 64, D)
        self.n2, self.ff = nn.LayerNorm(D), mlp(D, 4 * D, D)
        self.attn = nn.ModuleList([LocalAttention(), LocalAttention()])

    def forward(self, x, fine_anchor, c):
        M, cid, D, H = len(c['anchor']), c['cid'], x.shape[1], self.h
        cnt = torch.bincount(cid, minlength=M).float()
        mean = torch.zeros(M, D, device='cuda').index_add_(0, cid, x) / cnt[:, None]
        rel = (fine_anchor - c['anchor'][cid]) / c['spacing']
        rel = torch.cat([rel, rel.norm(dim=1, keepdim=True)], 1)
        k, v = self.kv(self.nk(x)).chunk(2, 1)
        v = v + self.pos(rel)
        q = self.q(self.nq(mean))[cid]
        s = (q.reshape(-1, H, D // H) * k.reshape(-1, H, D // H)).sum(-1) / (D // H) ** 0.5 + self.bias(rel)     # [N,H]
        mx = torch.full((M, H), -float('inf'), device='cuda').scatter_reduce(0, cid[:, None].expand(-1, H), s, 'amax')
        e = (s - mx[cid]).exp()
        w = e / torch.zeros(M, H, device='cuda').index_add_(0, cid, e)[cid]
        out = torch.zeros(M, H, D // H, device='cuda').index_add_(0, cid, w[..., None] * v.reshape(-1, H, D // H))
        z = mean + self.o(out.reshape(M, D))
        z = z + self.ff(self.n2(z))
        for layer in self.attn:
            z = layer(z, c['nb'], c['valid'], c['rel'])
        return z


class Decoder(nn.Module):
    """input: bottleneck latent z [M,128] and coarse anchor coordinates [M,3]. No other input."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.emb = nn.Embedding(U_MAX, 32)
        self.off_bias = nn.Parameter(0.5 * torch.randn(U_MAX, 3))
        self.child = mlp(160, 256, 256, 131)
        self.attn = LocalAttention()
        self.gauss = mlp(128, 256, 256, N_GS * 14)
        with torch.no_grad():
            last = self.gauss[-1]
            last.weight *= 0.1; last.bias.zero_()
            last.bias.reshape(N_GS, 14)[:, :3] = 0.5 * torch.randn(N_GS, 3)

    @staticmethod
    def allocation(M):
        i = torch.arange(M + 1, device='cuda')
        edge = (i * C_CHILD) // M
        u = edge[1:] - edge[:-1]
        parent = torch.repeat_interleave(torch.arange(M, device='cuda'), u)
        k = torch.arange(C_CHILD, device='cuda') - edge[:-1][parent]
        return parent, k

    def upsample(self, z, anchor):
        parent, k = self.allocation(len(z))
        assert int(k.max()) < U_MAX
        r = knn(anchor, anchor, 9)[0][:, 8]
        out = self.child(torch.cat([self.norm(z)[parent], self.emb(k)], 1))
        pos = anchor[parent] + r[parent, None] * torch.tanh(out[:, 128:] + self.off_bias[k])
        nb, valid, _ = neighbourhood(pos.detach(), CHILD_RADIUS)
        rel = (pos[nb] - pos[:, None]) / CHILD_RADIUS
        rel = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1) * valid[..., None]
        return self.attn(out[:, :128], nb, valid, rel), pos, dict(parent=parent, r=r, nb=nb, valid=valid)

    def gaussians(self, feat, pos):
        return gaussian_params(self.gauss(feat).reshape(len(pos), N_GS, 14), pos)

    def forward(self, z, anchor):
        feat, pos, info = self.upsample(z, anchor)
        return self.gaussians(feat, pos), pos, info


def gaussian_params(p, pos):
    means = pos[:, None] + VOXEL * torch.tanh(p[..., :3])
    scl = VOXEL * torch.sigmoid(p[..., 7:10] + float(np.log(0.2 / 0.8)))
    quat = F.normalize(p[..., 10:14] + torch.tensor([1., 0, 0, 0], device='cuda'), dim=-1)
    return [means.reshape(-1, 3), torch.sigmoid(p[..., 3:6]).reshape(-1, 3), torch.sigmoid(p[..., 6] - 2).reshape(-1),
            scl.reshape(-1, 3), quat.reshape(-1, 4)]


class Model(nn.Module):
    def __init__(self, run):
        super().__init__()
        self.fine = AE('F3')
        self.compact = RUNS[run] is not None
        if self.compact:
            del self.fine.dec
            self.down, self.decoder = Down(), Decoder()

    def encode_fine(self, d):
        f = self.fine
        a = d['attn']
        h = f.appearance(d) + f.geo(d['geo']) + f.att(torch.cat([F.layer_norm(a[:, :1024], (1024,)), F.layer_norm(a[:, 1024:], (1024,))], 1))
        h = f.fuse(h)
        x = torch.zeros(len(d['cnt']), 128, device='cuda').index_add_(0, d['vid'], h) / d['cnt'][:, None]
        for layer in f.attn:
            x = layer(x, d['nb'], d['valid'], d['rel'])
        return x

    def forward(self, d, c):
        x = self.encode_fine(d)
        if not self.compact:
            return gaussian_params(self.fine.dec(x).reshape(len(x), N_GS, 14), d['anchor']), None, None
        z = self.down(x, d['anchor'], c)
        return self.decoder(z, c['anchor'])


def prepare_all():
    d, views, base, stats = prepare(4, 'ego', 'F3')
    sc = NusFull(SCENE)
    cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
    for v in views:
        h, w = v['gt'].shape[1:]
        v['zmap'] = map_depth(cloud, v['w2c_global'], v['K'], h, w)
        v['sweep'] = sc.lidar_depth(v['t'], v['c']).cuda() if v['t'] < 500 else None
    v0 = views[0]
    T0 = (torch.linalg.inv(v0['w2c_global'].double()) @ v0['w2c'].double()).float()
    cams = torch.stack([torch.linalg.inv(v['w2c'].double())[:3, 3].float() for v in views if v['split'] == 'train'])
    return d, views, base, stats, T0, cams


def region_metrics(M, img, alpha, depth, v, regions):
    """see METRICS in the module docstring. img [3,h,w] raw render."""
    comp = torch.where(v['mask'][None], img, v['gt'])
    out = M.masked(comp, v['gt'], regions, alpha)
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device='cuda') / 8
    k = torch.stack([k, k.T])[:, None]
    ge = (F.conv2d(comp.mean(0)[None, None], k, padding=1) - F.conv2d(v['gt'].mean(0)[None, None], k, padding=1)).abs().mean(1)[0]
    for n, rec in out.items():
        m = regions[n]
        rec['grad'] = float(ge[m].mean())
        cov = m & (alpha >= 0.5)
        for key, ref in [('depth_map_absrel', v['zmap']), ('depth_sweep_absrel', v['sweep'])]:
            if ref is None:
                continue
            ok = cov & torch.isfinite(ref) & (ref > 0) & (ref < 80)
            if ok.sum() >= 50:
                rec[key] = float(((depth[ok] - ref[ok]).abs() / ref[ok]).mean())
    return out


@torch.no_grad()
def evaluate_all(M, g, views, key, keep=False):
    rows, renders = [], []
    for v in views:
        h, w = v['gt'].shape[1:]
        img, depth, alpha = render(g, v[key][None], v['K'][None], h, w)
        img, depth, alpha = img[0].clamp(0, 1), depth[0], alpha[0]
        rows.append(dict(split=v['split'], frame=v['t'], cam=v['c'], regions=region_metrics(M, img, alpha, depth, v, v['regions'])))
        if keep:
            renders.append(dict(img=(img * 255).round().byte().cpu(), cov=(alpha >= 0.5).cpu(), depth=depth.half().cpu()))
    return rows, renders


def node_bins(pos, cams):
    """distance of every node to the nearest input camera centre, binned like the depth bins."""
    d = torch.cdist(pos, cams).amin(1)
    return {n: (d >= lo) & (d < hi) for n, (lo, hi) in zip(BIN_NAME, DBINS)}


@torch.no_grad()
def spatial_stats(g, pos, info, c, d, cams):
    out = {}
    fine = d['anchor']
    nodes = {'fine': (fine, d['valid'])} if pos is None else {'coarse': (c['anchor'], c['valid']), 'children': (pos, info['valid'])}
    for name, (p, valid) in nodes.items():
        eff = valid.sum(1) - 1
        out[name] = [dict(bin=n, count=int(m.sum()), neighbours_mean=float(eff[m].float().mean()), isolated_frac=float((eff[m] == 0).float().mean()))
                     for n, m in node_bins(p, cams).items() if m.any()]
    op = g[2]
    out['gaussians'] = [dict(bin=n, count=int(m.sum()), opacity_above_0p05=float((op[m] > 0.05).float().mean()))
                        for n, m in node_bins(g[0], cams).items() if m.any()]
    out['gaussians_total'] = len(op)
    out['occupied_0p25_voxels_gaussians_opaque'] = len(torch.unique(torch.floor(g[0][op > 0.05] / 0.25).long(), dim=0))
    if pos is not None:
        par, r = info['parent'], info['r']
        rel = (pos - c['anchor'][par]).norm(dim=1) / r[par]
        q = torch.tensor([.1, .5, .9], device='cuda')
        sib = info['nb'][:, 1:]
        dist = (pos[sib] - pos[:, None]).norm(dim=-1)
        dist = torch.where(par[sib] == par[:, None], dist, torch.full_like(dist, float('inf'))).amin(1)    # nearest sibling among the KNN
        to_fine = knn(pos, fine, 1)[0][:, 0]
        from_fine = knn(fine, pos, 1)[0][:, 0]
        out['children_geometry'] = dict(
            count=len(pos), radius_r_quantiles=torch.quantile(r, q).tolist(), offset_over_r_quantiles=torch.quantile(rel, q).tolist(),
            nearest_sibling_below_0p05=float((dist < 0.05).float().mean()), nearest_sibling_below_0p25=float((dist < 0.25).float().mean()),
            occupied_0p25_voxels=len(torch.unique(torch.floor(pos / 0.25).long(), dim=0)),
            # diagnostics only (fine anchors are never a training target or a decoder input)
            fine_anchor_with_child_within_0p25=float((from_fine < 0.25).float().mean()),
            fine_anchor_with_child_within_0p5=float((from_fine < 0.5).float().mean()),
            children_within_0p5_of_a_fine_anchor=float((to_fine < 0.5).float().mean()))
    return out


@torch.no_grad()
def stage_costs(model, d, c, views, reps=20):
    """forward-only time (median of reps) and peak allocated memory of every stage; render = 4 training views."""
    train = [v for v in views if v['split'] == 'train'][:4]
    H, Wd = train[0]['gt'].shape[1:]
    w2c, K = torch.stack([v['w2c'] for v in train]), torch.stack([v['K'] for v in train])
    out, state = {}, {}

    def run(name, fn):
        ts = []
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
        for _ in range(reps):
            torch.cuda.synchronize(); t = time.time()
            state[name] = fn()
            torch.cuda.synchronize(); ts.append(time.time() - t)
        out[name] = dict(ms=1000 * float(np.median(ts)), peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                         extra_gb=(torch.cuda.max_memory_allocated() - before) / 2**30)

    run('encoder', lambda: model.encode_fine(d))
    if model.compact:
        dec = model.decoder
        run('downsampling', lambda: model.down(state['encoder'], d['anchor'], c))
        run('upsampling', lambda: dec.upsample(state['downsampling'], c['anchor']))
        run('decoder', lambda: dec.gaussians(*state['upsampling'][:2]))
    else:
        run('decoder', lambda: gaussian_params(model.fine.dec(state['encoder']).reshape(-1, N_GS, 14), d['anchor']))
    run('rendering', lambda: render(state['decoder'], w2c, K, H, Wd))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run', choices=list(RUNS)); ap.add_argument('--steps', type=int, default=6000)
    A = ap.parse_args()
    OUT = f'{S5}/results/{A.run}' + ('' if A.steps == 6000 else f'_steps{A.steps}')
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    t0 = time.time()
    d, views, base, stats, T0, cams = prepare_all()
    c, storage = None, {}
    N = len(d['cnt'])
    if RUNS[A.run] is None:
        storage = dict(tokens=N, latent_floats=N * 128, anchor_bytes=N * 12, latent_bytes_fp32=N * 512, total_bytes_fp32=N * 524 + 64,
                       total_bytes_fp16=N * 268 + 64, note='latent + anchor xyz (fp32 even when the latent is fp16) + 4x4 chunk transform')
    else:
        kind, par = RUNS[A.run]
        torch.cuda.synchronize(); t = time.time()
        anchor, cid, cell = coarse_set(d['anchor'], T0, kind, par)
        torch.cuda.synchronize(); stats['coarse_anchor_ms'] = 1000 * (time.time() - t)
        M = len(anchor)
        spacing = float(knn(anchor, anchor, 2)[0][:, 1].median())
        nb, valid, rel = neighbourhood(anchor, 4 * spacing)
        c = dict(anchor=anchor, cid=cid, spacing=spacing, nb=nb, valid=valid, rel=rel)
        per = torch.bincount(cid, minlength=M).float()
        ab = 6 if kind == 'grid' else 12                     # int16 x 3 cell index, or fp32 xyz
        storage = dict(tokens=M, latent_floats=M * 128, anchor_bytes=M * ab, latent_bytes_fp32=M * 512, total_bytes_fp32=M * (512 + ab) + 64,
                       total_bytes_fp16=M * (256 + ab) + 64, note='latent + anchor (grid: int16 cell index; FPS: fp32 xyz) + 4x4 chunk transform; '
                       'child counts, radii and neighbourhoods are recomputed from these')
        stats.update(coarse=M, spacing_m=spacing, fine_per_coarse_quantiles=torch.quantile(per, torch.tensor([.5, .9, .99, 1.], device='cuda')).tolist(),
                     coarse_neighbours_mean=float((valid.sum(1) - 1).float().mean()))
        if cell is not None:
            assert int(cell.abs().max()) < 32767
    torch.manual_seed(0)
    model = Model(A.run).cuda()
    M_ = Metrics()
    stats['params'] = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    stats['params_total'] = sum(p.numel() for p in model.parameters())
    stats['storage'] = storage
    stats['prepare_s'] = time.time() - t0
    train = [v for v in views if v['split'] == 'train']
    H, Wd = train[0]['gt'].shape[1:]
    print(json.dumps({k: stats[k] for k in ['tokens', 'params_total', 'storage'] + (['coarse', 'spacing_m', 'coarse_anchor_ms'] if c else [])}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    log = open(f'{OUT}/log.jsonl', 'w')
    torch.cuda.empty_cache()
    step_times, peak = [], 0.0
    t_train, t_eval = time.time(), 0.0
    ckpts = [s for s in CKPTS if s <= A.steps] or [A.steps]
    for step in range(1, A.steps + 1):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = time.time()
        ids = torch.randperm(8, generator=gen)[:4].tolist()
        g, _, _ = model(d, c)
        img, depth, alpha = render(g, torch.stack([train[i]['w2c'] for i in ids]), torch.stack([train[i]['K'] for i in ids]), H, Wd)
        gt = torch.stack([train[i]['gt'] for i in ids]); m = torch.stack([train[i]['mask'] for i in ids])
        lid = torch.stack([train[i]['lidar'] for i in ids])
        l1 = ((img - gt).abs().mean(1) * m).sum() / m.sum()
        comp = torch.where(m[:, None], img, gt)
        lpv = (M_.lp_map(comp * 2 - 1, gt * 2 - 1)[:, 0] * m).sum() / m.sum()
        dm = m & (lid > 0) & (lid < 80)
        dep = ((depth[dm] - lid[dm]).abs() / lid[dm]).mean()
        loss = l1 + 0.05 * lpv + 0.1 * dep
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); step_times.append(time.time() - ts)
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        rec = dict(step=step, loss=float(loss.detach()), l1=float(l1.detach()), lpips=float(lpv.detach()), depth=float(dep.detach()), t=step_times[-1])
        assert np.isfinite(rec['loss']), rec
        log.write(json.dumps(rec) + '\n'); log.flush()
        del g, img, depth, alpha, loss, l1, lpv, dep
        if step in ckpts:
            te = time.time()
            final = step == ckpts[-1]
            with torch.no_grad():
                g, pos, info = model(d, c)
                rows, renders = evaluate_all(M_, g, views, 'w2c', keep=final)
                sp = spatial_stats(g, pos, info, c, d, cams)
            json.dump(dict(step=step, rows=rows, spatial=sp, train_wall_s=te - t_train - t_eval), open(f'{OUT}/eval_{step}.json', 'w'))
            torch.save(model.state_dict(), f'{OUT}/model_{step}.pt')
            if final:
                torch.save(renders, f'{OUT}/renders.pt')
            for s_ in ['train', 'heldtime', 'heldcam']:
                x = [r['regions']['eval'] for r in rows if r['split'] == s_ and 'eval' in r['regions']]
                print(step, s_, {k: round(float(np.mean([a[k] for a in x])), 4) for k in ['psnr', 'ssim', 'lpips', 'coverage']}, flush=True)
            del g, pos, info
            torch.cuda.empty_cache()
            t_eval += time.time() - te
    stats['train_wall_s'] = time.time() - t_train - t_eval
    stats['step_s_median'] = float(np.median(step_times))
    stats['train_peak_gb'] = peak
    stats['stage_costs'] = stage_costs(model, d, c, views)
    stats['total_s'] = time.time() - t0
    stats['gpu'] = torch.cuda.get_device_name()
    json.dump(dict(args=vars(A), stats=stats), open(f'{OUT}/stats.json', 'w'))
    print(json.dumps(stats['stage_costs']), flush=True)
    print('done', stats['step_s_median'], stats['train_peak_gb'], flush=True)
