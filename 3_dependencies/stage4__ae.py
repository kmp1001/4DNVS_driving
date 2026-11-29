"""Single-chunk Spatial Gaussian Feature Autoencoder (smoke test: expressiveness only, one chunk of one scene).
usage: ae.py VARIANT STRIDE SCALE GEOM [--steps N]     VARIANT F0|F3|F7, STRIDE 4|7, SCALE fixed|adaptive, GEOM ego|lidar
-> stage4/results/<VARIANT>_s<STRIDE>_<SCALE>_<GEOM>/{log.jsonl, eval.json, model.pt, images/}

Data: nus_0092, chunk 2 (8 front keyframes, 2 Hz), Waymo DGGT checkpoint (frozen), real calibration + ego pose,
DGGT depth times the chunk scale (ego translation ratio, or LiDAR oracle). Everything in the camera frame of the
chunk's first keyframe.
Points: pixels (stride//2 :: stride) that DGGT marks non-sky with dynamic logit < 0.5.
Point inputs   F0 : exact pixel RGB + 14x14 RGB patch [u-7, u+6] (reflect padded)                       | geometry
               F3 : raw DINO-0 token of the containing patch + Fourier code of the offset | Frame-4,Global-11 | geometry
               F7 : F0 appearance                                                        | Frame-4,Global-11 | geometry
  appearance MLP in->1024->512->128 (same shape for all variants); attention features bilinearly sampled at the pixel,
  2048->512->128; geometry = (offset from voxel anchor / 0.25, view direction, log depth) 7->128->128; the streams are
  summed -> LayerNorm -> MLP 128->256->128.
Tokens: 0.25 m voxels, mean of the point embeddings; anchor = mean point. 2 x local attention (4 heads, K=16 nearest
anchors, neighbours beyond 1.0 m masked, relative-position bias from an MLP of (dx,dy,dz,dist)) -> 128-d GSF.
Decoder MLP 128->256->256->16x14: position = anchor + 0.25 tanh(), colour sigmoid, opacity sigmoid(x-2),
scale = 0.25 r sigmoid(x + logit 0.2) (init 0.05 r), rotation normalise(x + identity).
  r = 1 (fixed) or clamp(mean over the voxel's points of stride*z_src/f_src / 0.25, 1, 4) (adaptive).
Training: 3000 steps, AdamW lr 1e-3 (constant, weight decay 0.01), 4 of the 8 front keyframes per step (seed 0).
loss = L1 + 0.05 LPIPS(alex) + 0.1 mean |D - D_lidar| / D_lidar, all on static_eval pixels (non-sky, no moving
vehicle/person; oracle boxes + SegFormer, used for supervision and evaluation only); D = gsplat expected depth,
D_lidar = single keyframe sweep (< 80 m). No sky is composited; held-out frames and other cameras never enter the loss.
Evaluation: train (8 keyframes), heldtime (7 front sweeps between them), heldcam (5 other cameras x 8 keyframes);
pixels outside static_eval are replaced by ground truth before the metrics. Regions: eval, observed / unobserved by
the chunk (LiDAR-map visibility), unknown (no map depth), map-depth bins. Baseline 'dggt': the released static
Gaussians of the chunk under the same geometry, rendered the same way.
"""
import argparse, json, os, sys, time
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage3/scripts')
from s3t2_static import *          # NusFull, cached_chunk, chunk_scales, masks_of, map_depth, observed, s3 geometry
import torch.nn as nn
from torchvision.utils import save_image

S4 = f'{W}/stage4'
SCENE, CHUNK_ID, VOXEL, K_NB, RADIUS, N_GS = 'nus_0092', 2, 0.25, 16, 1.0, 16
DBINS = [(0, 10), (10, 26), (26, 50), (50, 1e9)]
BIN_NAME = ['d0-10', 'd10-26', 'd26-50', 'd50+']


def to_chunk(X, T0):
    return (X - T0[:3, 3]) @ T0[:3, :3]


def prepare(stride, geom, variant):
    sc = NusFull(SCENE)
    model = load_model('waymo')
    Ps = [cached_chunk(model, sc, 'waymo', k) for k in range(len(sc.chunks))]
    scales = chunk_scales(Ps, sc)
    s = scales[geom][CHUNK_ID]
    P, kfs = Ps[CHUNK_ID], sc.chunks[CHUNK_ID]
    G = encode(model, load_inputs(sc, kfs, [0])['images'])
    del model, Ps
    images = P['images'][0]
    N, _, H, Wd = images.shape
    gh, gw = H // 14, Wd // 14
    pm, gs = real_geometry(P, sc, np.full(N, s), sc.origin)
    T = sc.c2w[kfs[0], 0].copy(); T[:3, 3] -= sc.origin
    T0 = torch.from_numpy(T).float().cuda()
    ridge = torch.load(f'{W}/stage3/results/t1_ridge/waymo_weights.pt')['dino0']
    v, u = torch.meshgrid(torch.arange(stride // 2, H, stride, device='cuda'), torch.arange(stride // 2, Wd, stride, device='cuda'), indexing='ij')
    v, u = v.flatten(), u.flatten()
    du, dv = torch.meshgrid(torch.arange(14, device='cuda'), torch.arange(14, device='cuda'), indexing='xy')
    acc = {k: [] for k in ['X', 'z', 'fp', 'dir', 'rgb', 'patch', 'pid', 'off', 'attn', 'ridge_se', 'src_abs', 'view']}
    for i, t in enumerate(kfs):
        m = (P['bg'][0, i] & (P['dy'][0, i] < 0.5))[v, u]
        vv, uu = v[m], u[m]
        X = to_chunk(pm[0, i, vv, uu], T0)
        w2c_g, K = real_cam(sc, t, 0, sc.origin)
        center = to_chunk(torch.linalg.inv(w2c_g.double())[:3, 3].float(), T0)
        z = P['depth'][i, vv, uu] * s
        acc['X'].append(X); acc['z'].append(z); acc['dir'].append(F.normalize(X - center, dim=1))
        acc['fp'].append(stride * z / (K[0, 0] * K[1, 1]) ** 0.5)
        rgb = images[i][:, vv, uu].T
        acc['rgb'].append(rgb); acc['view'].append(torch.full((len(vv),), i, device='cuda'))
        pad = F.pad(images[i][None], (7, 6, 7, 6), mode='reflect')[0]
        acc['patch'].append(pad[:, vv[:, None, None] + dv, uu[:, None, None] + du].permute(1, 0, 2, 3).flatten(1))
        pid = (vv // 14) * gw + uu // 14
        acc['pid'].append(pid + i * gh * gw)
        acc['off'].append(torch.stack([(uu % 14 + 0.5) / 14, (vv % 14 + 0.5) / 14], 1))
        grid = torch.stack([(uu + 0.5) / Wd * 2 - 1, (vv + 0.5) / H * 2 - 1], 1)[None, None].float()
        acc['attn'].append(torch.cat([F.grid_sample(G[n][i].T.reshape(1, 1024, gh, gw), grid, mode='bilinear',
                                                    padding_mode='border', align_corners=False)[0, :, 0].T
                                      for n in ['frame4', 'glob11']], 1) if variant != 'F0' else torch.zeros(len(vv), 0, device='cuda'))
        # reference diagnostic: Stage-3 ridge decoder DINO-0 token -> 14x14x3, read at the point's pixel
        pred = G['dino0'][i][pid] @ ridge[0].cuda() + ridge[1].cuda()           # [P, 588] = [3, 14, 14] flattened
        col = pred.reshape(-1, 3, 196).gather(2, ((vv % 14) * 14 + uu % 14)[:, None, None].expand(-1, 3, 1))[..., 0]
        acc['ridge_se'].append(((col.clamp(0, 1) - rgb) ** 2).mean(1))
        d = sc.lidar_depth(t, 0).cuda()[vv, uu]                                 # geometry diagnostic at points with a return
        hit = (d > 0) & (d < 80)
        acc['src_abs'].append(((z - d).abs() / d)[hit])
    p = {k: torch.cat(a) for k, a in acc.items()}
    dino = G['dino0'].reshape(-1, 1024)
    del G
    key = torch.floor(p['X'] / VOXEL).long()
    _, vid = torch.unique(key, dim=0, return_inverse=True)
    n = int(vid.max()) + 1
    cnt = torch.bincount(vid, minlength=n).float()
    mean = lambda x: torch.zeros((n,) + x.shape[1:], device='cuda').index_add_(0, vid, x) / cnt.view((n,) + (1,) * (x.dim() - 1))
    anchor = mean(p['X'])
    ztok, fp = mean(p['z']), mean(p['fp'])
    ratio = (fp / VOXEL).clamp(1, 4)
    geo = torch.cat([(p['X'] - anchor[vid]) / VOXEL, p['dir'], p['z'].log()[:, None]], 1)
    nb, dist = [], []
    for a in range(0, n, 2048):
        d, j = torch.cdist(anchor[a:a + 2048], anchor, compute_mode='donot_use_mm_for_euclid_dist').topk(K_NB, largest=False)
        nb.append(j); dist.append(d)
    nb, dist = torch.cat(nb), torch.cat(dist)
    assert bool((nb[:, 0] == torch.arange(n, device='cuda')).all())
    valid = dist <= RADIUS
    rel = (anchor[nb] - anchor[:, None]) / RADIUS
    rel = torch.cat([rel, (dist / RADIUS)[..., None]], -1) * valid[..., None]
    eff = valid.sum(1) - 1
    nb_stats = []
    for name, (lo, hi) in zip(BIN_NAME, DBINS):
        m = (ztok >= lo) & (ztok < hi)
        if m.any():
            nb_stats.append(dict(bin=name, tokens=int(m.sum()), points_per_token=float(cnt[m].mean()), neighbours_mean=float(eff[m].float().mean()),
                                 neighbours_median=float(eff[m].float().median()), isolated_frac=float((eff[m] == 0).float().mean()),
                                 full_k_frac=float((eff[m] == K_NB - 1).float().mean()), footprint_ratio_median=float(ratio[m].median())))
    stats = dict(scale_used=s, scale_ego=scales['ego'][CHUNK_ID], scale_lidar=scales['lidar'][CHUNK_ID], points=len(vid), tokens=n,
                 gaussians=n * N_GS, neighbours=nb_stats, isolated_frac=float((eff == 0).float().mean()),
                 ridge_dino0_point_psnr=float(-10 * torch.log10(p['ridge_se'].mean())),
                 source_depth_absrel_median=float(p['src_abs'].median()), source_depth_absrel_mean=float(p['src_abs'].mean()))
    # ------------------------------------------------------------------------------------------- views
    cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
    in_frames = []
    for t in kfs:
        w2c, K = real_cam(sc, t, 0, sc.origin)
        in_frames.append((w2c, K, map_depth(cloud, w2c, K, H, Wd), masks_of(sc, t, 0)['moving']))
    targets = [('train', t, 0) for t in kfs] + [('heldtime', 500 + t, 0) for t in kfs[:-1] if t in sc.meta['sweeps']] + \
              [('heldcam', t, c) for t in kfs for c in range(1, 6)]
    views = []
    for split, t, c in targets:
        h, w = sc.net_size(c)
        w2c_g, K = real_cam(sc, t, c, sc.origin)
        mask = masks_of(sc, t, c)['static_eval']
        zmap = map_depth(cloud, w2c_g, K, h, w)
        known = mask & torch.isfinite(zmap)
        y, x = torch.nonzero(known, as_tuple=True)
        cam = torch.stack([(x + 0.5 - K[0, 2]) / K[0, 0], (y + 0.5 - K[1, 2]) / K[1, 1], torch.ones_like(x, dtype=torch.float32)], 1) * zmap[y, x][:, None]
        c2w = torch.linalg.inv(w2c_g.double()).float()
        seen = observed(cam @ c2w[:3, :3].T + c2w[:3, 3], in_frames)
        obs = torch.zeros_like(mask); obs[y[seen], x[seen]] = True
        regions = dict(eval=mask, observed=obs, unobserved=known & ~obs, unknown=mask & ~torch.isfinite(zmap))
        for name, (lo, hi) in zip(BIN_NAME, DBINS):
            regions[name] = known & (zmap >= lo) & (zmap < hi)
        views.append(dict(split=split, t=t, c=c, K=K, w2c=(w2c_g.double() @ T0.double()).float(), w2c_global=w2c_g,
                          gt=sc.image(t, c).cuda(), mask=mask, regions=regions,
                          lidar=sc.lidar_depth(t, c).cuda() if split == 'train' else None))
    data = dict(vid=vid, cnt=cnt, anchor=anchor, ztok=ztok, ratio=ratio, nb=nb, valid=valid, rel=rel, geo=geo,
                rgb=p['rgb'] - 0.5, patch=p['patch'] - 0.5, pid=p['pid'], off=p['off'], attn=p['attn'], dino=dino)
    static = static_set(P, pm, gs, P['dy'], P['gs_conf'], P['bg'], P['timestamps'])
    base = [static['means'], static['rgb'], static['opa'], static['scl'], static['rot']]
    return data, views, base, stats


def mlp(*d):
    layers = []
    for a, b in zip(d[:-1], d[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class LocalAttention(nn.Module):
    def __init__(self, D=128, heads=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.kv, self.o = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)
        self.bias = mlp(4, 32, heads)
        self.ff = mlp(D, 4 * D, D)

    def forward(self, x, nb, valid, rel):
        N, D = x.shape
        y = self.n1(x)
        q = self.q(y).reshape(N, self.h, D // self.h)
        k, v = self.kv(y)[nb].reshape(N, K_NB, 2, self.h, D // self.h).unbind(2)
        a = torch.einsum('nhd,nkhd->nhk', q, k) / (D // self.h) ** 0.5 + self.bias(rel).permute(0, 2, 1)
        a = a.masked_fill(~valid[:, None], float('-inf')).softmax(-1)
        x = x + self.o(torch.einsum('nhk,nkhd->nhd', a, v).reshape(N, D))
        return x + self.ff(self.n2(x))


class AE(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        app_in = 1024 + 18 if variant == 'F3' else 3 + 588
        self.app = mlp(app_in, 1024, 512, 128)
        if variant != 'F0':
            self.att = mlp(2048, 512, 128)
        self.geo = mlp(7, 128, 128)
        self.fuse = nn.Sequential(nn.LayerNorm(128), mlp(128, 256, 128))
        self.attn = nn.ModuleList([LocalAttention(), LocalAttention()])
        self.dec = mlp(128, 256, 256, N_GS * 14)
        with torch.no_grad():
            last = self.dec[-1]
            last.weight *= 0.1; last.bias.zero_()
            b = last.bias.reshape(N_GS, 14)
            b[:, :3] = 0.5 * torch.randn(N_GS, 3)                      # spread the 16 centres inside the voxel at start

    def appearance(self, d):
        if self.variant == 'F3':
            f = d['off'][:, None, :] * (torch.pi * 2.0 ** torch.arange(4, device='cuda'))[:, None]       # [P,4,2]
            code = torch.cat([d['off'], f.sin().flatten(1), f.cos().flatten(1)], 1)
            tok = F.layer_norm(d['dino'], (1024,))[d['pid']]
            return self.app(torch.cat([tok, code], 1))
        return self.app(torch.cat([d['rgb'], d['patch']], 1))

    def forward(self, d, adaptive):
        h = self.appearance(d) + self.geo(d['geo'])
        if self.variant != 'F0':
            a = d['attn']
            h = h + self.att(torch.cat([F.layer_norm(a[:, :1024], (1024,)), F.layer_norm(a[:, 1024:], (1024,))], 1))
        h = self.fuse(h)
        n = len(d['cnt'])
        x = torch.zeros(n, 128, device='cuda').index_add_(0, d['vid'], h) / d['cnt'][:, None]
        for layer in self.attn:
            x = layer(x, d['nb'], d['valid'], d['rel'])
        p = self.dec(x).reshape(n, N_GS, 14)
        r = d['ratio'] if adaptive else torch.ones_like(d['ratio'])
        means = d['anchor'][:, None] + VOXEL * torch.tanh(p[..., :3])
        scl = VOXEL * r[:, None, None] * torch.sigmoid(p[..., 7:10] + float(np.log(0.2 / 0.8)))
        quat = F.normalize(p[..., 10:14] + torch.tensor([1., 0, 0, 0], device='cuda'), dim=-1)
        g = [means.reshape(-1, 3), torch.sigmoid(p[..., 3:6]).reshape(-1, 3), torch.sigmoid(p[..., 6] - 2).reshape(-1),
             scl.reshape(-1, 3), quat.reshape(-1, 4)]
        return g, x


def render(g, w2c, K, h, w):
    r, a, _ = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=g[1], viewmats=w2c, Ks=K,
                            width=w, height=h, render_mode='RGB+ED')
    return r[..., :3].permute(0, 3, 1, 2), r[..., 3], a[..., 0]


@torch.no_grad()
def evaluate(M, g, views, key, save_dir=None, show=()):
    rows = []
    for n, v in enumerate(views):
        h, w = v['gt'].shape[1:]
        img, _, alpha = render(g, v[key][None], v['K'][None], h, w)
        img = img[0].clamp(0, 1)
        comp = torch.where(v['mask'][None], img, v['gt'])
        rows.append(dict(split=v['split'], frame=v['t'], cam=v['c'], regions=M.masked(comp, v['gt'], v['regions'], alpha[0])))
        if save_dir and n in show:
            stem = f"{save_dir}/{v['split']}_f{v['t']}_c{v['c']}"
            save_image(img, stem + '.png'); save_image(comp, stem + '_masked.png'); save_image(v['gt'], stem + '_gt.png')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=['F0', 'F3', 'F7']); ap.add_argument('stride', type=int, choices=[4, 7])
    ap.add_argument('scale', choices=['fixed', 'adaptive']); ap.add_argument('geom', choices=['ego', 'lidar'])
    ap.add_argument('--steps', type=int, default=3000)
    A = ap.parse_args()
    OUT = f'{S4}/results/{A.variant}_s{A.stride}_{A.scale}_{A.geom}' + ('' if A.steps == 3000 else f'_steps{A.steps}')
    os.makedirs(f'{OUT}/images', exist_ok=True)
    torch.manual_seed(0)
    t0 = time.time()
    data, views, base, stats = prepare(A.stride, A.geom, A.variant)
    torch.manual_seed(0)
    net = AE(A.variant).cuda()
    M = Metrics()
    stats['params'] = {n: sum(p.numel() for p in m.parameters()) for n, m in net.named_children()}
    stats['prepare_s'] = time.time() - t0
    train = [v for v in views if v['split'] == 'train']
    H, Wd = train[0]['gt'].shape[1:]
    show = {3, 8 + 3} | {i for i, v in enumerate(views) if v['split'] == 'heldcam' and v['t'] == train[3]['t']}
    print(json.dumps({k: stats[k] for k in ['points', 'tokens', 'gaussians', 'isolated_frac', 'ridge_dino0_point_psnr',
                                            'source_depth_absrel_median', 'scale_used', 'params']}), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    log = open(f'{OUT}/log.jsonl', 'w')
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t_train, t_eval, step_times = time.time(), 0.0, []
    for step in range(1, A.steps + 1):
        torch.cuda.synchronize(); ts = time.time()
        ids = torch.randperm(8, generator=gen)[:4].tolist()
        g, _ = net(data, A.scale == 'adaptive')
        img, depth, alpha = render(g, torch.stack([train[i]['w2c'] for i in ids]), torch.stack([train[i]['K'] for i in ids]), H, Wd)
        gt = torch.stack([train[i]['gt'] for i in ids])
        m = torch.stack([train[i]['mask'] for i in ids])
        lid = torch.stack([train[i]['lidar'] for i in ids])
        l1 = ((img - gt).abs().mean(1) * m).sum() / m.sum()
        comp = torch.where(m[:, None], img, gt)
        lpv = (M.lp_map(comp * 2 - 1, gt * 2 - 1)[:, 0] * m).sum() / m.sum()
        dm = m & (lid > 0) & (lid < 80)
        dep = ((depth[dm] - lid[dm]).abs() / lid[dm]).mean()
        loss = l1 + 0.05 * lpv + 0.1 * dep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(); step_times.append(time.time() - ts)
        rec = dict(step=step, loss=float(loss.detach()), l1=float(l1.detach()), lpips=float(lpv.detach()), depth=float(dep.detach()),
                   t=step_times[-1])
        assert np.isfinite(rec['loss']), rec
        if step % 250 == 0 or step == 1:
            te = time.time()
            with torch.no_grad():
                g, _ = net(data, A.scale == 'adaptive')
                rows = evaluate(M, g, [v for v in views if v['split'] != 'heldcam'], 'w2c')
            for sp in ['train', 'heldtime']:
                for k in ['psnr', 'lpips']:
                    rec[f'{sp}_{k}'] = float(np.mean([r['regions']['eval'][k] for r in rows if r['split'] == sp]))
            t_eval += time.time() - te
            print(step, {k: round(v, 4) for k, v in rec.items() if k != 'step'}, flush=True)
        log.write(json.dumps(rec) + '\n'); log.flush()
    stats['train_wall_s'] = time.time() - t_train
    stats['eval_during_train_s'] = t_eval
    stats['step_s_median'] = float(np.median(step_times))
    stats['train_peak_gb'] = torch.cuda.max_memory_allocated() / 2**30
    torch.save(net.state_dict(), f'{OUT}/model.pt')
    with torch.no_grad():
        g, gsf = net(data, A.scale == 'adaptive')
    ours = evaluate(M, g, views, 'w2c', f'{OUT}/images', show)
    os.makedirs(f'{OUT}/images/dggt', exist_ok=True)
    dggt = evaluate(M, base, views, 'w2c_global', f'{OUT}/images/dggt', show)
    # Gaussian scale (geometric mean of the three axes) and opacity by source-depth bin of the token
    size = g[3].reshape(-1, N_GS, 3).log().mean(-1).exp()
    r = data['ratio'] if A.scale == 'adaptive' else torch.ones_like(data['ratio'])
    at_cap = (g[3].reshape(-1, N_GS, 3) > 0.9 * VOXEL * r[:, None, None]).float()
    dist = []
    for name, (lo, hi) in zip(BIN_NAME, DBINS):
        mm = (data['ztok'] >= lo) & (data['ztok'] < hi)
        if mm.any():
            x = size[mm].flatten()[::7]
            q = torch.quantile(x, torch.tensor([.1, .5, .9], device='cuda')).tolist()
            dist.append(dict(bin=name, p10=q[0], p50=q[1], p90=q[2], axes_above_90pct_of_max=float(at_cap[mm].mean()),
                             opacity_mean=float(g[2].reshape(-1, N_GS)[mm].mean()),
                             opacity_above_0p05=float((g[2].reshape(-1, N_GS)[mm] > 0.05).float().mean())))
    stats['gaussian_scale'] = dist
    stats['dggt_static_gaussians'] = len(base[0])
    stats['gsf_floats'] = gsf.numel()
    stats['total_s'] = time.time() - t0
    stats['gpu'] = torch.cuda.get_device_name()
    json.dump(dict(args=vars(A), stats=stats, ours=ours, dggt=dggt), open(f'{OUT}/eval.json', 'w'))
    for name, rows in [('ours', ours), ('dggt', dggt)]:
        for sp in ['train', 'heldtime', 'heldcam']:
            x = [r['regions']['eval'] for r in rows if r['split'] == sp and 'eval' in r['regions']]
            print(name, sp, {k: round(float(np.mean([a[k] for a in x])), 4) for k in ['psnr', 'ssim', 'lpips', 'coverage']}, flush=True)
    print('done', flush=True)
