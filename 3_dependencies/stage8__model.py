"""Stage-8 copy of the stage-7 model: variants G1-256 / G1-512 widen the 1.5 m bottleneck (the whole fine->coarse
aggregation runs at width D behind Linear(128->D); decoder LayerNorm(D), child MLP first layer max(256, D)); the
aggregation is checkpointed when the encoder is; build() also returns the voxel index of every fine token.
Stage-7 copy of the stage-6 model. Changes: SceneAE(rgb=True) adds exact pixel RGB (value - 0.5) of every point to the
point embedding (R1); decoder attention runs in chunks of parents when checkpointed (same result, less memory); G0
decoder can be checkpointed.

Scene frame (fixed per scene, shared by every chunk and input mode): origin = CAM_FRONT position at keyframe 0,
x = heading of that camera projected on the ground, z = world up. Both grids index this frame.
Input modes (DGGT encoding groups, always the same): mono = [front] ; 3view = [front group: cameras 0,1,2] ;
6view = front group + back group [3,4,5] (two separate DGGT passes over 8 keyframes each).
Points: stride-4 pixels, DGGT non-sky and dynamic logit < 0.5; X = c2w_scene * unproject(s_group * depth, K_real).
Encoder: Stage-4 F3 point encoder -> 0.25 m voxel mean (fine tokens) -> 2 local attention (K=16, 1.0 m)
         -> G1/G2: cross-attention into the containing coarse cell (relative position / cell) -> 2 coarse local
            attention (K=16, radius = 4 x cell). Coarse anchor = cell centre.
Decoder: G0: Gaussian MLP on every fine token (16 Gaussians).
         G1/G2 (FixedDecoder): every parent gets U children from MLP(z, child index) at anchor + 1.5 cell tanh();
         attention among the U children of the SAME parent ('local'), none, or K=16 over all children ('knn', the
         Stage-5 behaviour, kept for comparison); 16 Gaussians per child. No dependence on the number of parents or on
         other parents when attn is 'local' or 'none'.
"""
import json, os, sys, time
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage5/scripts')
from compact import *            # stage-4/5 modules: AE, LocalAttention, Down, knn, neighbourhood, gaussian_params, mlp, render, Metrics, NusFull, masks_of
from torch.utils.checkpoint import checkpoint

S6 = f'{W}/stage6'
S7 = f'{W}/stage7'
ATTN_CHUNK = 2000            # parents per checkpointed block of the parent-local decoder attention
CACHE = f'{S6}/cache'
MODES = {'mono': ['mono'], '3view': ['front'], '6view': ['front', 'back']}
GROUP_CAMS = {'mono': [0], 'front': [0, 1, 2], 'back': [3, 4, 5]}
STRIDE, GH, GW, H_, W_ = 4, 21, 37, 294, 518
VARIANTS = {'G0': None, 'G1': dict(cell=1.5, U=9), 'G2': dict(cell=1.0, U=5),
            'G1-256': dict(cell=1.5, U=9, latent=256), 'G1-512': dict(cell=1.5, U=9, latent=512)}


class Scene6(NusFull):
    def __init__(self, name):
        self.name, self.dir = name, f'{W}/data/prepared_s6/{name}'
        self.meta = json.load(open(f'{self.dir}/meta.json'))
        c = np.load(f'{self.dir}/calib.npz')
        self.K, self.c2w, self.size = c['K'], c['c2w'], c['size']
        self.origin = np.array(self.meta['origin'])
        self.chunks = {k: list(range(8 * k, 8 * k + 8)) for k in self.meta['usable_chunks']}
        T = self.c2w[0, 0]
        x = T[:3, 2].copy(); x[2] = 0; x /= np.linalg.norm(x)
        F_ = np.eye(4); F_[:3, 0] = x; F_[:3, 2] = [0, 0, 1]; F_[:3, 1] = np.cross(F_[:3, 2], x); F_[:3, 3] = T[:3, 3]
        self.w2s = np.linalg.inv(F_)

    def cam(self, t, c):
        """(w2c, K) of a real camera at network resolution, world = scene frame."""
        c2s = self.w2s @ self.c2w[t, c]
        return (torch.from_numpy(np.linalg.inv(c2s)).float().cuda(), torch.from_numpy(self.net_K(c, t)).float().cuda())


def unpack(bits, n):
    return torch.from_numpy(np.unpackbits(bits.numpy(), count=n * H_ * W_).reshape(n, H_, W_).astype(bool))


def load_cache(scene, k, mode, root=CACHE):
    d = f'{root}/{scene}/c{k}'
    return torch.load(f'{d}/dino.pt'), {g: torch.load(f'{d}/{g}.pt') for g in MODES[mode]}


def build(sc, k, mode, cache, knn_fine=True, nb=None):
    """cached tensors (tokens fp16, depth fp32) -> the GPU data dict (everything computed in fp32).
    nb: precomputed fine neighbour indices [N,K] of this chunk and mode (otherwise computed here)."""
    dino_all, groups = cache
    kfs = sc.chunks[k]
    acc = {n: [] for n in ['X', 'z', 'dir', 'pid', 'off', 'grid', 'slot', 'rgb']}
    dino, maps, slot = [], [], 0
    v, u = torch.meshgrid(torch.arange(STRIDE // 2, H_, STRIDE, device='cuda'), torch.arange(STRIDE // 2, W_, STRIDE, device='cuda'), indexing='ij')
    v, u = v.flatten(), u.flatten()
    for gname, g in groups.items():
        n = len(g['views'])
        static = unpack(g['static'], n)
        depth = g['depth'].cuda(non_blocking=True).float() * g['view_scale'].cuda()[:, None, None]     # S1 (geometry.py)
        attn = g['attn'].cuda(non_blocking=True).float()
        for i, (t, c) in enumerate(g['views']):
            m = static[i].cuda()[v, u]
            vv, uu = v[m], u[m]
            w2c, K = sc.cam(t, c)
            c2s = torch.linalg.inv(w2c.double()).float()
            z = depth[i, vv, uu]
            Xc = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1)
            X = Xc @ c2s[:3, :3].T + c2s[:3, 3]
            acc['X'].append(X); acc['z'].append(z); acc['dir'].append(F.normalize(X - c2s[:3, 3], dim=1))
            acc['pid'].append((vv // 14) * GW + uu // 14 + slot * GH * GW)
            acc['off'].append(torch.stack([(uu % 14 + 0.5) / 14, (vv % 14 + 0.5) / 14], 1))
            acc['grid'].append(torch.stack([(uu + 0.5) / W_ * 2 - 1, (vv + 0.5) / H_ * 2 - 1], 1))
            acc['slot'].append(torch.full((len(vv),), slot, device='cuda'))
            if 'rgb' in g:                                      # uint8 input image [3,H,W] of this view (train_ae.load_sample)
                acc['rgb'].append(g['rgb'][i].cuda(non_blocking=True)[:, vv, uu].T.float() / 255 - 0.5)
            dino.append(dino_all[kfs.index(t), c])
            maps.append(attn[i].T.reshape(2048, GH, GW))
            slot += 1
    p = {n: torch.cat(a) for n, a in acc.items() if a}
    key = torch.floor(p['X'] / VOXEL).long()
    cells, vid = torch.unique(key, dim=0, return_inverse=True)
    nf = int(vid.max()) + 1
    cnt = torch.bincount(vid, minlength=nf).float()
    anchor = torch.zeros(nf, 3, device='cuda').index_add_(0, vid, p['X']) / cnt[:, None]
    geo = torch.cat([(p['X'] - anchor[vid]) / VOXEL, p['dir'], p['z'].clamp(min=1e-3).log()[:, None]], 1)
    d = dict(dino=torch.stack(dino).cuda(non_blocking=True).float().reshape(-1, 1024), maps=maps, pid=p['pid'], off=p['off'], grid=p['grid'].float(),
             counts=torch.bincount(p['slot'], minlength=slot).tolist(), geo=geo, vid=vid, cnt=cnt, anchor=anchor, points=len(vid), n_images=slot)
    d['cell_index'] = cells
    if 'rgb' in p:
        d['rgb'] = p['rgb']
    if knn_fine:
        if nb is None:
            dist, nb = knn(anchor, anchor, K_NB, chunk=1000)
        else:
            assert len(nb) == nf, (len(nb), nf)
            nb = nb.cuda(non_blocking=True).long()
            dist = torch.cat([(anchor[nb[a:a + 20000]] - anchor[a:a + 20000, None]).norm(dim=-1) for a in range(0, nf, 20000)])
        valid = dist <= RADIUS
        rel = (anchor[nb] - anchor[:, None]) / RADIUS
        d.update(nb=nb, valid=valid, rel=torch.cat([rel, (dist / RADIUS)[..., None]], -1) * valid[..., None])
    return d


def coarse_of(d, cell):
    ids, cid = torch.unique(torch.floor(d['anchor'] / cell).long(), dim=0, return_inverse=True)
    centre = (ids.float() + 0.5) * cell
    nb, valid, rel = neighbourhood(centre, 4 * cell)
    return dict(anchor=centre, cell_index=ids, cid=cid, spacing=cell, nb=nb, valid=valid, rel=rel)


class LocalAttentionK(LocalAttention):
    """LocalAttention for any neighbourhood size."""
    def forward(self, x, nb, valid, rel):
        N, D = x.shape
        K = nb.shape[1]
        y = self.n1(x)
        q = self.q(y).reshape(N, self.h, D // self.h)
        k, v = self.kv(y)[nb].reshape(N, K, 2, self.h, D // self.h).unbind(2)
        a = torch.einsum('nhd,nkhd->nhk', q, k) / (D // self.h) ** 0.5 + self.bias(rel).permute(0, 2, 1)
        a = a.masked_fill(~valid[:, None], float('-inf')).softmax(-1)
        x = x + self.o(torch.einsum('nhk,nkhd->nhd', a, v).reshape(N, D))
        return x + self.ff(self.n2(x))


class FixedDecoder(nn.Module):
    def __init__(self, U, cell, attn='local', D=128):
        super().__init__()
        self.U, self.r, self.mode = U, 1.5 * cell, attn
        self.norm = nn.LayerNorm(D)
        self.emb = nn.Embedding(16, 32)
        self.off_bias = nn.Parameter(0.5 * torch.randn(16, 3))
        self.child = mlp(D + 32, max(256, D), 256, 131)
        if attn != 'none':
            self.attn = LocalAttentionK()
        self.gauss = mlp(128, 256, 256, N_GS * 14)
        with torch.no_grad():
            last = self.gauss[-1]
            last.weight *= 0.1; last.bias.zero_()
            last.bias.reshape(N_GS, 14)[:, :3] = 0.5 * torch.randn(N_GS, 3)

    def forward(self, z, anchor, ckpt=False):
        """latent [M,128] and cell centres [M,3] -> Gaussians (parent-major order), child positions.
        ckpt: recompute the child MLP, the attention and the Gaussian head in the backward pass (same result, less memory)."""
        call = (lambda fn, *a: checkpoint(fn, *a, use_reentrant=False)) if ckpt else (lambda fn, *a: fn(*a))
        M, U = len(z), self.U
        parent = torch.arange(M, device=z.device).repeat_interleave(U)
        k = torch.arange(U, device=z.device).repeat(M)
        out = call(lambda z_: self.child(torch.cat([self.norm(z_)[parent], self.emb(k)], 1)), z)
        pos = anchor[parent] + self.r * torch.tanh(out[:, 128:] + self.off_bias[k])
        feat = out[:, :128]
        if self.mode == 'local':
            nb = parent[:, None] * U + torch.arange(U, device=z.device)
            rel = (pos[nb] - pos[:, None]) / self.r
            rel = torch.cat([rel, (rel.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()], -1)
            valid = torch.ones_like(nb, dtype=torch.bool)
            if ckpt:                   # neighbours never leave the parent, so blocks of whole parents are independent
                n = ATTN_CHUNK * U
                feat = torch.cat([call(self.attn, feat[a:a + n], nb[a:a + n] - a, valid[a:a + n], rel[a:a + n]) for a in range(0, len(feat), n)])
            else:
                feat = self.attn(feat, nb, valid, rel)
        elif self.mode == 'knn':
            nb, valid, _ = neighbourhood(pos.detach(), CHILD_RADIUS)
            rel = (pos[nb] - pos[:, None]) / CHILD_RADIUS
            rel = torch.cat([rel, (rel.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()], -1) * valid[..., None]
            feat = self.attn(feat, nb, valid, rel)
        return call(lambda f_, p_: gaussian_params(self.gauss(f_).reshape(len(p_), N_GS, 14), p_), feat, pos), pos


class DownD(nn.Module):
    """stage-5 Down at width D behind a linear input projection (cross-attention, FFN and both coarse attention layers)."""
    def __init__(self, D):
        super().__init__()
        self.inp = nn.Linear(128, D)
        self.core = Down(D)
        self.core.attn = nn.ModuleList([LocalAttention(D), LocalAttention(D)])

    def forward(self, x, fine_anchor, c):
        return self.core(self.inp(x), fine_anchor, c)


class SceneAE(nn.Module):
    def __init__(self, variant, attn='local', U=None, rgb=False):
        super().__init__()
        self.fine = AE('F3')
        self.cfg = VARIANTS[variant]
        if self.cfg:
            del self.fine.dec
            D = self.cfg.get('latent', 128)
            self.down = Down() if D == 128 else DownD(D)
            self.decoder = FixedDecoder(U or self.cfg['U'], self.cfg['cell'], attn, D)
        self.use_rgb = rgb
        if rgb:                       # created last: every other weight has the same initial value as without it
            self.rgb = mlp(3, 128, 128)

    def encode(self, d, c, ckpt=False, feats=None):
        """ckpt: recompute the point encoder and the attention layers in the backward pass (same result, less memory)."""
        f = self.fine
        call = (lambda fn, *a: checkpoint(fn, *a, use_reentrant=False)) if ckpt else (lambda fn, *a: fn(*a))
        tok = d['dino']

        def points(i, a, b):
            sub = dict(off=d['off'][a:b], dino=tok[i * GH * GW:(i + 1) * GH * GW], pid=d['pid'][a:b] - i * GH * GW)   # this image's tokens
            x = F.grid_sample(d['maps'][i][None], d['grid'][a:b][None, None], mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T
            att = f.att(torch.cat([F.layer_norm(x[:, :1024], (1024,)), F.layer_norm(x[:, 1024:], (1024,))], 1))
            e = f.appearance(sub) + f.geo(d['geo'][a:b]) + att
            if self.use_rgb:
                e = e + self.rgb(d['rgb'][a:b])
            return f.fuse(e)

        h, a = [], 0
        for i, n in enumerate(d['counts']):
            h.append(call(points, i, a, a + n)); a += n
        h = torch.cat(h)
        x = torch.zeros(len(d['cnt']), 128, device='cuda').index_add_(0, d['vid'], h) / d['cnt'][:, None]
        for layer in f.attn:
            x = call(layer, x, d['nb'], d['valid'], d['rel'])
        if feats is not None:                       # diagnostics: point embeddings and fine tokens
            feats.update(point=h, fine=x)
        if not self.cfg:
            return x, d['anchor']
        return call(self.down, x, d['anchor'], c), c['anchor']

    def decode(self, z, anchor, ckpt=False):
        if not self.cfg:
            fn = lambda z_: gaussian_params(self.fine.dec(z_).reshape(len(z_), N_GS, 14), anchor)
            return (checkpoint(fn, z, use_reentrant=False) if ckpt else fn(z)), anchor
        return self.decoder(z, anchor, ckpt)
