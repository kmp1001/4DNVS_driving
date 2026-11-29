"""Task 8: Joint Hierarchical 3D DiT.
  patch 2x2x2 voxels (concatenation) -> Linear -> 256, + 3D position (static: ego-relative and domain-local patch centre;
  vehicles: object-frame patch centre, category) and type embedding
  8 blocks: local self-attention (static: 16x16x8-patch windows = 8x8x4 m, every second block shifted by half a window in
  x, y with a mask, no wrap-around; each vehicle: all its patches; SAME weights) -> mean pooling into 2 m global tokens
  (4x4x4 patches) -> joint self-attention + FFN over static and vehicle global tokens (with position / pose / trajectory
  embedding) -> global-to-fine feedback Linear(G[parent]) -> fine FFN (shared).
  AdaLN-Zero conditioning on the flow time (DiT): modulation, gates, feedback linear and output heads start at zero.
  heads per patch: occupancy 8, velocity 8 x 19.
Attention: torch.nn.functional.scaled_dot_product_attention (attn_mask boolean, True = attend; None -> flash kernel)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

D, HEADS, DEPTH, PATCH, WINDOW, CELL, Y_C = 256, 8, 8, 2, (16, 16, 8), 4, 19
N_CATEGORY = 8


def fourier(x, n=10):
    """x [..., 3] (already scaled to about [-1, 1]) -> sin / cos at 2^k pi, k < n, plus x."""
    f = x[..., None] * (math.pi * 2.0 ** torch.arange(n, device=x.device, dtype=x.dtype))
    return torch.cat([x, f.sin().flatten(-2), f.cos().flatten(-2)], -1)


POS_C = 3 + 3 * 2 * 10


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)

    def forward(self, x, mask=None):
        """x [N, L, D]; mask [N, L] valid keys."""
        N, L, _ = x.shape
        q, k, v = self.qkv(x).reshape(N, L, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask[:, None, None, :])
        return self.out(y.transpose(1, 2).reshape(N, L, D))


def window_index(grid, shifted, device):
    """token indices [n_windows, L] (-1 = padding) of a patch grid; shifted: boundaries moved by half a window in x, y
    (windows at the border are smaller; nothing wraps around)."""
    coords = torch.stack(torch.meshgrid(*[torch.arange(n, device=device) for n in grid], indexing='ij'), -1).reshape(-1, 3)
    win = torch.tensor(WINDOW, device=device)
    shift = torch.tensor([WINDOW[0] // 2, WINDOW[1] // 2, 0] if shifted else [0, 0, 0], device=device)
    cell = (coords + shift) // win
    _, wid = torch.unique(cell, dim=0, return_inverse=True)
    count = torch.bincount(wid)
    order = torch.argsort(wid, stable=True)
    rank = torch.arange(len(order), device=device) - (torch.cumsum(count, 0) - count)[wid[order]]
    L = int(count.max())
    out = torch.full((len(count), L), -1, device=device)
    out[wid[order], rank] = order
    return out


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(D, elementwise_affine=False, eps=1e-6) for _ in range(4)])
        self.local_attn, self.global_attn = Attention(), Attention()
        ffn = lambda: nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(approximate='tanh'), nn.Linear(4 * D, D))
        self.global_ffn, self.fine_ffn = ffn(), ffn()
        self.to_fine = nn.Linear(D, D)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(D, 12 * D))
        for m in (self.adaln[-1], self.to_fine):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def windows(self, x, index):
        """x [B, P, D] -> local attention inside every window."""
        B = len(x)
        nw, L = index.shape
        valid = index >= 0
        tok = x[:, index.clamp(min=0)].reshape(B * nw, L, D)
        mask = None if bool(valid.all()) else valid.repeat(B, 1)
        y = self.local_attn(tok, mask).reshape(B, nw, L, D)
        out = torch.zeros_like(x)
        out[:, index[valid]] = y[:, valid].to(out.dtype)
        return out

    def forward(self, static, objects, c, index, pool, glob_pos):
        """static [B, P, D]; objects: per sample a list of [N_i, D]; c [B, D] time embedding; index: window index of this
        block; pool: (static parent [P], n static cells, per sample per object (parent [N_i], n cells));
        glob_pos: per sample [n global, D] (static cells then objects)."""
        m = self.adaln(c).chunk(12, -1)                    # local, global attn, global ffn, fine ffn: shift, scale, gate
        s = [x[:, None, :] for x in m]
        static = static + s[2] * self.windows(modulate(self.norms[0](static), s[0], s[1]), index)
        objects = [[o + s[2][b] * self.local_attn(modulate(self.norms[0](o), s[0][b], s[1][b])[None])[0] for o in objs]
                   for b, objs in enumerate(objects)]
        parent, n_cell, obj_parents = pool
        new_static, new_objects = [], []
        for b, objs in enumerate(objects):
            g = [mean_pool(static[b], parent, n_cell)] + [mean_pool(o, p, n) for o, (p, n) in zip(objs, obj_parents[b])]
            sizes = [len(x) for x in g]
            g = torch.cat(g)[None] + glob_pos[b][None]
            g = g + s[5][b] * self.global_attn(modulate(self.norms[1](g), s[3][b], s[4][b]))
            g = g + s[8][b] * self.global_ffn(modulate(self.norms[2](g), s[6][b], s[7][b]))
            g = self.to_fine(g[0]).split(sizes)
            new_static.append(static[b] + g[0][parent])
            new_objects.append([o + gi[p] for o, gi, (p, _) in zip(objs, g[1:], obj_parents[b])])
        static = torch.stack(new_static)
        static = static + s[11] * self.fine_ffn(modulate(self.norms[3](static), s[9], s[10]))
        objects = [[o + s[11][b] * self.fine_ffn(modulate(self.norms[3](o), s[9][b], s[10][b])) for o in objs]
                   for b, objs in enumerate(new_objects)]
        return static, objects


def mean_pool(x, parent, n):
    out = torch.zeros(n, D, device=x.device, dtype=x.dtype).index_add_(0, parent, x)
    return out / torch.bincount(parent, minlength=n).clamp(min=1)[:, None].to(x.dtype)


def patchify(x):
    """[X, Y, Z, C] (even sizes) -> [X/2 Y/2 Z/2, 8 C], voxel order (dx, dy, dz) inside a patch."""
    X, Y, Z, C = x.shape
    x = x.reshape(X // 2, 2, Y // 2, 2, Z // 2, 2, C).permute(0, 2, 4, 1, 3, 5, 6)
    return x.reshape(-1, 8 * C)


def unpatchify(t, grid, C):
    """[P, 8 C] -> [2 px, 2 py, 2 pz, C], inverse of patchify."""
    px, py, pz = grid
    t = t.reshape(px, py, pz, 2, 2, 2, C).permute(0, 3, 1, 4, 2, 5, 6)
    return t.reshape(2 * px, 2 * py, 2 * pz, C)


def cells(grid, device):
    """patch grid -> (parent global cell of every patch, number of cells, cell centres in patch units [n, 3])."""
    coords = torch.stack(torch.meshgrid(*[torch.arange(n, device=device) for n in grid], indexing='ij'), -1).reshape(-1, 3)
    cell, parent = torch.unique(coords // CELL, dim=0, return_inverse=True)
    centre = mean_pool_xyz(coords.float() + 0.5, parent, len(cell))
    return parent, len(cell), centre


def mean_pool_xyz(x, parent, n):
    out = torch.zeros(n, 3, device=x.device).index_add_(0, parent, x)
    return out / torch.bincount(parent, minlength=n)[:, None]


class HierarchicalDiT(nn.Module):
    def __init__(self, static_c, object_c, traj_c, depth=DEPTH, use_checkpoint=False):
        """static_c / object_c: condition channels per voxel (without the 19 noisy channels)."""
        super().__init__()
        self.static_in = nn.Linear(8 * (Y_C + static_c), D)
        self.object_in = nn.Linear(8 * (Y_C + object_c), D)
        self.static_pos = mlp(2 * POS_C, D, D)
        self.object_pos = mlp(POS_C, D, D)
        self.type_emb = nn.Embedding(2, D)
        self.category = nn.Embedding(N_CATEGORY, D)
        self.time = mlp(D, D, D)
        self.g_static = mlp(POS_C, D, D)
        self.g_object = mlp(POS_C, D, D)
        self.g_category = nn.Embedding(N_CATEGORY, D)
        self.g_dims, self.g_ref, self.g_traj = mlp(3, D, D), mlp(POS_C, D, D), mlp(traj_c, D, D)
        self.blocks = nn.ModuleList([Block() for _ in range(depth)])
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.occ_head, self.vel_head = nn.Linear(D, 8), nn.Linear(D, 8 * Y_C)
        for m in (self.final_adaln[-1], self.occ_head, self.vel_head):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.use_checkpoint = use_checkpoint

    def time_embedding(self, t):
        half = D // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * 1000 * freq
        return self.time(torch.cat([a.cos(), a.sin()], -1))

    def forward(self, batch, y_static, y_objects, t):
        """batch: list of dicts with static_cond [X,Y,Z,Cs], lo (voxels), ego_pos, ego_heading, objects: list of dicts with
        cond [nx,ny,nz,Co], lo, size, category, ref_pos, traj, traj_mask. y_static [B,X,Y,Z,19]; y_objects: per sample list
        of [nx,ny,nz,19]. -> (occupancy logits [B,X,Y,Z], velocity [B,X,Y,Z,19], per sample list of (occ, vel))."""
        device = y_static.device
        B, X, Y, Z, _ = y_static.shape
        grid = (X // PATCH, Y // PATCH, Z // PATCH)
        c = self.time_embedding(t)
        static = torch.stack([patchify(torch.cat([y_static[b], batch[b]['static_cond']], -1)) for b in range(B)])
        static = self.static_in(static)
        parent, n_cell, cell_centre = cells(grid, device)
        patch_xyz = torch.stack(torch.meshgrid(*[torch.arange(n, device=device) for n in grid], indexing='ij'), -1).reshape(-1, 3).float() + 0.5
        glob_pos, static_pos, objects, obj_parents = [], [], [], []
        for b, s in enumerate(batch):
            cos, sin = math.cos(s['ego_heading']), math.sin(s['ego_heading'])
            rot = torch.tensor([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]], device=device, dtype=torch.float32)
            origin = s['lo'].to(device).float() * 0.25
            ego = lambda p: (origin + p * PATCH * 0.25 - s['ego_pos']) @ rot.T / 50
            local = patch_xyz / torch.tensor(grid, device=device) * 2 - 1
            static_pos.append(self.static_pos(torch.cat([fourier(ego(patch_xyz)), fourier(local)], -1)))
            gp = [self.g_static(fourier(ego(cell_centre))) + self.type_emb.weight[0]]
            objs, pars = [], []
            for o, y in zip(s['objects'], y_objects[b]):
                nx, ny, nz = [n // PATCH for n in o['cond'].shape[:3]]
                tok = self.object_in(patchify(torch.cat([y, o['cond']], -1)))
                xyz = torch.stack(torch.meshgrid(*[torch.arange(n, device=device) for n in (nx, ny, nz)], indexing='ij'), -1).reshape(-1, 3).float() + 0.5
                metres = lambda p: (o['lo'].to(device).float() + p * PATCH) * 0.25 / 5
                tok = tok + self.object_pos(fourier(metres(xyz))) + self.category.weight[o['category']] + self.type_emb.weight[1]
                p, n, cc = cells((nx, ny, nz), device)
                traj = self.g_traj(o['traj'])[o['traj_mask']].mean(0)
                gp.append(self.g_object(fourier(metres(cc))) + self.g_category.weight[o['category']] + self.type_emb.weight[1] +
                          self.g_dims(torch.tensor(o['size'], device=device, dtype=torch.float32) / 10) + self.g_ref(fourier(o['ref_pos'])) + traj)
                objs.append(tok)
                pars.append((p, n))
            objects.append(objs)
            obj_parents.append(pars)
            glob_pos.append(torch.cat(gp))
        static = static + torch.stack(static_pos) + self.type_emb.weight[0]
        index = [window_index(grid, False, device), window_index(grid, True, device)]
        pool = (parent, n_cell, obj_parents)
        for n, block in enumerate(self.blocks):
            args = (static, objects, c, index[n % 2], pool, glob_pos)
            static, objects = checkpoint(block, *args, use_reentrant=False) if self.use_checkpoint and torch.is_grad_enabled() else block(*args)
        shift, scale = self.final_adaln(c).chunk(2, -1)
        s = modulate(self.final_norm(static), shift[:, None], scale[:, None])
        occ = torch.stack([unpatchify(self.occ_head(s[b]), grid, 1)[..., 0] for b in range(B)])
        vel = torch.stack([unpatchify(self.vel_head(s[b]), grid, Y_C) for b in range(B)])
        out_objects = []
        for b, objs in enumerate(objects):
            res = []
            for o, tok in zip(batch[b]['objects'], objs):
                g = tuple(n // PATCH for n in o['cond'].shape[:3])
                h = modulate(self.final_norm(tok), shift[b], scale[b])
                res.append((unpatchify(self.occ_head(h), g, 1)[..., 0], unpatchify(self.vel_head(h), g, Y_C)))
            out_objects.append(res)
        return occ.float(), vel.float(), [[(a.float(), b_.float()) for a, b_ in res] for res in out_objects]
