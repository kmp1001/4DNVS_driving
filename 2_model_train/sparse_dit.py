"""Sparse version of the Stage-9 DiT for Sparse Feature Diffusion: the SAME network and weights as dit.HierarchicalDiT
(local window attention over patches, 2 m global tokens with joint static + vehicle attention, AdaLN-Zero), but only the
2x2x2 patches that contain a voxel of the support become tokens (static and vehicles). Window attention over the active
tokens is the operation of TRELLIS's sparse windowed attention, here with torch SDPA.
One sample per forward (one set of active tokens per call)."""
from dit import *


def window_index_of(coords, shifted):
    """coords [P,3] patch coordinates of the active tokens -> token indices [n_windows, L] (-1 = padding)."""
    device = coords.device
    win = torch.tensor(WINDOW, device=device)
    shift = torch.tensor([WINDOW[0] // 2, WINDOW[1] // 2, 0] if shifted else [0, 0, 0], device=device)
    _, wid = torch.unique((coords + shift) // win, dim=0, return_inverse=True)
    count = torch.bincount(wid)
    order = torch.argsort(wid, stable=True)
    rank = torch.arange(len(order), device=device) - (torch.cumsum(count, 0) - count)[wid[order]]
    out = torch.full((len(count), int(count.max()) if len(count) else 0), -1, device=device)   # empty support: no windows
    out[wid[order], rank] = order
    return out


def cells_of(coords):
    """coords [P,3] -> (parent global cell of every token, number of cells, mean token centre of each cell, patch units)."""
    cell, parent = torch.unique(coords // CELL, dim=0, return_inverse=True)
    return parent, len(cell), mean_pool_xyz(coords.float() + 0.5, parent, len(cell))


def active_patches(mask):
    """voxel mask [X,Y,Z] -> (flat indices of the patches with an active voxel, their patch coordinates [P,3], grid)."""
    X, Y, Z = mask.shape
    grid = (X // PATCH, Y // PATCH, Z // PATCH)
    on = patchify(mask[..., None]).any(1)
    sel = on.nonzero()[:, 0]
    coords = torch.stack([sel // (grid[1] * grid[2]), (sel // grid[2]) % grid[1], sel % grid[2]], 1)
    return sel, coords, grid


class SparseDiT(HierarchicalDiT):
    def forward(self, s, y_static, y_objects, t, mask_static, mask_objects):
        """s: one condition dict (flow.conditions); y_static [X,Y,Z,19]; y_objects list of [nx,ny,nz,19]; t [1];
        masks: bool support per grid. -> (velocity [X,Y,Z,19], list of vehicle velocities); zero outside active patches."""
        device = y_static.device
        c = self.time_embedding(t)
        sel, coords, grid = active_patches(mask_static)
        static = self.static_in(patchify(torch.cat([y_static, s['static_cond']], -1))[sel])
        cos, sin = math.cos(s['ego_heading']), math.sin(s['ego_heading'])
        rot = torch.tensor([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]], device=device, dtype=torch.float32)
        origin = s['lo'].to(device).float() * 0.25
        ego = lambda p: (origin + p * PATCH * 0.25 - s['ego_pos']) @ rot.T / 50
        centre = coords.float() + 0.5
        local = centre / torch.tensor(grid, device=device) * 2 - 1
        static = static + self.static_pos(torch.cat([fourier(ego(centre)), fourier(local)], -1)) + self.type_emb.weight[0]
        parent, n_cell, cell_centre = cells_of(coords)
        glob = [self.g_static(fourier(ego(cell_centre))) + self.type_emb.weight[0]]
        objects, parents, kept = [], [], []
        for n, (o, y, mask) in enumerate(zip(s['objects'], y_objects, mask_objects)):
            osel, ocoords, ogrid = active_patches(mask)
            if not len(osel):
                continue
            tok = self.object_in(patchify(torch.cat([y, o['cond']], -1))[osel])
            metres = lambda p: (o['lo'].to(device).float() + p * PATCH) * 0.25 / 5
            tok = tok + self.object_pos(fourier(metres(ocoords.float() + 0.5))) + self.category.weight[o['category']] + self.type_emb.weight[1]
            p, m, cc = cells_of(ocoords)
            traj = self.g_traj(o['traj'])[o['traj_mask']].mean(0)
            glob.append(self.g_object(fourier(metres(cc))) + self.g_category.weight[o['category']] + self.type_emb.weight[1] +
                        self.g_dims(torch.tensor(o['size'], device=device, dtype=torch.float32) / 10) + self.g_ref(fourier(o['ref_pos'])) + traj)
            objects.append(tok)
            parents.append((p, m))
            kept.append((n, osel, ogrid))
        static, objects = static[None], [objects]
        index = [window_index_of(coords, False), window_index_of(coords, True)]
        pool = (parent, n_cell, [parents])
        glob = [torch.cat(glob)]
        for n, block in enumerate(self.blocks):
            args = (static, objects, c, index[n % 2], pool, glob)
            static, objects = checkpoint(block, *args, use_reentrant=False) if self.use_checkpoint and torch.is_grad_enabled() else block(*args)
        shift, scale = self.final_adaln(c).chunk(2, -1)

        def head(tok, sel_, grid_):
            v = self.vel_head(modulate(self.final_norm(tok), shift[0], scale[0])).float()
            full = v.new_zeros(grid_[0] * grid_[1] * grid_[2], v.shape[1]).index_copy(0, sel_, v)
            return unpatchify(full, grid_, Y_C)

        vel = head(static[0], sel, grid)
        out = [y.new_zeros(y.shape) for y in y_objects]
        for (n, osel, ogrid), tok in zip(kept, objects[0]):
            out[n] = head(tok, osel, ogrid)
        return vel, out
