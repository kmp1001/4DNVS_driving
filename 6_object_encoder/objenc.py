"""Object Encoder adaptation (user decision 2026-11-29): shared definitions.
Fixed: frozen DGGT, stride-1 vehicle points in the object frame, 0.25 m voxels, G0 local attention (frozen parameters,
gradients flow through), PCA-16 (frozen), 16 Gaussians per voxel; static branch untouched.
Trainable: a vehicle copy of the G0 point encoder (app, att, geo, fuse; init G0) and the Object Decoder (init: the
earlier Object-Decoder checkpoint with the lowest LPIPS on the fixed 78 validation samples, step 1500).
Point features: only the DGGT patch features a vehicle's points read are stored (per view and vehicle): the DINO tokens
of the used patches and the rectangular crop of the attention map covering the bilinear neighbours; the bilinear
sampling (align_corners=False, border) is written out with precomputed corner indices and weights. checks in train.py:
with the G0 initialisation the codes equal the frozen G0 + PCA codes of the earlier cache."""
import copy, sys
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path.insert(0, f'{B_}/objdec/scripts')
from common import *

OE = f'{B_}/objenc'
DATA = '/fs/nexus-scratch/jlin1219/dggt_objenc_cache'
DECODER_INIT = f'{B_}/objdec/results/train/decoder_1500.pt'
K_PCA = 16


def view_pack(e, attn, dino):
    """one source view of one vehicle: e = entry of common.entries_of (local, dir, z, vv, uu), attn [777,2048] and dino
    [777,1024] of that view (cache fp16) -> compact tensors."""
    vv, uu = e['vv'], e['uu']
    x = ((uu.float() + 0.5) / W_ * GW - 0.5).clamp(0, GW - 1)
    y = ((vv.float() + 0.5) / H_ * GH - 0.5).clamp(0, GH - 1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=GW - 1), (y0 + 1).clamp(max=GH - 1)
    wx, wy = x - x0, y - y0
    left, top = int(x0.min()), int(y0.min())
    w, h = int(x1.max()) - left + 1, int(y1.max()) - top + 1
    idx = torch.stack([(yy - top) * w + (xx - left) for yy, xx in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)]], 1)
    weight = torch.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1)
    rows = torch.arange(top, top + h, device=uu.device)[:, None] * GW + torch.arange(left, left + w, device=uu.device)
    pid = (vv // 14) * GW + uu // 14
    used, pid_local = torch.unique(pid, return_inverse=True)
    off = torch.stack([(uu % 14 + 0.5) / 14, (vv % 14 + 0.5) / 14], 1)
    return dict(local=e['local'].float(), dir=e['dir'].float(), z=e['z'].float(), off=off.float(), pid=pid_local.int(), corner=idx.int(),
                weight=weight.float(), attn=attn.to(uu.device)[rows.flatten()].half().contiguous(), dino=dino.to(uu.device)[used].half().contiguous())


def tokens_of(views):
    """voxelisation of a sample's points -> (point -> token, anchor [M,3], neighbours [M,16])."""
    X = torch.cat([v['local'] for v in views])
    cells, vid = torch.unique(torch.floor(X / VOXEL).long(), dim=0, return_inverse=True)
    n = len(cells)
    cnt = torch.bincount(vid, minlength=n).float()
    anchor = torch.zeros(n, 3, device=X.device).index_add_(0, vid, X) / cnt[:, None]
    _, nb = knn(anchor, anchor, K_NB, chunk=1000)
    return vid, anchor, nb


class ObjectModel(nn.Module):
    """vehicle point encoder + frozen local attention + frozen PCA + Object Decoder."""

    def __init__(self, g0, pca, decoder_state=None):
        super().__init__()
        f = g0.fine
        self.app, self.att, self.geo, self.fuse = (copy.deepcopy(m).requires_grad_(True) for m in (f.app, f.att, f.geo, f.fuse))
        self.attn = copy.deepcopy(f.attn).requires_grad_(False)
        self.decoder = copy.deepcopy(f.dec).requires_grad_(True)
        if decoder_state is not None:
            self.decoder.load_state_dict(decoder_state)
        self.register_buffer('mu', pca['mu'].float())
        self.register_buffer('V', pca['V'][:, :K_PCA].float().clone())

    def points(self, v, vid, anchor):
        """point embeddings of one view (the G0 branch of stage-8 SceneAE.encode)."""
        off = v['off']
        f = off[:, None, :] * (torch.pi * 2.0 ** torch.arange(4, device=off.device))[:, None]
        code = torch.cat([off, f.sin().flatten(1), f.cos().flatten(1)], 1)
        tok = F.layer_norm(v['dino'].float(), (1024,))[v['pid'].long()]
        appearance = self.app(torch.cat([tok, code], 1))
        s = (v['attn'].float()[v['corner'].long()] * v['weight'][..., None]).sum(1)
        att = self.att(torch.cat([F.layer_norm(s[:, :1024], (1024,)), F.layer_norm(s[:, 1024:], (1024,))], 1))
        geo = torch.cat([(v['local'] - anchor[vid]) / VOXEL, v['dir'], v['z'].clamp(min=1e-3).log()[:, None]], 1)
        return self.fuse(appearance + self.geo(geo) + att)

    def encode(self, views, vid, anchor, nb):
        """-> latent z [M,128] (gradients reach the point encoder through the frozen attention)."""
        h, a = [], 0
        for v in views:
            n = len(v['z'])
            h.append(self.points(v, vid[a:a + n], anchor))
            a += n
        h = torch.cat(h)
        M = len(anchor)
        x = torch.zeros(M, 128, device=h.device).index_add_(0, vid, h) / torch.bincount(vid, minlength=M).clamp(min=1)[:, None].float()
        dist = (anchor[nb] - anchor[:, None]).norm(dim=-1)
        valid = dist <= RADIUS
        rel = (anchor[nb] - anchor[:, None]) / RADIUS
        rel = torch.cat([rel, (dist / RADIUS)[..., None]], -1) * valid[..., None]
        for layer in self.attn:
            x = layer(x, nb, valid, rel)
        return x

    def code(self, z):
        return (z - self.mu) @ self.V

    def gaussians(self, code, anchor):
        return vehicle_gaussians(self.decoder, self.mu + code @ self.V.T, anchor)


def load_object_model(path=None):
    """G0 point encoder + initial Object Decoder; path: trained state dict."""
    g0 = load_g0()
    m = ObjectModel(g0, torch.load(PCA), torch.load(DECODER_INIT)).cuda()
    if path:
        m.load_state_dict(torch.load(path))
    return m
