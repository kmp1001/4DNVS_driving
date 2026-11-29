"""Task 2 shared code: split the aggregator output into storable patch-feature groups and run the frozen heads on them.

Groups (patch grid H/14 x W/14, per image):
  dino0            1024   DINO block 0 (normed); the ONLY appearance branch of gs_head, identical for its 4 input layers
  frame{l}, glob{l} 1024  alternating-attention outputs, l in 4,11,17,23 (gs_head and depth_head input)
  dino{l}          1024   DINO blocks 4,11,17,23 (dynamic head input only)
  cam              2048   camera token of layer 23 (camera head input), one per image
The heads are called with patch_start_idx=0 and an all-NaN image tensor: they only read images.shape.
"""
from dggt_lib import *

LAYERS = [4, 11, 17, 23]
GS_GROUPS = ['dino0'] + [f'{a}{l}' for l in LAYERS for a in ('frame', 'glob')]          # 9 x 1024 = 9216
DYN_GROUPS = [f'dino{l}' for l in LAYERS]
ALL_GROUPS = GS_GROUPS + DYN_GROUPS


@torch.no_grad()
def encode(model, images):
    """images [N,3,H,W] -> dict of patch features [N, n_patch, C] (+ 'cam' [N, 2048])."""
    with torch.cuda.amp.autocast(dtype=torch.float32):
        out, tok, dino, _, ps = model.aggregator(images[None].cuda())
    G = {'dino0': tok[4][0, :, ps:, :1024].clone()}
    for l in LAYERS:
        assert torch.equal(tok[l][..., :1024], tok[4][..., :1024])
        assert torch.equal(tok[l][..., 1024:], out[l])
        G[f'frame{l}'] = out[l][0, :, ps:, :1024].clone()
        G[f'glob{l}'] = out[l][0, :, ps:, 1024:].clone()
        G[f'dino{l}'] = dino[l][0, :, ps:].clone()
    G['cam'] = out[23][0, :, 0].clone()
    return G


def _list(layer_tensors):
    L = [None] * 24
    for l, x in layer_tensors.items():
        L[l] = x[None]
    return L


def _nan_images(n, H, W):
    return torch.full((1, n, 3, H, W), float('nan'), device='cuda')


@torch.no_grad()
def run_gs(gs_head, G, H, W):
    toks = _list({l: torch.cat([G['dino0'], G[f'frame{l}'], G[f'glob{l}']], -1) for l in LAYERS})
    return gs_head(toks, _nan_images(len(G['dino0']), H, W), 0)          # gs_map [1,N,H,W,12], gs_conf


@torch.no_grad()
def run_depth(depth_head, G, H, W):
    toks = _list({l: torch.cat([G[f'frame{l}'], G[f'glob{l}']], -1) for l in LAYERS})
    return depth_head(toks, images=_nan_images(len(G['frame4']), H, W), patch_start_idx=0)


@torch.no_grad()
def run_dyn(instance_head, G, H, W):
    toks = _list({l: G[f'dino{l}'] for l in LAYERS})
    return instance_head(toks, _nan_images(len(G['dino4']), H, W), 0)[0]


@torch.no_grad()
def run_camera(camera_head, G):
    return camera_head([G['cam'][None, :, None, :]])[-1]


def hook_maps(modules):
    """capture the output of each module; one entry per DPT chunk (8 images)."""
    store = {}
    for n, m in modules.items():
        m.register_forward_hook(lambda mod, i, o, n=n: store.setdefault(n, []).append(o.detach().clone()))
    return store


def all_chunks(store, n_images):
    out = {n: torch.cat(v) for n, v in store.items()}
    assert all(len(v) == n_images for v in out.values()), {n: len(v) for n, v in out.items()}
    return out


def decode(model, G, H, W):
    """all head outputs from features only, same keys as VGGT.forward."""
    gs, conf = run_gs(model.gs_head, G, H, W)
    depth, depth_conf = run_depth(model.depth_head, G, H, W)
    return dict(gs_map=gs, gs_conf=conf, depth=depth, dynamic_conf=run_dyn(model.instance_head, G, H, W),
                pose_enc=run_camera(model.camera_head, G))


def encode_scene(model, inp):
    """encode + decode one input set; returns (G, P) with P as in dggt_lib.predict."""
    G = encode(model, inp['images'])
    H, W_ = inp['images'].shape[-2:]
    pred = decode(model, G, H, W_)
    P = assemble(pred, inp['masks'][None].cuda().permute(0, 1, 3, 4, 2), inp['images'][None].cuda(), inp['timestamps'].cuda())
    P['views'], P['pads'] = inp['views'], inp['pads']
    return G, P


def with_gs(P, gs_map, gs_conf, depth=None):
    """copy of P with replaced Gaussian attributes (and, if given, depth -> new Gaussian centres)."""
    Q = dict(P, gs_map=gs_map, gs_conf=gs_conf)
    if depth is not None:
        d = depth[0]
        pm = unproject_depth_map_to_point_map(d, P['w2c'][:, :3], P['K'])[None, ...]
        Q['depth'], Q['point_map'] = d[..., 0], torch.from_numpy(pm).cuda().float()
    return Q


def eval_targets(sc, P, inp, cross):
    """(split, frame, cam, w2c, K, h, w, ts-index, dyn input views) for input views and, if asked, held-out cameras."""
    V = len(inp['cams'])
    H, W_ = P['images'].shape[-2:]
    out = [('recon', t, c, P['w2c'][i], P['K'][i], H, W_, i, [i]) for i, (t, c) in enumerate(P['views'])]
    if cross:
        s = align(P, sc)['scale_lidar']
        for k, t in enumerate(inp['frames']):
            for c in ([1, 2] if V == 1 else [c for c in range(sc.meta['n_cams']) if c not in inp['cams']]):
                a = nearest_input(P, sc, t, c)
                nh, nw = sc.net_size(c)
                out.append(('cross', t, c, pose_from_gt(P, sc, a, sc.c2w[t, c], s),
                            torch.from_numpy(sc.net_K(c, t)).float().cuda(), nh, nw, k * V,
                            [k * V + j for j in range(V)]))
    return out


@torch.no_grad()
def render_all(model, P, targets):
    sky = Sky(model, P['images'], P['w2c'], P['K'])
    S = static_set(P)
    outs = []
    for split, t, c, w2c, K, h, w, k, dv in targets:
        dyn = [dynamic_set(P['point_map'], P['gs_map'], P['dy'], P['bg'], i) for i in dv]
        outs.append(render_view(P, sky, S, dyn, P['timestamps'][k], w2c, K, h, w, True))
    return outs


def psnr_t(a, b):
    return float(-10 * torch.log10(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean() + 1e-12))


def patch_grid(n_patches, W_=518):
    gw = W_ // 14
    return n_patches // gw, gw
