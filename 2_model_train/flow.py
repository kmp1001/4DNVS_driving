"""Task 9-11: linear flow matching over y = [anchor offset / voxel, PCA-16] (normalised by training statistics) of every
candidate voxel (static domain + vehicle grids), occupancy head, differentiable rendering, sampling.

Noisy state of a training sample (one t shared by static and vehicles, independent noise per voxel):
  occupied (teacher token)  y_t = (1-t) e + t y1          velocity target y1 - e        occupancy target 1
  free (reliable)           y_t = (1-t) e                 velocity target -e (null = 0) occupancy target 0
  unknown (incl. padding)   y_t = e (fresh noise, any t)  no velocity / occupancy loss
Teacher labels only choose these states and the losses; they are never a model input.
Losses: L = L_FM + 1.0 L_occ + lambda_r L_render
  L_FM   0.5 (mean over occupied voxels + mean over free voxels) of the per-voxel mean squared velocity error
  L_occ  0.5 (BCE mean over occupied + BCE mean over free)
  L_render (render steps) per target view: L1 + 0.05 LPIPS + 0.1 relative LiDAR depth on the pixels of the domain
  decode: y1_hat = y_t + (1-t) v -> offset clamped to +-0.5 voxel, z = mu + V code -> frozen G0 head (static) / Object
  Decoder (vehicles); opacity x sigmoid(occupancy logit); fixed context = decoded REAL evidence outside the domain."""
import copy
from dataset import *
from dit import HierarchicalDiT
from s3_common import mat_to_quat, quat_mul

Y_C = K_PCA + 3
STATIC_COND = CUR_C + HIS_C + MAP_C + PRESENCE_C + 2          # + (history available, map available)
OBJECT_COND = CUR_C + HIS_C + OBJ_LOCAL_C + OBJ_VEC_C + 1     # + history available
DROP = 0.2                                                    # history and HD map, independently (Task 10)
RENDER_EVERY = 4
LAMBDA_OCC = 1.0


def build_model(use_checkpoint=False):
    return HierarchicalDiT(STATIC_COND, OBJECT_COND, TRAJ_C, use_checkpoint=use_checkpoint).cuda()


def conditions(s, use_history=True, use_map=True):
    """model input of one assembled sample. Dropped condition = all its channels (features, metadata, validity) zero and
    its availability flag 0. Current evidence and the object layout (boxes, categories, trajectories, presence) stay."""
    shape = s['shape'].tolist()
    flags = torch.tensor([float(use_history), float(use_map)], device='cuda').expand(*shape, 2)
    static = torch.cat([s['current'], s['history'] * use_history, s['map'] * use_map, s['presence'], flags], -1)
    objects = []
    for o in s['objects']:
        n = o['shape'].tolist()
        cond = torch.cat([o['current'], o['history'] * use_history, o['local'], o['vector'].expand(*n, -1),
                          torch.full((*n, 1), float(use_history), device='cuda')], -1)
        objects.append(dict(cond=cond, lo=o['lo'], category=o['category'], size=o['size'], ref_pos=o['ref_pos'], traj=o['traj'],
                            traj_mask=o['traj_mask']))
    return dict(static_cond=static, lo=s['lo'], ego_pos=s['ego_pos'], ego_heading=s['ego_heading'], objects=objects)


def autocast():
    return torch.autocast('cuda', dtype=torch.bfloat16)


# ------------------------------------------------------------------------------------------------- flow
def clean_target(label, y, norm):
    y1 = (y - norm['y_mean']) / norm['y_std']
    return torch.where(label[..., None] == 1, y1, torch.zeros_like(y1))


def noisy_state(label, y, t, norm, generator):
    e = torch.randn(y.shape, device='cuda', generator=generator)
    y1 = clean_target(label, y, norm)
    return torch.where(label[..., None] >= 0, (1 - t) * e + t * y1, e), y1 - e


def sample_t(render_step, rng):
    """t ~ U(0, 1) over training; render steps (1 in 4) take the near-clean half: render steps U(0.5, 1), the others
    U(0, 0.5) with probability 2/3 else U(0.5, 1), so the mixture is exactly uniform."""
    if render_step:
        return rng.uniform(0.5, 1.0)
    return rng.uniform(0.0, 0.5) if rng.random() < 2 / 3 else rng.uniform(0.5, 1.0)


# ------------------------------------------------------------------------------------------------- decoding / rendering
class Decoders:
    """frozen PCA-16 + static G0 Gaussian head + Object Decoder (gradients flow to the inputs)."""

    def __init__(self, object_weights=OBJDEC):
        g0 = load_g0()
        self.g0 = g0
        self.static = g0.fine.dec
        self.object = copy.deepcopy(g0.fine.dec)
        self.object.load_state_dict(torch.load(object_weights))
        self.object.requires_grad_(False).eval()
        self.mu, self.V = pca16()

    def __call__(self, head, code, anchor, ckpt=False):
        def fn(code_):
            z = self.mu + code_ @ self.V.T
            return gaussian_params(head(z).reshape(len(z), N_GS, 14), anchor)
        return checkpoint(fn, code, use_reentrant=False) if ckpt else fn(code)


def predicted_tokens(y, centres, norm):
    """normalised variables [N,19] -> (raw PCA code, anchor inside its voxel)."""
    raw = y * norm['y_std'] + norm['y_mean']
    return raw[:, 3:], centres + raw[:, :3].clamp(-0.5, 0.5) * VOX


def predicted_gaussians(dec, head, y, centres, norm, opacity=None, ckpt=False):
    code, anchor = predicted_tokens(y, centres, norm)
    g = dec(head, code, anchor, ckpt)
    if opacity is not None:
        g[2] = g[2] * opacity.repeat_interleave(N_GS)
    return g


def token_gaussians(dec, head, tok):
    return dec(head, tok['code'], tok['anchor'])


def merge(parts):
    return [torch.cat(x) for x in zip(*parts)]


def place(g, R, c):
    """object-frame Gaussians -> scene frame at a box pose."""
    return [g[0] @ R.T + c, g[1], g[2], g[3], quat_mul(mat_to_quat(R.double()), g[4])]


@torch.no_grad()
def context_gaussians(dec, context):
    static = [token_gaussians(dec, dec.static, context['static'])] if len(context['static']['idx']) else []
    return static, {i: token_gaussians(dec, dec.object, t) for i, t in context['objects'].items()}


def compose(static_parts, object_parts, target):
    """static parts (scene frame) + object-frame parts {instance: gaussians} placed at the target's exposure pose."""
    parts = list(static_parts)
    for i, g in object_parts.items():
        if target['poses'].get(i) is not None:
            parts.append(place(g, *target['poses'][i]))
    return merge(parts)


def render_terms(M, g, target):
    img, depth, alpha = render(g, target['w2c'][None], target['K'][None], H_, W_)
    img, depth = img[0], depth[0]
    m, gt, lidar = target['mask'], target['image'], target['lidar']
    l1 = (img - gt).abs().mean(0)[m].mean()
    comp = torch.where(m[None], img, gt)
    lp = M.lp_map(comp[None] * 2 - 1, gt[None] * 2 - 1)[0, 0][m].mean()
    dm = m & (lidar > 0) & (lidar < 80)
    dep = ((depth[dm] - lidar[dm]).abs() / lidar[dm]).mean() if dm.any() else depth.sum() * 0
    return l1 + 0.05 * lp + 0.1 * dep


def render_loss(M, dec, s, y_static, occ_static, objects, norm, ckpt=True):
    """s: assembled sample with targets; y_static [X,Y,Z,19] clean estimate, occ logits; objects: [(y, logits)]."""
    if not s['targets']:
        return y_static.sum() * 0
    centres = grid_centres(s['lo'], s['shape'])
    static = predicted_gaussians(dec, dec.static, y_static.reshape(-1, Y_C), centres, norm, torch.sigmoid(occ_static.reshape(-1)), ckpt)
    obj = {}
    for o, (y, occ) in zip(s['objects'], objects):
        obj[o['inst']] = predicted_gaussians(dec, dec.object, y.reshape(-1, Y_C), grid_centres(o['lo'], o['shape']), norm,
                                             torch.sigmoid(occ.reshape(-1)), ckpt)
    ctx_static, ctx_obj = context_gaussians(dec, s['context'])
    terms = [render_terms(M, compose([static] + ctx_static, {**ctx_obj, **obj}, t), t) for t in s['targets']]
    return torch.stack(terms).mean()


# ------------------------------------------------------------------------------------------------- training step
def forward_losses(model, dec, M, samples, norm, rng, generator, render_step, drop=DROP, t_fixed=None):
    """one training forward over a list of assembled samples -> dict of loss terms (tensors) and statistics."""
    batch = [conditions(s, rng.random() >= drop, rng.random() >= drop) for s in samples]
    t = torch.tensor([sample_t(render_step, rng) if t_fixed is None else t_fixed for _ in samples], dtype=torch.float32, device='cuda')
    y_static, v_static, y_objects, v_objects = [], [], [], []
    for b, s in enumerate(samples):
        yt, v = noisy_state(s['label'], s['y'], t[b], norm, generator)
        y_static.append(yt); v_static.append(v)
        pairs_ = [noisy_state(o['label'], o['y'], t[b], norm, generator) for o in s['objects']]
        y_objects.append([p[0] for p in pairs_]); v_objects.append([p[1] for p in pairs_])
    y_static = torch.stack(y_static)
    with autocast():
        occ, vel, obj = model(batch, y_static, y_objects, t)
    labels = torch.cat([s['label'].reshape(-1) for s in samples] + [o['label'].reshape(-1) for s in samples for o in s['objects']])
    logits = torch.cat([occ.reshape(-1)] + [o[0].reshape(-1) for res in obj for o in res])
    error = torch.cat([(vel - torch.stack(v_static)).pow(2).mean(-1).reshape(-1)] +
                      [(o[1] - v).pow(2).mean(-1).reshape(-1) for res, vs in zip(obj, v_objects) for o, v in zip(res, vs)])
    is_occ, is_free = labels == 1, labels == 0
    bce = F.binary_cross_entropy_with_logits(logits, is_occ.float(), reduction='none')
    out = dict(fm=0.5 * (error[is_occ].mean() + error[is_free].mean()), occ=0.5 * (bce[is_occ].mean() + bce[is_free].mean()))
    with torch.no_grad():
        out['stats'] = dict(t=float(t.mean()), occupied=int(is_occ.sum()), free=int(is_free.sum()), voxels=len(labels),
                            fm_occupied=float(error[is_occ].mean()), fm_free=float(error[is_free].mean()),
                            occ_recall=float((logits[is_occ] > 0).float().mean()), free_recall=float((logits[is_free] <= 0).float().mean()))
    if render_step:
        terms = []
        for b, s in enumerate(samples):
            clean = y_static[b] + (1 - t[b]) * vel[b]
            objects = [(y + (1 - t[b]) * o[1], o[0]) for y, o in zip(y_objects[b], obj[b])]
            terms.append(render_loss(M, dec, s, clean, occ[b], objects, norm))
        out['render'] = torch.stack(terms).mean()
    return out


# ------------------------------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, samples, norm, seed, steps=50, use_history=True, use_map=True, known=None):
    """Euler integration from pure noise; every voxel of the domain and all vehicles share each step. A final forward at
    t = 1 gives the occupancy logits of the finished variables. Initial noise depends only on the seed.
    known (rollout only): per sample dict(static=(mask, y), objects=[(mask, y)]) - voxels held on the path to a given
    clean value (generated memory). -> list per sample of dict(y, occ, objects=[(y, occ)])."""
    batch = [conditions(s, use_history, use_map) for s in samples]
    g = torch.Generator('cuda').manual_seed(seed)
    noise = lambda shape: torch.randn(*shape.tolist(), Y_C, device='cuda', generator=g)
    y = torch.stack([noise(s['shape']) for s in samples])
    yo = [[noise(o['shape']) for o in s['objects']] for s in samples]
    y0, yo0 = y.clone(), [[x.clone() for x in v] for v in yo]

    def hold(t):
        if known is None:
            return
        for b, kn in enumerate(known):
            m, val = kn['static']
            y[b] = torch.where(m[..., None], (1 - t) * y0[b] + t * val, y[b])
            for n, (m, val) in enumerate(kn['objects']):
                yo[b][n] = torch.where(m[..., None], (1 - t) * yo0[b][n] + t * val, yo[b][n])

    for i in range(steps):
        hold(i / steps)
        t = torch.full((len(samples),), i / steps, device='cuda')
        with autocast():
            _, vel, obj = model(batch, y, yo, t)
        y = y + vel / steps
        yo = [[x + o[1] / steps for x, o in zip(v, res)] for v, res in zip(yo, obj)]
    hold(1.0)
    with autocast():
        occ, _, obj = model(batch, y, yo, torch.ones(len(samples), device='cuda'))
    return [dict(y=y[b], occ=occ[b], objects=[(x, o[0]) for x, o in zip(yo[b], obj[b])]) for b in range(len(samples))]


def preserve_evidence(s, result, norm, min_views=3):
    """optional conservative preservation (inference): current tokens seen consistently by >= min_views views and never
    contradicted replace the generated variables of their voxel and are occupied."""
    def apply(tok, lo, shape, y, occ):
        keep = (tok['ncons'] >= min_views) & (tok['nviol'] == 0) & in_grid(tok['idx'].long(), lo, shape)
        j = flat_key(tok['idx'][keep], lo, shape)
        flat_y, flat_o = y.reshape(-1, Y_C).clone(), occ.reshape(-1).clone()
        raw = torch.cat([tok['off'][keep] / VOX, tok['code'][keep]], 1)
        flat_y[j] = (raw - norm['y_mean']) / norm['y_std']
        flat_o[j] = 20.0
        return flat_y.reshape(y.shape), flat_o.reshape(occ.shape)

    result['y'], result['occ'] = apply(s['evidence']['current'], s['lo'], s['shape'], result['y'], result['occ'])
    result['objects'] = [apply(o['tokens']['current'], o['lo'], o['shape'], y, occ) for o, (y, occ) in zip(s['objects'], result['objects'])]
    return result


def support_gaussians(dec, s, result, norm, threshold):
    """completed scene of one sample: voxels with sigmoid(occupancy) >= threshold, decoded.
    -> (static parts, {instance: object-frame gaussians})."""
    def one(head, y, occ, lo, shape):
        keep = torch.sigmoid(occ.reshape(-1)) >= threshold
        return predicted_gaussians(dec, head, y.reshape(-1, Y_C)[keep], grid_centres(lo, shape)[keep], norm) if keep.any() else None

    static = one(dec.static, result['y'], result['occ'], s['lo'], s['shape'])
    objects = {o['inst']: one(dec.object, y, occ, o['lo'], o['shape']) for o, (y, occ) in zip(s['objects'], result['objects'])}
    return [static] if static else [], {i: g for i, g in objects.items() if g}
