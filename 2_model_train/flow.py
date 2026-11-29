"""Task 9-11: linear flow matching over y = [anchor offset / voxel, PCA-16] (normalised by training statistics) of every
candidate voxel (static domain + vehicle grids), occupancy head, differentiable rendering, sampling.

Noisy state of a training sample (one t shared by static and vehicles, independent noise per voxel):
  occupied (teacher token)  y_t = (1-t) e + t y1   velocity target y1 - e   occupancy target 1   weight = teacher confidence
  free (reliable)           y_t = (1-t) e          velocity target -e       occupancy target 0   weight 1
  unknown                   y_t = (1-t) e          (same null path)         no velocity / occupancy loss
  padding (vehicle grids)   y_t = 0, fixed         never updated, supervised, decoded, rendered or stored
Teacher labels only choose the targets and the losses; they are never a model input.
t: 10 % of the samples t = 0 (occupancy from the conditions alone), the other 90 % U(0, 1); render steps (1 in 4) use
U(0.5, 1) and the other steps are re-weighted so the overall mixture is exactly that.
V2 (evidence-preserving completion, user 2026-11-29), on top of the above:
  keep      voxels with real evidence (dataset.fixed_state): y_t = clean evidence latent at EVERY t (noisy state and
            sampler), no FM / occupancy / sparse / free loss; occupancy 1, raw token decoded with the decoder opacity (no
            gradient) in the training render, sampling and evaluation; they stay tokens of every attention; one input
            channel flags them. History dropped -> history keep voxels, their values, free space and history context go.
  conflict  teacher occupied inside reliable student free: no positive (and no negative) supervision, null path
  sparse    LAMBDA_SPARSE * mean sigmoid(occ) over teacher-unknown voxels outside keep (a sparsity prior, not a label)
  free      SOFT constraint (stage-1 rule): LAMBDA_FREE * mean BCE(occ, 0) over reliable free AND teacher unknown; nothing
            is deleted at inference.
Losses: L = L_static + lambda_object L_object + lambda_render L_render + 0.1 L_sil,  L_branch = L_FM + 1.0 L_occ
computed separately over the static voxels and over the vehicle voxels (a branch without any supervised voxel is left
out); lambda_object = lambda_render = 1.0.
  L_FM   0.5 (sum over occupied of w e / N_occupied + mean over free of e), e = per-voxel mean squared velocity error
  L_occ  0.5 (the same class balance and weights with the BCE)
  L_sil  (render steps) 0.5 (mean_fg (1 - V) + mean_bg V), V = accumulated opacity of the generated vehicles in the JOINT
         rendering (occlusion by static, context and other vehicles included); fg = eroded instance masks, bg = reliable
         background around the vehicles (objdec supervision masks); other pixels ignored
  L_render (render steps) per target view: L1 + 0.05 LPIPS on the domain's static pixels and the vehicles' instance
  masks + 0.1 relative LiDAR depth on the static pixels only.
  decode: y1_hat = y_t + (1-t) v -> offset clamped to +-0.5 voxel, z = mu + V code -> frozen G0 head (static) / Object
  Decoder (vehicles); opacity x sigmoid(occupancy logit) (the same gating at inference, where voxels below the threshold
  are also removed); fixed context = decoded REAL evidence outside the domain."""
import copy
from dataset import *
from dit import HierarchicalDiT
from s3_common import mat_to_quat, quat_mul
from gsplat import rasterization

Y_C = K_PCA + 3
STATIC_COND = CUR_C + HIS_C + MAP_C + PRESENCE_C + 3          # + (history available, map available), keep mask (V2, last)
OBJECT_COND = CUR_C + HIS_C + OBJ_LOCAL_C + OBJ_VEC_C + 2     # + history available, keep mask (V2, last)
DROP = 0.2                                                    # history and HD map, independently (Task 10)
RENDER_EVERY = 4
LAMBDA_OCC = 1.0
LAMBDA_RENDER = 1.0
LAMBDA_OBJECT, LAMBDA_SIL = 1.0, 0.1
LAMBDA_SPARSE, LAMBDA_FREE = 0.05, 0.25                       # V2; free: the weight of a low-confidence teacher voxel
KEEP_LOGIT = 20.0                                             # occupancy logit reported for keep voxels


def build_model(use_checkpoint=False):
    return HierarchicalDiT(STATIC_COND, OBJECT_COND, TRAJ_C, use_checkpoint=use_checkpoint).cuda()


def expand_v1_state(state):
    """V1 weights -> V2: the per-voxel keep channel is appended to each of the 8 voxels of a patch (patchify concatenates
    them voxel by voxel), its input-projection weights are zero; everything else is copied."""
    state = dict(state)
    for name in ['static_in.weight', 'object_in.weight']:
        W = state[name]
        d, C = W.shape[0], W.shape[1] // 8
        state[name] = torch.cat([W.reshape(d, 8, C), W.new_zeros(d, 8, 1)], 2).reshape(d, 8 * (C + 1))
    return state


def conditions(s, use_history=True, use_map=True):
    """model input of one assembled sample. Dropped condition = all its channels (features, metadata, validity) zero and
    its availability flag 0. Current evidence and the object layout (boxes, categories, trajectories, presence) stay."""
    shape = s['shape'].tolist()
    flags = torch.tensor([float(use_history), float(use_map)], device='cuda').expand(*shape, 2)
    static = torch.cat([s['current'], s['history'] * use_history, s['map'] * use_map, s['presence'], flags,
                        s['fix'][use_history]['keep'][..., None].float()], -1)
    objects = []
    for o in s['objects']:
        n = o['shape'].tolist()
        cond = torch.cat([o['current'], o['history'] * use_history, o['local'], o['vector'].expand(*n, -1),
                          torch.full((*n, 1), float(use_history), device='cuda'), o['fix'][use_history]['keep'][..., None].float()], -1)
        objects.append(dict(cond=cond, lo=o['lo'], category=o['category'], size=o['size'], ref_pos=o['ref_pos'], traj=o['traj'],
                            traj_mask=o['traj_mask']))
    return dict(static_cond=static, lo=s['lo'], ego_pos=s['ego_pos'], ego_heading=s['ego_heading'], objects=objects)


def autocast():
    return torch.autocast('cuda', dtype=torch.bfloat16)


# ------------------------------------------------------------------------------------------------- flow
def clean_target(label, y, norm):
    y1 = (y - norm['y_mean']) / norm['y_std']
    return torch.where(label[..., None] == 1, y1, torch.zeros_like(y1))


def supervision(label, fix):
    """-> (label used by the path and the FM / occupancy losses: keep and conflicts become -1; teacher-unknown outside
    keep; reliable free and unknown; conflict = teacher occupied inside reliable student free)."""
    keep, free = fix['keep'], fix['free']
    conflict = free & (label == 1)
    sup = torch.where((keep & (label != PADDING)) | conflict, torch.full_like(label, -1), label)
    unknown = (label == -1) & ~keep
    return sup, unknown, free & unknown, conflict


def noisy_state(label, y, t, norm, generator, fix):
    e = torch.randn(y.shape, device='cuda', generator=generator)
    y1 = clean_target(label, y, norm)                  # null (0) for free and unknown
    yt = torch.where(label[..., None] == PADDING, torch.zeros_like(e), (1 - t) * e + t * y1)
    yt = torch.where(fix['keep'][..., None], fix['y_ev'], yt)          # real evidence: clean at every t
    return yt, y1 - e


def sample_t(render_step, rng):
    """overall: t = 0 with probability 0.1, else U(0, 1). Render steps (1 in 4): U(0.5, 1); the others: t = 0 with 2/15,
    U(0, 0.5) with 0.6, U(0.5, 1) with 4/15."""
    if render_step:
        return rng.uniform(0.5, 1.0)
    u = rng.random()
    if u < 2 / 15:
        return 0.0
    return rng.uniform(0.0, 0.5) if u < 2 / 15 + 0.6 else rng.uniform(0.5, 1.0)


# ------------------------------------------------------------------------------------------------- decoding / rendering
class Decoders:
    """frozen PCA-16 + static G0 Gaussian head + Object Decoder (gradients flow to the inputs)."""

    def __init__(self, object_weights=OBJ_WEIGHTS):
        g0 = load_g0()
        self.g0 = g0
        self.static = g0.fine.dec
        self.object = None if object_weights is None else load_object_model(object_weights).decoder.requires_grad_(False).eval()   # None: static only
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


def grid_gaussians(dec, head, fix, y, occ, lo, shape, norm, valid=None, threshold=None, ckpt=False):
    """the ONE rule of every training render, sample and evaluation for a grid: keep voxels = raw real tokens with the
    decoder opacity (no gradient); every other (non-padding) voxel = generated, opacity x sigmoid(occupancy), at inference
    additionally only voxels with sigmoid >= threshold. -> (gaussians or None, voxel idx, anchors)."""
    tok = fix['tok']
    p = torch.sigmoid(occ.reshape(-1))
    gen = ~fix['keep'].reshape(-1)
    if valid is not None:
        gen &= valid.reshape(-1)
    if threshold is not None:
        gen &= p >= threshold
    centres = grid_centres(lo, shape)[gen]
    code, anchor = predicted_tokens(y.reshape(-1, Y_C)[gen], centres, norm)
    parts = []
    if len(tok['idx']):
        with torch.no_grad():
            parts.append(token_gaussians(dec, head, tok))
    if len(code):
        g = dec(head, code, anchor, ckpt)
        g[2] = g[2] * p[gen].repeat_interleave(N_GS)
        parts.append(g)
    idx = torch.cat([tok['idx'].long(), torch.floor(centres / VOX).long()])
    return merge(parts) if parts else None, idx, torch.cat([tok['anchor'], anchor])


def render_terms(M, g, flag, target):
    """-> (image loss, silhouette loss or None, {region: L1 + 0.05 LPIPS, logged only}) of one target; g = joint
    Gaussians, flag [N] = 1 for the domain's vehicles (kept and generated Gaussians).
    One rasterisation with the flag as a fourth channel: it is composited with the same occlusion as the colour."""
    r = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=torch.cat([g[1], flag[:, None]], 1),
                      viewmats=target['w2c'][None], Ks=target['K'][None], width=W_, height=H_, render_mode='RGB+ED')[0][0]
    img, share, depth = r[..., :3].permute(2, 0, 1), r[..., 3], r[..., 4]
    m, gt, lidar = target['loss_mask'], target['image'], target['lidar']
    error = (img - gt).abs().mean(0)
    l1 = error[m].mean()
    comp = torch.where(m[None], img, gt)
    lp_map = M.lp_map(comp[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
    lp = lp_map[m].mean()
    dm = target['static_mask'] & (lidar > 0) & (lidar < 80)
    dep = ((depth[dm] - lidar[dm]).abs() / lidar[dm]).mean() if dm.any() else depth.sum() * 0
    fg, bg = target['vehicle_fit'], target['vehicle_back']
    parts = ([(1 - share)[fg].mean()] if fg.any() else []) + ([share[bg].mean()] if bg.any() else [])
    regions = {}
    for name in 'ABC':
        sel = m & target['regions'][name]
        if sel.any():
            regions[name] = (error[sel].mean() + 0.05 * lp_map[sel].mean()).detach()
    return l1 + 0.05 * lp + 0.1 * dep, torch.stack(parts).sum() * 0.5 if parts else None, regions


def render_loss(M, dec, s, y_static, occ_static, objects, norm, use_history=True, ckpt=True):
    """s: assembled sample with targets; y_static [X,Y,Z,19] clean estimate, occ logits; objects: [(y, logits)].
    -> (image loss, silhouette loss, {region: loss}) averaged over the targets (silhouette: those with vehicle pixels)."""
    zero = y_static.sum() * 0
    if not s['targets']:
        return zero, zero, {}
    static = grid_gaussians(dec, dec.static, s['fix'][use_history], y_static, occ_static, s['lo'], s['shape'], norm['static'], ckpt=ckpt)[0]
    obj = {}
    for o, (y, occ) in zip(s['objects'], objects):
        obj[o['inst']] = grid_gaussians(dec, dec.object, o['fix'][use_history], y, occ, o['lo'], o['shape'], norm['object'], o['valid'], ckpt=ckpt)[0]
    ctx_static, ctx_obj = context_gaussians(dec, s['context' if use_history else 'context_cur'])
    image, sil, regions = [], [], {}
    for t in s['targets']:
        parts, flags = [static] + ctx_static, []
        flags += [p[0].new_zeros(len(p[0])) for p in parts]
        for i, g in {**ctx_obj, **obj}.items():
            if t['poses'].get(i) is not None:
                parts.append(place(g, *t['poses'][i]))
                flags.append(g[0].new_full((len(g[0]),), float(i in obj)))
        a, b, r = render_terms(M, merge(parts), torch.cat(flags), t)
        image.append(a)
        if b is not None:
            sil.append(b)
        for name, x in r.items():
            regions.setdefault(name, []).append(x)
    return torch.stack(image).mean(), torch.stack(sil).mean() if sil else zero, {n: torch.stack(x).mean() for n, x in regions.items()}


# ------------------------------------------------------------------------------------------------- training step
def class_losses(labels, weight, error, logits):
    """class-balanced, confidence-weighted FM and occupancy losses over a set of voxels."""
    is_occ, is_free = labels == 1, labels == 0
    bce = F.binary_cross_entropy_with_logits(logits, is_occ.float(), reduction='none')
    part = lambda x: 0.5 * ((weight * x)[is_occ].sum() / is_occ.sum().clamp(min=1) + x[is_free].sum() / is_free.sum().clamp(min=1))
    return part(error), part(bce)


def forward_losses(model, dec, M, samples, norm, rng, generator, render_step, drop=DROP, t_fixed=None, keep_outputs=False):
    """one training forward over a list of assembled samples -> loss terms (static and vehicle branches separate) and
    statistics; total_loss() combines them."""
    used = [(rng.random() >= drop, rng.random() >= drop) for _ in samples]          # (history, map)
    batch = [conditions(s, h, m) for s, (h, m) in zip(samples, used)]
    t = torch.tensor([sample_t(render_step, rng) if t_fixed is None else t_fixed for _ in samples], dtype=torch.float32, device='cuda')
    y_static, v_static, y_objects, v_objects, m_static, m_objects = [], [], [], [], [], []
    for b, s in enumerate(samples):
        h = used[b][0]
        m_static.append(supervision(s['label'], s['fix'][h]))
        m_objects.append([supervision(o['label'], o['fix'][h]) for o in s['objects']])
        yt, v = noisy_state(m_static[b][0], s['y'], t[b], norm['static'], generator, s['fix'][h])
        y_static.append(yt); v_static.append(v)
        pairs_ = [noisy_state(m[0], o['y'], t[b], norm['object'], generator, o['fix'][h]) for o, m in zip(s['objects'], m_objects[b])]
        y_objects.append([p[0] for p in pairs_]); v_objects.append([p[1] for p in pairs_])
    y_static = torch.stack(y_static)
    with autocast():
        occ, vel, obj = model(batch, y_static, y_objects, t)
    flat = lambda xs: torch.cat([x.reshape(-1) for x in xs])
    branches = dict(static=(m_static, [s['weight'] for s in samples], [(vel - torch.stack(v_static)).pow(2).mean(-1)], [occ]),
                    object=([m for ms in m_objects for m in ms], [o['weight'] for s in samples for o in s['objects']],
                            [(o[1] - v).pow(2).mean(-1) for res, vs in zip(obj, v_objects) for o, v in zip(res, vs)], [o[0] for res in obj for o in res]))
    # 'zero' keeps the loss differentiable when a sample has no supervised voxel at all (e.g. a domain the teacher never labelled)
    out, stats = dict(zero=(occ.sum() + vel.sum()) * 0), dict(t=float(t.mean()), history=float(np.mean([h for h, _ in used])))
    for name, (masks, weight, error, logits) in branches.items():
        if not masks:
            continue
        labels, unknown, soft, conflict = (flat([m[n] for m in masks]) for n in range(4))
        weight, error, logits = flat(weight), flat(error), flat(logits)
        if unknown.any():
            out[f'sparse_{name}'] = torch.sigmoid(logits[unknown]).mean()
        if soft.any():
            out[f'free_{name}'] = F.binary_cross_entropy_with_logits(logits[soft], torch.zeros_like(logits[soft]))
        is_occ, is_free = labels == 1, labels == 0
        with torch.no_grad():
            stats.update({f'{name}_occupied': int(is_occ.sum()), f'{name}_free': int(is_free.sum()), f'{name}_low_confidence': int((is_occ & (weight < 1)).sum()),
                          f'{name}_unknown': int(unknown.sum()), f'{name}_soft_free': int(soft.sum()), f'{name}_conflict': int(conflict.sum())})
            if unknown.any():
                stats[f'{name}_unknown_share_over_half'] = float((logits[unknown] >= 0).float().mean())
            if is_occ.any():
                stats.update({f'{name}_occ_recall': float((logits[is_occ] > 0).float().mean()), f'{name}_fm_occupied': float(error[is_occ].mean())})
            if is_free.any():
                stats.update({f'{name}_free_recall': float((logits[is_free] <= 0).float().mean()), f'{name}_fm_free': float(error[is_free].mean())})
        if is_occ.any() or is_free.any():
            out[f'fm_{name}'], out[f'occ_{name}'] = class_losses(labels, weight, error, logits)
    out['stats'] = stats
    if render_step:
        terms = []
        for b, s in enumerate(samples):
            clean = y_static[b] + (1 - t[b]) * vel[b]              # (keep voxels are rendered from their raw tokens)
            objects = [(y + (1 - t[b]) * o[1], o[0]) for y, o in zip(y_objects[b], obj[b])]
            terms.append(render_loss(M, dec, s, clean, occ[b], objects, norm, used[b][0]))
        out['render'] = torch.stack([x[0] for x in terms]).mean()
        out['sil'] = torch.stack([x[1] for x in terms]).mean()
        for name in 'ABC':
            have = [x[2][name] for x in terms if name in x[2]]
            if have:
                out[f'render_{name}'] = torch.stack(have).mean()
    if keep_outputs:
        out['outputs'] = dict(static=(occ, vel), objects=[o for res in obj for o in res])
    return out


def total_loss(out, lambda_object=LAMBDA_OBJECT, lambda_render=LAMBDA_RENDER):
    loss = out['zero']
    for name, weight in [('static', 1.0), ('object', lambda_object)]:
        if f'fm_{name}' in out:
            loss = loss + weight * (out[f'fm_{name}'] + LAMBDA_OCC * out[f'occ_{name}'])
        if f'sparse_{name}' in out:
            loss = loss + weight * LAMBDA_SPARSE * out[f'sparse_{name}']
        if f'free_{name}' in out:
            loss = loss + weight * LAMBDA_FREE * out[f'free_{name}']
    if 'render' in out:
        loss = loss + lambda_render * out['render'] + LAMBDA_SIL * out['sil']
    return loss


# ------------------------------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, samples, norm, seed, steps=50, use_history=True, use_map=True, known=None):
    """Euler integration from pure noise; every voxel of the domain and all vehicles share each step. A final forward at
    t = 1 gives the occupancy logits of the finished variables. Initial noise depends only on the seed.
    known (rollout only): per sample dict(static=(mask, y), objects=[(mask, y)]) - voxels held on the path to a given
    clean value (generated memory). V2: keep voxels (real evidence of the used history state) hold their clean evidence
    latent at every step and get occupancy 1. -> list per sample of dict(y, occ, objects=[(y, occ)], use_history)."""
    batch = [conditions(s, use_history, use_map) for s in samples]
    g = torch.Generator('cuda').manual_seed(seed)
    noise = lambda shape: torch.randn(*shape.tolist(), Y_C, device='cuda', generator=g)
    y = torch.stack([noise(s['shape']) for s in samples])
    valid = [[o['valid'][..., None] for o in s['objects']] for s in samples]
    yo = [[noise(o['shape']) * m for o, m in zip(s['objects'], v)] for s, v in zip(samples, valid)]
    y0, yo0 = y.clone(), [[x.clone() for x in v] for v in yo]

    def hold(t):
        if known is None:
            return
        for b, kn in enumerate(known):
            m, val = kn['static']
            y[b] = torch.where(m[..., None], (1 - t) * y0[b] + t * val, y[b])
            for n, (m, val) in enumerate(kn['objects']):
                yo[b][n] = torch.where(m[..., None], (1 - t) * yo0[b][n] + t * val, yo[b][n])

    states = [s['fix'][use_history] for s in samples]
    ostates = [[o['fix'][use_history] for o in s['objects']] for s in samples]

    def evidence():
        nonlocal y, yo
        y = torch.stack([torch.where(f['keep'][..., None], f['y_ev'], x) for x, f in zip(y, states)])
        yo = [[torch.where(f['keep'][..., None], f['y_ev'], x) for x, f in zip(v, fs)] for v, fs in zip(yo, ostates)]

    for i in range(steps):
        hold(i / steps)
        evidence()
        t = torch.full((len(samples),), i / steps, device='cuda')
        with autocast():
            _, vel, obj = model(batch, y, yo, t)
        y = y + vel / steps
        yo = [[(x + o[1] / steps) * m for x, o, m in zip(v, res, mv)] for v, res, mv in zip(yo, obj, valid)]
    hold(1.0)
    evidence()
    with autocast():
        occ, _, obj = model(batch, y, yo, torch.ones(len(samples), device='cuda'))
    one = lambda logits, f: torch.where(f['keep'], torch.full_like(logits, KEEP_LOGIT), logits)
    return [dict(y=y[b], occ=one(occ[b], states[b]), objects=[(x, one(o[0], f)) for x, o, f in zip(yo[b], obj[b], ostates[b])],
                 use_history=use_history) for b in range(len(samples))]


def completed_scene(dec, s, result, norm, threshold):
    """completed scene of one sample (grid_gaussians rule; vehicles: non-padding) -> (static parts, {instance:
    object-frame gaussians}, support {static / instance: (voxel idx, anchors)})."""
    h = result['use_history']
    g, idx, anchor = grid_gaussians(dec, dec.static, s['fix'][h], result['y'], result['occ'], s['lo'], s['shape'], norm['static'], threshold=threshold)
    parts, obj, sup = [g] if g is not None else [], {}, {'static': (idx, anchor)}
    for o, (y, occ) in zip(s['objects'], result['objects']):
        g, idx, anchor = grid_gaussians(dec, dec.object, o['fix'][h], y, occ, o['lo'], o['shape'], norm['object'], o['valid'], threshold)
        sup[o['inst']] = (idx, anchor)
        if g is not None:
            obj[o['inst']] = g
    return parts, obj, sup
