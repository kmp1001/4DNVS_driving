"""Two-stage Gaussian completion pipeline (user 2026-11-29).

Stage 1, Surface Support Completion (deterministic, dense DiT): which voxels carry Gaussians. Output = one logit per
voxel; no offset. Input = the V2 conditions; the 19 latent channels hold the clean real evidence in keep voxels and zero
elsewhere, time fixed at t = 0.
  target of a voxel outside keep (and not padding):
    teacher occupied                                                  positive, weight 1
    else reliable free = teacher free OR LiDAR empty (geo.py)          negative, weight 1
    else (unknown)                                                    negative, weight 0.1   (a support prior)
  loss = per branch sum(w BCE) / sum(w); L = static + 1.0 vehicle. LiDAR is used in these labels only.
Stage 2, Sparse Feature Diffusion (SparseDiT): offset (3) + PCA-16 of every support voxel; keep voxels hold their real
evidence. Rectified flow as TRELLIS (microsoft/TRELLIS, MIT: trellis/trainers/flow_matching, pipelines/samplers/
flow_euler.py), written in this project's time direction (t = 0 noise, t = 1 data; TRELLIS t = 1 - t):
  y_t = t y1 + (s + (1 - s)(1 - t)) e,  velocity target y1 - (1 - s) e,  s = 1e-5
  t = 1 - sigmoid(N(1, 1))   (TRELLIS SLat logit-normal schedule); render steps: the same conditioned on t > 0.5
  sampler: Euler, 25 uniform steps
  training support = keep + teacher occupied (no false-positive voxels, no constructed latent targets)
  loss = per branch confidence-weighted mean FM error over the teacher voxels (static + 1.0 vehicle)
         + 1.0 rendering loss on render steps (L1 + 0.05 LPIPS + 0.1 relative LiDAR depth, flow.render_terms)
Inference: stage-1 support (sigmoid >= 0.5) + keep -> stage-2 sampling -> Gaussians (decoder opacity, no occupancy gate)."""
from flow import *
from geo import EMPTY_DIR
from sparse_dit import SparseDiT

SIGMA_MIN = 1e-5
T_MEAN, T_STD = 1.0, 1.0                       # logit-normal of the TRELLIS time (noise side)
SAMPLE_STEPS = 25
SUPPORT_THRESHOLD = 0.5
WEAK_WEIGHT = 0.1


def grids(s):
    """(branch, grid dict) of the static domain and every vehicle."""
    yield 'static', s
    for o in s['objects']:
        yield 'object', o


def open_voxels(grid, h):
    """voxels that can be completed: outside keep, not padding."""
    m = ~grid['fix'][h]['keep']
    return m & grid['valid'] if 'valid' in grid else m


def load_empty(scene):
    e = torch.load(f'{EMPTY_DIR}/{scene}.pt')
    return dict(lo=e['lo'].cuda(), shape=e['shape'].cuda(), bits=e['bits'].cuda(), objects={i: v.cuda() for i, v in e['objects'].items()})


def attach_empty(s, empty):
    """adds grid['lidar_empty'] [X,Y,Z] to the static domain and every vehicle of an assembled sample."""
    centres = torch.floor(grid_centres(s['lo'], s['shape']) / VOX).long()
    r = centres - empty['lo']
    inside = ((r >= 0) & (r < empty['shape'])).all(1)
    j = ((r[:, 0] * empty['shape'][1] + r[:, 1]) * empty['shape'][2] + r[:, 2])[inside]
    out = torch.zeros(len(centres), dtype=torch.bool, device='cuda')
    out[inside] = ((empty['bits'][j >> 3] >> (7 - (j & 7)).to(torch.uint8)) & 1).bool()
    s['lidar_empty'] = out.reshape(s['shape'].tolist())
    for o in s['objects']:
        o['lidar_empty'] = empty['objects'][o['inst']]
        assert list(o['lidar_empty'].shape) == o['shape'].tolist(), 'object grid mismatch'
    return s


# ------------------------------------------------------------------------------------------------- stage 1: support
def build_geometry(init=None, use_checkpoint=False):
    net = build_model(use_checkpoint)
    if init:
        net.load_state_dict(torch.load(init, map_location='cuda'))
    return net


def geometry_logits(model, s, use_history=True, use_map=True):
    """-> list of logits per grid (static first)."""
    batch = [conditions(s, use_history, use_map)]
    y = s['fix'][use_history]['y_ev'][None]
    yo = [[o['fix'][use_history]['y_ev'] for o in s['objects']]]
    with autocast():
        occ, _, obj = model(batch, y, yo, torch.zeros(1, device='cuda'))
    return [occ[0]] + [o[0] for o in obj[0]]


def support_targets(grid, h):
    """-> (positive, reliable free, weak) bool masks of one grid."""
    cand = open_voxels(grid, h)
    pos = cand & (grid['label'] == 1)
    neg = cand & ~pos & ((grid['label'] == 0) | grid['lidar_empty'])
    return pos, neg, cand & ~pos & ~neg


def geometry_losses(model, s, rng, drop=DROP):
    h, m = rng.random() >= drop, rng.random() >= drop
    logits = geometry_logits(model, s, h, m)
    sums, stats = {}, dict(history=float(h))
    for (branch, grid), x in zip(grids(s), logits):
        pos, neg, weak = support_targets(grid, h)
        w = pos.float() + neg.float() + WEAK_WEIGHT * weak.float()
        bce = F.binary_cross_entropy_with_logits(x, pos.float(), reduction='none')
        a = sums.setdefault(branch, [0.0, 0.0])
        a[0], a[1] = a[0] + (w * bce).sum(), a[1] + w.sum()
        with torch.no_grad():
            on = x >= 0                                            # sigmoid >= 0.5
            for name, mask in [('positive', pos), ('free', neg), ('weak', weak)]:
                stats[f'{branch}_{name}'] = stats.get(f'{branch}_{name}', 0) + int(mask.sum())
                stats[f'{branch}_{name}_on'] = stats.get(f'{branch}_{name}_on', 0) + int((on & mask).sum())
    out = {f'support_{branch}': a / w.clamp(min=1) for branch, (a, w) in sums.items()}
    out['loss'] = out['support_static'] + (LAMBDA_OBJECT * out['support_object'] if 'support_object' in out else 0)
    out['stats'] = stats
    return out


@torch.no_grad()
def predict_support(model, s, use_history=True, threshold=SUPPORT_THRESHOLD):
    """-> bool support per grid (keep included)."""
    logits = geometry_logits(model, s, use_history)
    return [g['fix'][use_history]['keep'] | (open_voxels(g, use_history) & (torch.sigmoid(x) >= threshold)) for (_, g), x in zip(grids(s), logits)]


# ------------------------------------------------------------------------------------------------- stage 2: features
def build_feature(init=None, use_checkpoint=False):
    net = SparseDiT(STATIC_COND + 1, OBJECT_COND + 1, TRAJ_C, use_checkpoint=use_checkpoint).cuda()
    if init:
        net.load_state_dict(torch.load(init, map_location='cuda'))
    return net


def feature_conditions(s, support, use_history, use_map):
    c = conditions(s, use_history, use_map)
    c['static_cond'] = torch.cat([c['static_cond'], support[0][..., None].float()], -1)
    for o, m in zip(c['objects'], support[1:]):
        o['cond'] = torch.cat([o['cond'], m[..., None].float()], -1)
    return c


def feature_forward(model, c, ys, t, support):
    with autocast():
        v, vo = model(c, ys[0], ys[1:], t.reshape(1), support[0], support[1:])
    return [v] + vo


def sample_t(render_step, rng):
    while True:
        t = 1.0 - 1.0 / (1.0 + np.exp(-(rng.standard_normal() * T_STD + T_MEAN)))
        if not render_step or t > 0.5:
            return float(t)


def training_support(grid, h):
    """-> (support = keep + teacher occupied, teacher part outside keep) of one grid. No false-positive voxels are added
    (user 2026-11-29): the mismatch to the predicted support only appears at inference."""
    teacher = open_voxels(grid, h) & (grid['label'] == 1)
    return grid['fix'][h]['keep'] | teacher, teacher


def render_image_loss(M, dec, s, clean, support, norm, use_history):
    """rendering loss of the clean estimates on the support, averaged over the sample's targets."""
    gs = []
    for (branch, grid), y, m in zip(grids(s), clean, support):
        head = dec.static if branch == 'static' else dec.object
        occ = torch.where(m, KEEP_LOGIT, -100.0)
        gs.append(grid_gaussians(dec, head, grid['fix'][use_history], y, occ, grid['lo'], grid['shape'], norm[branch], grid.get('valid'),
                                 threshold=SUPPORT_THRESHOLD, ckpt=True)[0])
    obj = {o['inst']: g for o, g in zip(s['objects'], gs[1:]) if g is not None}
    ctx_static, ctx_obj = context_gaussians(dec, s['context' if use_history else 'context_cur'])
    losses = []
    for t in s['targets']:
        parts = ([gs[0]] if gs[0] is not None else []) + ctx_static
        flags = [p[0].new_zeros(len(p[0])) for p in parts]
        for i, g in {**ctx_obj, **obj}.items():
            if t['poses'].get(i) is not None:
                parts.append(place(g, *t['poses'][i]))
                flags.append(g[0].new_full((len(g[0]),), float(i in obj)))
        losses.append(render_terms(M, merge(parts), torch.cat(flags), t)[0])
    return torch.stack(losses).mean()


def feature_losses(model, dec, M, s, norm, rng, generator, render_step, drop=DROP):
    h, m = rng.random() >= drop, rng.random() >= drop
    t = torch.tensor(sample_t(render_step, rng), device='cuda')
    a = SIGMA_MIN + (1 - SIGMA_MIN) * (1 - t)
    support, teachers, ys, targets = [], [], [], []
    for branch, grid in grids(s):
        sup, teacher = training_support(grid, h)
        fix = grid['fix'][h]
        e = torch.randn(grid['y'].shape, device='cuda', generator=generator)
        y1 = torch.where(teacher[..., None], (grid['y'] - norm[branch]['y_mean']) / norm[branch]['y_std'], 0.0)
        yt = torch.where(sup[..., None], t * y1 + a * e, 0.0)
        ys.append(torch.where(fix['keep'][..., None], fix['y_ev'], yt))
        targets.append(y1 - (1 - SIGMA_MIN) * e)
        support.append(sup)
        teachers.append(teacher)
    vel = feature_forward(model, feature_conditions(s, support, h, m), ys, t, support)
    sums, stats = {}, dict(t=float(t), history=float(h))
    for (branch, grid), v, target, teacher, sup in zip(grids(s), vel, targets, teachers, support):
        w = grid['weight'] * teacher
        err = (v - target).pow(2).mean(-1)
        x = sums.setdefault(branch, [0.0, 0.0])
        x[0], x[1] = x[0] + (w * err).sum(), x[1] + w.sum()
        stats[f'{branch}_teacher'] = stats.get(f'{branch}_teacher', 0) + int(teacher.sum())
        stats[f'{branch}_support'] = stats.get(f'{branch}_support', 0) + int(sup.sum())
    out = {f'fm_{branch}': x / w.clamp(min=1) for branch, (x, w) in sums.items()}
    out['loss'] = out['fm_static'] + (LAMBDA_OBJECT * out['fm_object'] if 'fm_object' in out else 0)
    if render_step and s['targets']:
        clean = [(1 - SIGMA_MIN) * y + a * v for y, v in zip(ys, vel)]
        out['render'] = render_image_loss(M, dec, s, clean, support, norm, h)
        out['loss'] = out['loss'] + LAMBDA_RENDER * out['render']
    out['stats'] = stats
    return out


@torch.no_grad()
def sample_features(model, s, support, seed, steps=SAMPLE_STEPS, use_history=True, use_map=True):
    """Euler from noise on the support; keep voxels hold their evidence. -> result dict of flow.completed_scene (pseudo
    occupancy: KEEP_LOGIT on the support, -100 outside, so exactly the support is decoded, with the decoder opacity)."""
    g = torch.Generator('cuda').manual_seed(seed)
    fixes = [grid['fix'][use_history] for _, grid in grids(s)]
    ys = [torch.where(m[..., None], torch.randn(*m.shape, Y_C, device='cuda', generator=g), 0.0) for m in support]
    hold = lambda: [torch.where(f['keep'][..., None], f['y_ev'], y) for y, f in zip(ys, fixes)]
    c = feature_conditions(s, support, use_history, use_map)
    for i in range(steps):
        ys = hold()
        vel = feature_forward(model, c, ys, torch.tensor(i / steps, device='cuda'), support)
        ys = [torch.where(m[..., None], y + v / steps, 0.0) for y, v, m in zip(ys, vel, support)]
    ys = hold()
    occ = [torch.where(m, KEEP_LOGIT, -100.0) for m in support]
    return dict(y=ys[0], occ=occ[0], objects=list(zip(ys[1:], occ[1:])), use_history=use_history)
