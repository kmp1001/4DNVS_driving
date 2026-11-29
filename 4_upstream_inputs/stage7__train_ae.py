"""Stage-7 controlled runs (copy of stage6/scripts/train_ae.py; added options --variant, --rgb, --lpips-w, --a5000;
without them the stage-6 behaviour). Everything else, including the sample sequence, is unchanged.
G1 multi-scene training (train_ae.py; DGGT has its own train.py) (fixed 1.5 m grid, 9 children per cell, parent-local decoder attention).
usage: train_ae.py CACHE_ROOT OUT [--steps 10000] [--val-every 1000]
Step s (deterministic in (SEED, s), so a resumed run sees the same sequence): mode uniform in mono/3view/6view, then a
training chunk uniform among those usable for that mode; 4 target views:
  mono, 3view: 2 input-camera keyframes, 1 input-camera mid-interval sweep, 1 non-input camera (reliable region, >= 2 frames)
  6view:       3 keyframes, 1 sweep
A view is a candidate only if its supervision region has >= MIN_PX pixels. A chunk without any non-input candidate gives a
3-target step (logged as n_targets). Region: static_eval (input cameras), static_eval and reliable (non-input).
Loss over the pooled region pixels of the step: L1 + 0.05 LPIPS(alex, spatial) + 0.1 |D - lidar| / lidar (keyframe
LiDAR < 80 m inside the region). AdamW 3e-4, wd 0.01, 500 warmup steps, cosine to 3e-5, grad clip 1.0, fp32.
Activation checkpointing (memory only, same results): none in mono / 3view; in 6view encoder and decoder are decided per
sample from OUT-independent results/memory_policy.json (written by steptest.py: peak reserved memory of each of the four
(encoder, decoder) settings as a linear function of fine and coarse tokens; the first setting in the order none,
decoder, encoder, both whose predicted peak fits the budget).
The logged grad_norm is the total norm BEFORE clipping. Warnings go to OUT/WARNINGS.md. Stops (writes OUT/STOP.md,
exit code 3; a rerun refuses to continue while the file exists) on:
  non-finite loss, gradient norm or validation metric: immediately;
  persistent gradient increase: checked every 200 steps from step 2000 on the (non-overlapping) last 200 steps, per mode:
    median norm > GRAD_HIGH x that mode's median of steps 501-1500 in two consecutive checks (one exceedance, or a
    median below 1/GRAD_HIGH x the baseline, only warns);
  validation degradation, per mode (mean over its target kinds) and per metric, from the validation at step 2000: PSNR more
    than DROP_PSNR dB below, or LPIPS more than RISE_LPIPS above, the best earlier validation. First time: warning and full
    checkpoint warn_<step>.pt; the same mode and metric at the next validation as well: stop.
OOM raises as usual. Nothing in the model, loss or data is changed automatically."""
import argparse, glob, math, shutil
from torchvision.utils import save_image
from torch.utils.data import DataLoader, Dataset
import sys
sys.path.append('/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage6/scripts')
from build_cache import INPUT_CAMS, NON_INPUT
from model import *

SEED, MIN_PX, N_VAL = 0, 2000, 16
LR, LR_END, WARMUP, WD, CLIP = 3e-4, 3e-5, 500, 0.01, 1.0
MODE_NAMES = ['mono', '3view', '6view']
GRAD_HIGH, DROP_PSNR, RISE_LPIPS = 10.0, 1.0, 0.05


def manifests(root, split):
    out = [json.load(open(p)) for p in sorted(glob.glob(f'{root}/*/c[0-9]/manifest.json') + glob.glob(f'{root}/*/c[0-9][0-9]/manifest.json'))]
    return [m for m in out if m['split'] == split]


def candidates(man, mode):
    """target indices by kind: 'kf', 'sweep' (input cameras), 'noninput'."""
    out = dict(kf=[], sweep=[], noninput=[])
    for i, s in enumerate(man['targets']):
        if s['c'] in INPUT_CAMS[mode]:
            if s['static_px'] >= MIN_PX:
                out['kf' if s['t'] < 500 else 'sweep'].append(i)
        elif s[f'{mode}_ge2'] >= MIN_PX:
            out['noninput'].append(i)
    return out


def load_sample(root, man, mode, picks, rgb=False):
    """CPU tensors of one (chunk, mode) and the picked target views [(kind, index)]."""
    d = f"{root}/{man['scene']}/c{man['chunk']}"
    dino = torch.load(f'{d}/dino.pt', mmap=True)
    cams = INPUT_CAMS[mode]
    keep = torch.zeros_like(dino)
    keep[:, cams] = dino[:, cams]                                 # read only the images of this mode
    groups = {g: torch.load(f'{d}/{g}.pt') for g in MODES[mode]}
    T = torch.load(f'{d}/targets.pt', mmap=True)
    if rgb:                                       # exact input images = the cached keyframe targets of the input views
        for g in groups.values():
            g['rgb'] = torch.stack([T['image'][T['keys'].index(tuple(v))] for v in g['views']])
    views = []
    for kind, i in picks:
        t, c = T['keys'][i]
        mask = torch.from_numpy(np.unpackbits(T['static'][i].numpy(), count=H_ * W_).reshape(H_, W_).astype(bool))
        if kind == 'noninput':
            mask &= T[f'reliable_{mode}'][T[f'reliable_{mode}_targets'].index(i)] >= 2
        lidar = torch.zeros(H_ * W_)
        lidar[T['lidar_idx'][i].long()] = T['lidar_z'][i]
        views.append(dict(kind=kind, t=t, c=c, gt=T['image'][i].clone(), mask=mask, lidar=lidar.reshape(H_, W_),
                          w2c=T['w2c'][i].clone(), K=T['K'][i].clone()))
    return dict(scene=man['scene'], chunk=man['chunk'], mode=mode, cache=(keep, groups), nb=torch.load(f'{d}/knn_{mode}.pt'),
                views=views, usable=man['usable'][mode], tokens=man['tokens'][mode])


class Steps(Dataset):
    def __init__(self, root, rgb=False):
        self.root, self.man, self.rgb = root, manifests(root, 'train'), rgb
        self.pool = {m: [x for x in self.man if x['usable'][m]] for m in MODE_NAMES}

    def __getitem__(self, step):
        rng = np.random.default_rng([SEED, step])
        mode = MODE_NAMES[rng.integers(3)]
        man = self.pool[mode][rng.integers(len(self.pool[mode]))]
        cand = candidates(man, mode)
        want = dict(kf=3, sweep=1) if mode == '6view' else dict(kf=2, sweep=1, noninput=1)
        picks = []
        for kind, n in want.items():
            if kind == 'noninput' and not cand[kind]:
                continue
            picks += [(kind, int(i)) for i in rng.choice(cand[kind], n, replace=False)]
        return load_sample(self.root, man, mode, picks, self.rgb)


def val_samples(root, chunks):
    """fixed targets of validation chunks: mono/3view 8 keyframes + 4 sweeps + 4 non-input, 6view 12 + 4."""
    for man in chunks:
        for mode in MODE_NAMES:
            cand = candidates(man, mode)
            want = dict(kf=12, sweep=4) if mode == '6view' else dict(kf=8, sweep=4, noninput=4)
            rng = np.random.default_rng([SEED, man['chunk'], int(man['scene'][4:]), MODE_NAMES.index(mode)])
            picks = [(kind, int(i)) for kind, n in want.items() for i in sorted(rng.choice(cand[kind], min(n, len(cand[kind])), replace=False))]
            yield man, mode, picks


POLICY_PATH = f'{S6}/results/memory_policy.json'
SETTINGS = [(False, False), (False, True), (True, False), (True, True)]        # (encoder, decoder), fastest first
_policy = []
A5000 = {'mono': (False, False), '3view': (True, True), '6view': (True, True)}   # fixed (encoder, decoder) on 24 GB
CFG = dict(ckpt=None, lpips_w=0.05)


def predicted(policy, setting, tokens):
    c = policy['fit'][''.join('c' if x else '-' for x in setting)]
    return c['const'] + c['fine'] * tokens['fine'] + c['g1'] * tokens['g1'] + c['residual']


def choose(policy, tokens):
    return next((x for x in SETTINGS if predicted(policy, x, tokens) <= policy['budget_gb']), SETTINGS[-1])


def forward(net, scenes, s, ckpt=None):
    """ckpt: (encoder, decoder) activation checkpointing; None = the training policy (none without gradients)."""
    if ckpt is None:
        ckpt = (False, False)
        if torch.is_grad_enabled() and CFG['ckpt']:
            ckpt = CFG['ckpt'][s['mode']]
        elif torch.is_grad_enabled() and s['mode'] == '6view':
            if not _policy:
                _policy.append(json.load(open(POLICY_PATH)))
            ckpt = choose(_policy[0], s['tokens'])
    if s['scene'] not in scenes:
        scenes[s['scene']] = Scene6(s['scene'])
    d = build(scenes[s['scene']], s['chunk'], s['mode'], s['cache'], nb=s['nb'])
    coarse = coarse_of(d, net.cfg['cell']) if net.cfg else None
    z, anchor = net.encode(d, coarse, ckpt=ckpt[0])
    g, _ = net.decode(z, anchor, ckpt=ckpt[1])
    return g, dict(points=d['points'], fine=len(d['cnt']), tokens=len(z), ckpt_encoder=ckpt[0], ckpt_decoder=ckpt[1])


def stack(views, k):
    return torch.stack([v[k] for v in views]).cuda(non_blocking=True)


def losses(M, g, views):
    img, depth, _ = render(g, stack(views, 'w2c'), stack(views, 'K'), H_, W_)
    gt, m, lid = stack(views, 'gt').float() / 255, stack(views, 'mask'), stack(views, 'lidar')
    l1 = ((img - gt).abs().mean(1) * m).sum() / m.sum()
    comp = torch.where(m[:, None], img, gt)
    lp = (M.lp_map(comp * 2 - 1, gt * 2 - 1)[:, 0] * m).sum() / m.sum()
    dm = m & (lid > 0) & (lid < 80)
    dep = ((depth[dm] - lid[dm]).abs() / lid[dm]).mean()
    with torch.no_grad():
        mse = (((img.clamp(0, 1) - gt) ** 2).mean(1) * m).sum((1, 2)) / m.sum((1, 2))
        psnr = float((-10 * torch.log10(mse + 1e-12)).mean())
    return l1 + CFG['lpips_w'] * lp + 0.1 * dep, dict(l1=float(l1.detach()), lpips=float(lp.detach()), depth=float(dep.detach()), psnr=psnr)


@torch.no_grad()
def validate(M, net, root, scenes, chunks, path, save_images):
    rows = []
    for man, mode, picks in val_samples(root, chunks):
        s = load_sample(root, man, mode, picks, net.use_rgb)
        g, info = forward(net, scenes, s)
        for n, v in enumerate(s['views']):
            gt = v['gt'].cuda().float() / 255
            mask = v['mask'].cuda()
            img, depth, alpha = render(g, v['w2c'].cuda()[None], v['K'].cuda()[None], H_, W_)
            img = img[0].clamp(0, 1)
            comp = torch.where(mask[None], img, gt)
            r = M.masked(comp, gt, dict(region=mask), alpha[0])['region']
            lid = v['lidar'].cuda()
            dm = mask & (lid > 0) & (lid < 80)
            if dm.any():
                ratio = torch.maximum(depth[0][dm] / lid[dm].clamp(min=1e-3), lid[dm] / depth[0][dm].clamp(min=1e-3))
                r.update(absrel=float(((depth[0][dm] - lid[dm]).abs() / lid[dm]).mean()), delta125=float((ratio < 1.25).float().mean()), lidar_px=int(dm.sum()))
            rows.append(dict(scene=man['scene'], chunk=man['chunk'], mode=mode, reliable=s['usable'], kind=v['kind'], t=v['t'], c=v['c'], **r, **info))
            if save_images and n in (0, 8, 12):
                save_image(torch.cat([gt, img, comp], 2), f"{save_images}/{man['scene']}_c{man['chunk']}_{mode}_{v['kind']}_{v['t']}_{v['c']}.png")
        del g
    summary = {}
    for mode in MODE_NAMES:
        for kind in ['kf', 'sweep', 'noninput']:
            x = [r for r in rows if r['mode'] == mode and r['kind'] == kind and r['reliable']]
            if x:
                summary[f'{mode}/{kind}'] = dict(n=len(x), **{k: float(np.mean([r[k] for r in x if k in r])) for k in
                                                              ['psnr', 'ssim', 'lpips', 'coverage', 'absrel', 'delta125'] if any(k in r for r in x)})
    unreliable = sorted({(r['scene'], r['chunk'], r['mode']) for r in rows if not r['reliable']})
    json.dump(dict(summary=summary, unreliable_excluded_from_summary=unreliable, rows=rows), open(path, 'w'))
    for k, v in summary.items():
        print('val', k, {a: round(b, 4) for a, b in v.items()}, flush=True)


def stop(out, reason):
    open(f'{out}/STOP.md', 'w').write(reason + '\n')
    print('STOP:', reason, flush=True)
    sys.exit(3)


def logged(out, first, last):
    """{step: record} of log.jsonl in [first, last]; a step repeated after a resume keeps its last record."""
    R = (json.loads(x) for x in open(f'{out}/log.jsonl'))
    return {r['step']: r for r in R if first <= r['step'] <= last}


def warn(out, text):
    open(f'{out}/WARNINGS.md', 'a').write(text + '\n')
    print('WARNING:', text, flush=True)


def check_val(out, step, every):
    """validation degradation: warn (and keep a full checkpoint) the first time, stop at two consecutive validations."""
    per = {}
    for p in glob.glob(f'{out}/val/step_*.json'):
        s = int(p.rsplit('_', 1)[1][:-5])
        S = json.load(open(p))['summary']
        per[s] = {(m, k): float(np.mean([v[k] for n, v in S.items() if n.startswith(m + '/')])) for m in MODE_NAMES for k in ['psnr', 'lpips']}
    if not all(np.isfinite(v) for v in per[step].values()):
        stop(out, f'non-finite validation metric at step {step}: {per[step]}')

    def degraded(at):
        out_ = {}
        if at < 2000 or at not in per:
            return out_
        for key, now in per[at].items():
            before = [per[s][key] for s in per if s < at]
            if not before:
                continue
            best = max(before) if key[1] == 'psnr' else min(before)
            if (now < best - DROP_PSNR) if key[1] == 'psnr' else (now > best + RISE_LPIPS):
                out_[key] = f'{key[0]} {key[1]} {now:.4f} at step {at} (best earlier {best:.4f})'
        return out_

    now, last = degraded(step), degraded(step - every)
    both = [now[k] + '; previous: ' + last[k] for k in now if k in last]
    if now:
        warn(out, f'validation degradation at step {step}: ' + '; '.join(now.values()))
        shutil.copy(f'{out}/latest.pt', f'{out}/warn_{step}.pt')
    if both:
        stop(out, f'validation degradation in two consecutive validations at step {step}: ' + ' | '.join(both))


def check_grad(out, step):
    """per mode, pre-clip norm: median of the last 200 steps against the median of steps 501-1500."""
    base = logged(out, 501, 1500)
    now, last = logged(out, step - 199, step), logged(out, step - 399, step - 200)
    for m in MODE_NAMES:
        b = [r['grad_norm'] for r in base.values() if r['mode'] == m]
        x = [r['grad_norm'] for r in now.values() if r['mode'] == m]
        y = [r['grad_norm'] for r in last.values() if r['mode'] == m]
        if not b or not x:
            continue
        b, x = float(np.median(b)), float(np.median(x))
        text = f'{m} gradient norm at step {step}: median of the last 200 steps {x:.4g}, baseline (501-1500) {b:.4g}'
        if x > GRAD_HIGH * b:
            if step - 200 >= 2000 and y and float(np.median(y)) > GRAD_HIGH * b:
                stop(out, 'persistent gradient increase, two consecutive checks: ' + text)
            warn(out, text)
        elif x < b / GRAD_HIGH:
            warn(out, text)


def run_validation(M, net, root, scenes, chunks, out, step, every):
    t = time.time()
    R = list(logged(out, step - every + 1, step).values())
    train = {}
    for m in MODE_NAMES:
        x = [r for r in R if r['mode'] == m]
        if x:
            gn = np.array([r['grad_norm'] for r in x])                      # pre-clip
            train[m] = {k: float(np.mean([r[k] for r in x])) for k in ['l1', 'lpips', 'depth', 'psnr', 't_step', 't_data']} | dict(
                grad_norm_median=float(np.median(gn)), grad_norm_p90=float(np.percentile(gn, 90)), grad_norm_max=float(gn.max()),
                clipped_share=float((gn > CLIP).mean()), steps=len(x), peak_gb=max(r['peak_gb'] for r in x))
    json.dump(train, open(f'{out}/val/train_{step}.json', 'w'), indent=1)
    for m, v in train.items():
        print('train', step, m, {a: round(b, 4) for a, b in v.items()}, flush=True)
    os.makedirs(f'{out}/val/img_{step}', exist_ok=True)
    validate(M, net, root, scenes, chunks, f'{out}/val/step_{step}.tmp', f'{out}/val/img_{step}')
    os.replace(f'{out}/val/step_{step}.tmp', f'{out}/val/step_{step}.json')
    print(f'validation at {step}: {time.time() - t:.0f}s', flush=True)
    check_val(out, step, every)


def lr_factor(step, total):
    if step < WARMUP:
        return (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, total - WARMUP)
    return (LR_END + (LR - LR_END) * 0.5 * (1 + math.cos(math.pi * min(p, 1)))) / LR


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--partial', action='store_true', help='smoke test on a partly built cache')
    ap.add_argument('--variant', default='G1', choices=['G0', 'G1', 'G2'])
    ap.add_argument('--rgb', action='store_true')
    ap.add_argument('--lpips-w', type=float, default=0.05)
    ap.add_argument('--a5000', action='store_true', help='fixed activation checkpointing for 24 GB cards')
    A = ap.parse_args()
    CFG.update(ckpt=A5000 if A.a5000 else None, lpips_w=A.lpips_w)
    os.makedirs(f'{A.out}/val', exist_ok=True)
    if os.path.exists(f'{A.out}/STOP.md'):
        sys.exit(f'{A.out}/STOP.md exists: ' + open(f'{A.out}/STOP.md').read())
    data = Steps(A.root, A.rgb)
    val = manifests(A.root, 'val')
    assert A.partial or (len(data.man) == 152 and len(val) == 37), (len(data.man), len(val))
    fixed = []                                           # one fixed chunk per val scene: first with every mode usable, else first
    for sc in sorted({m['scene'] for m in val}):
        x = sorted([m for m in val if m['scene'] == sc], key=lambda m: m['chunk'])
        fixed.append(next((m for m in x if all(m['usable'].values())), x[0]))
    torch.manual_seed(SEED)
    net = SceneAE(A.variant, 'local', rgb=A.rgb).cuda()
    M = Metrics()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, A.steps))
    start = 0
    if os.path.exists(f'{A.out}/latest.pt'):
        c = torch.load(f'{A.out}/latest.pt')
        assert c['steps'] == A.steps
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch']); start = c['step']
    json.dump(dict(args=vars(A), lr=LR, lr_end=LR_END, warmup=WARMUP, wd=WD, clip=CLIP, seed=SEED, min_px=MIN_PX,
                   params=sum(p.numel() for p in net.parameters()), gpu=torch.cuda.get_device_name(),
                   train_chunks={m: len(v) for m, v in data.pool.items()}, val_fixed=[(m['scene'], m['chunk']) for m in fixed]),
              open(f'{A.out}/config.json', 'w'), indent=1)
    loader = DataLoader(data, batch_size=None, sampler=range(start, A.steps), num_workers=3, prefetch_factor=2, pin_memory=True, collate_fn=lambda x: x)
    scenes = {}
    log = open(f'{A.out}/log.jsonl', 'a')
    print(f'resumed at step {start}' if start else f'new run: model, optimiser, scheduler initialised from scratch (seed {SEED}), step 0', flush=True)
    if start and start % A.val_every == 0 and not os.path.exists(f'{A.out}/val/step_{start}.json'):
        run_validation(M, net, A.root, scenes, fixed, A.out, start, A.val_every)      # interrupted during validation
    t_prev = time.time()
    for step, s in enumerate(loader, start + 1):
        t_data = time.time() - t_prev
        torch.cuda.reset_peak_memory_stats()
        g, info = forward(net, scenes, s)
        loss, parts = losses(M, g, s['views'])
        where = (step, s['scene'], s['chunk'], s['mode'], parts)
        if not torch.isfinite(loss):
            stop(A.out, f'non-finite loss at {where}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        if not torch.isfinite(gn):
            stop(A.out, f'non-finite gradient norm at {where}')
        lr = opt.param_groups[0]['lr']
        opt.step(); sch.step()
        del g, loss
        torch.cuda.synchronize()
        now = time.time()
        rec = dict(step=step, mode=s['mode'], scene=s['scene'], chunk=s['chunk'], n_targets=len(s['views']), lr=lr, grad_norm=float(gn),
                   t_step=now - t_prev, t_data=t_data, peak_gb=torch.cuda.max_memory_allocated() / 2**30, **parts, **info)
        log.write(json.dumps(rec) + '\n'); log.flush()
        if step % 100 == 0 or step <= 10:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        if step % 200 == 0 or step == A.steps:
            torch.save(dict(step=step, steps=A.steps, model=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict()), f'{A.out}/latest.tmp')
            os.replace(f'{A.out}/latest.tmp', f'{A.out}/latest.pt')
        if step >= 2000 and step % 200 == 0:
            check_grad(A.out, step)
        if step % A.val_every == 0 or step == A.steps:
            torch.save(net.state_dict(), f'{A.out}/model_{step}.pt')
            run_validation(M, net, A.root, scenes, fixed, A.out, step, A.val_every)
        t_prev = time.time()
    if not os.path.exists(f'{A.out}/val/final_all_chunks.json'):
        validate(M, net, A.root, scenes, val, f'{A.out}/val/final_all_chunks.json', None)
    print('training done')
