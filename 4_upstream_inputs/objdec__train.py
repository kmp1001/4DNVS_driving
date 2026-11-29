"""Train ONE Object Decoder: a copy of the frozen G0 Gaussian head (mlp 128-256-256-16x14); everything else frozen.
usage: train.py --smoke | train.py --lambda-s L
Sample (deterministic in the step): 4 vehicle samples; for each: distance bin (<15, 15-30, >=30 m) uniform -> vehicle
instance uniform in the bin -> mode (mono / multi) uniform among available -> input (cur / cross) uniform -> chunk
uniform; up to 4 targets of that chunk: 2 source keyframes + 2 held-out views (other cameras / mid sweeps), filled from
the other set if one is short.
Render the object alone at the target camera and box pose; comp = C + (1 - alpha) b with a random uniform colour b per
target (so colour cannot compensate missing opacity). Per target:
  L_RGB   mean |comp - GT| over the reliable foreground pixels
  L_LPIPS spatial LPIPS(alex) of where(fg, comp, GT) vs GT, averaged over fg
  L_sil   0.5 (mean_fg (1 - alpha) + mean_bg alpha)          (fg / bg: common.supervision_masks; the rest is ignored)
  loss = L_RGB + 0.05 L_LPIPS + lambda_s L_sil, averaged over the targets of a sample, then over the 4 samples.
AdamW lr 3e-4 (weight decay 0.01), 200 warmup steps then constant, grad clip 1.0, fp32.
Validation every 500 steps on the fixed 12 other validation vehicles. 3000 steps; continued to 5000 only if the mean
validation LPIPS fell by >= 0.002 or PSNR rose by >= 0.05 dB from step 2500 to 3000."""
import argparse, copy, glob, math
from common import *
from torch.utils.data import DataLoader, Dataset

BATCH, LR, WARMUP = 4, 3e-4, 200


def unpack1(x):
    return torch.from_numpy(np.unpackbits(x.numpy(), count=H_ * W_).reshape(H_, W_).astype(bool))


def load_index(split):
    out = []
    for p in sorted(glob.glob(f'{CACHE}/{split}/*.pt')):
        d = torch.load(p)
        name = os.path.basename(p)[:-3]
        scene, k = name.rsplit('_c', 1)
        for s in d['samples']:
            out.append(dict(s, scene=scene, chunk=int(k), targets=d['targets'][s['inst']]))
    return out


def target_data(s, picks):
    T = torch.load(f"{ROOT}/{s['scene']}/c{s['chunk']}/targets.pt", mmap=True)
    out = []
    for x in picks:
        out.append(dict(x, image=T['image'][T['keys'].index((x['t'], x['c']))].clone(), fg=unpack1(x['fg']), bg=unpack1(x['bg']), mask=unpack1(x['mask']),
                        held=not (x['t'] < 500 and (x['t'], x['c']) in s['source'])))
    return out


def split_targets(s):
    src = [x for x in s['targets'] if x['t'] < 500 and (x['t'], x['c']) in s['source']]
    return src, [x for x in s['targets'] if not (x['t'] < 500 and (x['t'], x['c']) in s['source'])]


class Steps(Dataset):
    def __init__(self, samples):
        self.tree = {}
        for s in samples:
            b = 0 if s['distance'] < 15 else 1 if s['distance'] < 30 else 2
            self.tree.setdefault(b, {}).setdefault((s['scene'], s['inst']), {}).setdefault(s['mode'], {}).setdefault(s['input'], []).append(s)

    def __getitem__(self, step):
        rng = np.random.default_rng([0, step])
        pick = lambda d: d[sorted(d)[rng.integers(len(d))]]
        out = []
        for _ in range(BATCH):
            lst = pick(pick(pick(pick(self.tree))))
            s = lst[rng.integers(len(lst))]
            a, b = split_targets(s)
            a = [a[j] for j in rng.permutation(len(a))]
            b = [b[j] for j in rng.permutation(len(b))]
            picks = a[:2] + b[:2]
            picks += (a[2:] + b[2:])[:4 - len(picks)]
            out.append(dict(code=s['code'], anchor=s['anchor'], targets=target_data(s, picks), mode=s['mode'], input=s['input'], distance=s['distance']))
        return out


def val_set():
    out = []
    for n, s in enumerate(load_index('val')):
        a, b = split_targets(s)
        rng = np.random.default_rng([1, n])
        picks = [a[j] for j in sorted(rng.permutation(len(a))[:4])] + [b[j] for j in sorted(rng.permutation(len(b))[:4])]
        out.append(dict(code=s['code'], anchor=s['anchor'], targets=target_data(s, picks), mode=s['mode'], input=s['input'], inst=s['inst']))
    return out


def render_targets(decoder, mu, V, s):
    z = mu + s['code'].cuda() @ V.T
    g = vehicle_gaussians(decoder, z, s['anchor'].cuda())
    for x in s['targets']:
        img, _, alpha = render(place(g, x['R'].cuda(), x['co'].cuda()), x['w2c'].cuda()[None], x['K'].cuda()[None], H_, W_)
        yield x, img[0], alpha[0]


def losses(M, decoder, mu, V, batch):
    """-> per-target tensors l1, sil and the images for one batched LPIPS call; weights make each sample count equally."""
    l1, sil, comps, gts, fgs, w = [], [], [], [], [], []
    for s in batch:
        for x, img, alpha in render_targets(decoder, mu, V, s):
            gt, fg, bg = x['image'].cuda().float() / 255, x['fg'].cuda(), x['bg'].cuda()
            comp = img + (1 - alpha) * torch.rand(3, 1, 1, device='cuda')
            l1.append((comp - gt).abs().mean(0)[fg].mean())
            sil.append(0.5 * ((1 - alpha)[fg].mean() + (alpha[bg].mean() if bg.any() else alpha.sum() * 0)))
            comps.append(torch.where(fg[None], comp, gt)); gts.append(gt); fgs.append(fg)
            w.append(1 / (len(s['targets']) * len(batch)))
    comps, gts, fgs = torch.stack(comps), torch.stack(gts), torch.stack(fgs)
    lm = M.lp_map(comps * 2 - 1, gts * 2 - 1)[:, 0]
    lp = (lm * fgs).sum((1, 2)) / fgs.sum((1, 2))
    w = torch.tensor(w, device='cuda')
    return (torch.stack(l1) * w).sum(), (lp * w).sum(), (torch.stack(sil) * w).sum()


@torch.no_grad()
def validate(M, decoder, mu, V, data):
    rows = []
    for n, s in enumerate(data):
        for x, img, alpha in render_targets(decoder, mu, V, s):
            gt, m, bg = x['image'].cuda().float() / 255, x['mask'].cuda(), x['bg'].cuda()
            comp = torch.where(m[None], (img + (1 - alpha) * 0.5).clamp(0, 1), gt)
            sil = alpha >= 0.5
            rows.append(dict(sample=n, mode=s['mode'], input=s['input'], held=x['held'], psnr=float(-10 * torch.log10(((comp - gt) ** 2).mean(0)[m].mean() + 1e-12)),
                             lpips=float(M.lp_map(comp[None] * 2 - 1, gt[None] * 2 - 1)[0, 0][m].mean()), coverage=float(sil[m].float().mean()),
                             iou=float((sil & m).sum() / (sil | m).sum().clamp(min=1)), bg_alpha=float(alpha[bg].mean()) if bg.any() else 0.0))
    out = {}
    for name, sel in [('all', lambda r: True), ('mono_input', lambda r: r['mode'] == 'mono' and not r['held']), ('mono_held', lambda r: r['mode'] == 'mono' and r['held']),
                      ('multi_input', lambda r: r['mode'] == 'multi' and not r['held']), ('multi_held', lambda r: r['mode'] == 'multi' and r['held'])]:
        x = [r for r in rows if sel(r)]
        per = {}
        for r in x:
            per.setdefault(r['sample'], []).append(r)
        out[name] = {k: float(np.mean([np.mean([r[k] for r in v]) for v in per.values()])) for k in ['psnr', 'lpips', 'coverage', 'iou', 'bg_alpha']} | dict(samples=len(per))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--lambda-s', type=float)
    A = ap.parse_args()
    lam = 0.1 if A.smoke else A.lambda_s
    out = f'{OD}/results/train'
    os.makedirs(out, exist_ok=True)
    samples = load_index('train')
    data = Steps(samples)
    torch.manual_seed(0)
    g0, M = load_g0(), Metrics()
    pca = torch.load(PCA)
    mu, V = pca['mu'].float().cuda(), pca['V'][:, :16].float().cuda()
    decoder = copy.deepcopy(g0.fine.dec).requires_grad_(True)
    params = list(decoder.parameters())
    del g0
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    total, start, history = 20 if A.smoke else 3000, 0, {}
    if not A.smoke and os.path.exists(f'{out}/latest.pt'):
        c = torch.load(f'{out}/latest.pt')
        decoder.load_state_dict(c['decoder']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        start, total, history = c['step'], c['total'], c['history']
    vals = None if A.smoke else val_set()
    if not A.smoke and start == 0:
        history[0] = validate(M, decoder, mu, V, vals)
        print('val 0', json.dumps(history[0]['all']), flush=True)
        json.dump(dict(train_samples=len(samples), train_instances=len({(s['scene'], s['inst']) for s in samples}), val_samples=len(vals),
                       params=sum(p.numel() for p in params), lambda_s=lam, batch=BATCH,
                       by_bin={b: dict(instances=len(v), samples=sum(len(l) for i in v.values() for m in i.values() for l in m.values())) for b, v in data.tree.items()},
                       by_mode_input={f'{m}/{n}': sum(s['mode'] == m and s['input'] == n for s in samples) for m in ['mono', 'multi'] for n in ['cur', 'cross']}),
                  open(f'{out}/config.json', 'w'), indent=1)
    log = open(f"{out}/{'smoke' if A.smoke else 'log'}.jsonl", 'a')
    t0 = time.time()
    step = start
    loader = DataLoader(data, batch_size=None, sampler=range(start, 5000), num_workers=2, prefetch_factor=3, pin_memory=False, collate_fn=lambda x: x)
    for batch in loader:
        if step >= total:
            break
        step += 1
        l1, lp, sil = losses(M, decoder, mu, V, batch)
        terms = dict(l1=l1, lpips_w=0.05 * lp, sil_w=lam * sil)
        rec = dict(step=step, l1=float(l1.detach()), lpips=float(lp.detach()), sil=float(sil.detach()))
        if A.smoke or step % 100 == 0 or step == 1:
            for n, t in terms.items():
                rec[f'grad_{n}'] = float(torch.cat([g.flatten() for g in torch.autograd.grad(t, params, retain_graph=True)]).norm())
        loss = sum(terms.values())
        assert torch.isfinite(loss), rec
        opt.zero_grad(set_to_none=True)
        loss.backward()
        rec['grad_total'] = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        opt.step(); sch.step()
        rec['t'] = time.time() - t0
        log.write(json.dumps(rec) + '\n'); log.flush()
        if A.smoke or step % 100 == 0 or step <= 3:
            print({k: round(v, 5) for k, v in rec.items()}, flush=True)
        if A.smoke:
            continue
        if step % 500 == 0:
            history[step] = validate(M, decoder, mu, V, vals)
            print('val', step, json.dumps(history[step]), flush=True)
            if step == 3000:
                a, b = history[2500]['all'], history[3000]['all']
                if a['lpips'] - b['lpips'] >= 0.002 or b['psnr'] - a['psnr'] >= 0.05:
                    total = 5000
                print('extension rule: lpips', a['lpips'], '->', b['lpips'], 'psnr', a['psnr'], '->', b['psnr'], '=> total', total, flush=True)
            torch.save(dict(step=step, total=total, decoder=decoder.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), history=history), f'{out}/latest.tmp')
            os.replace(f'{out}/latest.tmp', f'{out}/latest.pt')
            torch.save(decoder.state_dict(), f'{out}/decoder_{step}.pt')
            json.dump(history, open(f'{out}/val.json', 'w'), indent=1)
    if A.smoke:
        R = [json.loads(x) for x in open(f'{out}/smoke.jsonl')]
        s = {k: float(np.mean([r[k] for r in R])) for k in R[0] if k.startswith(('l1', 'lpips', 'sil', 'grad'))}
        json.dump(dict(lambda_s=lam, mean_over_20_steps=s, seconds=time.time() - t0), open(f'{OD}/results/smoke.json', 'w'), indent=1)
        print('smoke means', {k: round(v, 5) for k, v in s.items()}, f'{(time.time() - t0) / 20:.3f} s/step')
    else:
        torch.save(decoder.state_dict(), f'{out}/decoder.pt')
        print(f'training done at step {step}, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
