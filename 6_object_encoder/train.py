"""Joint training of the vehicle Object Encoder (G0 point-layer copy) and the Object Decoder.
  torchrun --standalone --nproc_per_node=N train.py --steps 10000          (N in {1, 2, 4, 8})
  ... train.py --bench                                                      (step time and memory, 60 steps)
Same sampling, targets and loss as the Object-Decoder training (objdec/scripts/train.py): GLOBAL batch 4 vehicle
samples per step for every N (split over the ranks; N = 8 splits the 4 targets of a sample over two ranks), up to 4
targets each, L1 + 0.05 LPIPS + 0.1 silhouette on a random-colour composite (colour seeded by step, sample, target, so
the optimisation does not depend on N). AdamW (weight decay 0.01), encoder lr 1e-4, decoder lr 3e-4, 200 warmup steps,
gradient clip 1.0 over all trained parameters, fp32.
Every 1000 steps (and at step 0): fixed 78 validation samples and fixed 78 training samples (same two sets as before).
BEST checkpoint = lowest validation LPIPS (all targets). No automatic extension. All data live in GPU memory."""
import argparse, glob, math
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from objenc import *

BATCH, WARMUP, LR_ENC, LR_DEC, EVAL_EVERY = 4, 200, 1e-4, 3e-4, 1000


def unpack_gpu(p):
    """np.packbits (big endian) on the GPU -> bool [H,W]."""
    shifts = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    return ((p[:, None] >> shifts) & 1).flatten()[:H_ * W_].reshape(H_, W_).bool()


def load_split(split):
    out, nbytes = [], 0
    for path in sorted(glob.glob(f'{DATA}/{split}/*.pt')):
        d = torch.load(path)
        scene, k = os.path.basename(path)[:-3].rsplit('_c', 1)

        def gpu(x):
            nonlocal nbytes
            nbytes += x.numel() * x.element_size()
            return x.cuda()
        views = {key: {n: gpu(x) for n, x in v.items()} for key, v in d['views'].items()}
        images = {key: gpu(x) for key, x in d['images'].items()}
        targets = {i: [dict(t=x['t'], c=x['c'], R=x['R'].cuda(), co=x['co'].cuda(), w2c=x['w2c'].cuda(), K=x['K'].cuda(), mask=gpu(x['mask']), fg=gpu(x['fg']),
                            bg=gpu(x['bg']), image=images[(x['t'], x['c'])]) for x in v] for i, v in d['targets'].items() if any(s['inst'] == i for s in d['samples'])}
        for s in d['samples']:
            out.append(dict(inst=s['inst'], mode=s['mode'], input=s['input'], distance=s['distance'], source=s['source'], scene=scene, chunk=int(k),
                            views=[views[key] for key in s['view_keys']], vid=gpu(s['vid']).long(), anchor=gpu(s['anchor']), nb=gpu(s['nb']).long(),
                            code_g0=s['code_g0'].cuda(), targets=targets[s['inst']]))
    return out, nbytes


def split_targets(s):
    source = {tuple(x) for x in s['source']}
    inside = lambda x: x['t'] < 500 and (x['t'], x['c']) in source
    return [x for x in s['targets'] if inside(x)], [x for x in s['targets'] if not inside(x)]


class Sampler:
    def __init__(self, samples):
        self.tree = {}
        for s in samples:
            b = 0 if s['distance'] < 15 else 1 if s['distance'] < 30 else 2
            self.tree.setdefault(b, {}).setdefault((s['scene'], s['inst']), {}).setdefault(s['mode'], {}).setdefault(s['input'], []).append(s)

    def step(self, step):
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
            out.append((s, picks))
        return out


def fixed_set(samples, which):
    """the fixed validation set ('val': all 78) / training metric set ('train': 78 samples, seed 3)."""
    index = range(len(samples)) if which == 'val' else np.random.default_rng(3).permutation(len(samples))[:78]
    seed = 1 if which == 'val' else 3
    out = []
    for n, j in enumerate(index):
        a, b = split_targets(samples[j])
        rng = np.random.default_rng([seed, n])
        picks = [a[i] for i in sorted(rng.permutation(len(a))[:4])] + [b[i] for i in sorted(rng.permutation(len(b))[:4])]
        out.append((samples[j], picks))
    return out


def gaussians_of(model, s):
    z = model.encode(s['views'], s['vid'], s['anchor'], s['nb'])
    return model.gaussians(model.code(z), s['anchor'])


class Step(nn.Module):
    def __init__(self, model, M):
        super().__init__()
        self.model, self.M = model, M

    def forward(self, jobs, step):
        """jobs of this rank: (sample position b, sample, [(target position j, target)], targets of the sample)."""
        l1, sil, comps, gts, fgs, w = [], [], [], [], [], []
        for b, s, targets, n in jobs:
            g = gaussians_of(self.model, s)
            for j, x in targets:
                img, _, alpha = render(place(g, x['R'], x['co']), x['w2c'][None], x['K'][None], H_, W_)
                img, alpha = img[0], alpha[0]
                gt, fg, bg = x['image'].float() / 255, unpack_gpu(x['fg']), unpack_gpu(x['bg'])
                gen = torch.Generator('cuda').manual_seed(step * 100 + b * 10 + j)
                comp = img + (1 - alpha) * torch.rand(3, 1, 1, device='cuda', generator=gen)
                l1.append((comp - gt).abs().mean(0)[fg].mean())
                sil.append(0.5 * ((1 - alpha)[fg].mean() + (alpha[bg].mean() if bg.any() else alpha.sum() * 0)))
                comps.append(torch.where(fg[None], comp, gt)); gts.append(gt); fgs.append(fg)
                w.append(1 / (n * BATCH))
        if not w:                                   # this rank got no target: zero loss that still touches every parameter
            zero = sum(p.sum() * 0 for p in self.model.parameters() if p.requires_grad)
            return zero, torch.zeros(3, device='cuda')
        comps, gts, fgs = torch.stack(comps), torch.stack(gts), torch.stack(fgs)
        lm = self.M.lp_map(comps * 2 - 1, gts * 2 - 1)[:, 0]
        lp = (lm * fgs).sum((1, 2)) / fgs.sum((1, 2))
        w = torch.tensor(w, device='cuda')
        terms = torch.stack([(torch.stack(l1) * w).sum(), (lp * w).sum(), (torch.stack(sil) * w).sum()])
        return terms[0] + 0.05 * terms[1] + 0.1 * terms[2], terms.detach()


def jobs_of(picked, rank, world):
    if world <= BATCH:
        return [(b, s, list(enumerate(t)), len(t)) for b, (s, t) in enumerate(picked) if b % world == rank]
    part = world // BATCH
    b = rank // part
    s, t = picked[b]
    mine = list(enumerate(t))[rank % part::part]
    return [(b, s, mine, len(t))] if mine else []


@torch.no_grad()
def validate(model, M, data, rank, world):
    rows = []
    for n in range(rank, len(data), world):
        s, picks = data[n]
        g = gaussians_of(model, s)
        for x in picks:
            img, _, alpha = render(place(g, x['R'], x['co']), x['w2c'][None], x['K'][None], H_, W_)
            img, alpha = img[0], alpha[0]
            gt, m, bg = x['image'].float() / 255, unpack_gpu(x['mask']), unpack_gpu(x['bg'])
            comp = torch.where(m[None], (img + (1 - alpha) * 0.5).clamp(0, 1), gt)
            sil = alpha >= 0.5
            a, _ = split_targets(s)
            rows.append(dict(sample=n, mode=s['mode'], held=not any(x is y for y in a), psnr=float(-10 * torch.log10(((comp - gt) ** 2).mean(0)[m].mean() + 1e-12)),
                             lpips=float(M.lp_map(comp[None] * 2 - 1, gt[None] * 2 - 1)[0, 0][m].mean()), coverage=float(sil[m].float().mean()),
                             iou=float((sil & m).sum() / (sil | m).sum().clamp(min=1)), bg_alpha=float(alpha[bg].mean()) if bg.any() else 0.0))
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [r for part in gathered for r in part]
    out = {}
    for name, sel in [('all', lambda r: True), ('mono_input', lambda r: r['mode'] == 'mono' and not r['held']), ('mono_held', lambda r: r['mode'] == 'mono' and r['held']),
                      ('multi_input', lambda r: r['mode'] == 'multi' and not r['held']), ('multi_held', lambda r: r['mode'] == 'multi' and r['held'])]:
        per = {}
        for r in rows:
            if sel(r):
                per.setdefault(r['sample'], []).append(r)
        out[name] = {k: float(np.mean([np.mean([r[k] for r in v]) for v in per.values()])) for k in ['psnr', 'lpips', 'coverage', 'iou', 'bg_alpha']} | dict(samples=len(per))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--out', default=f'{OE}/results/train')
    A = ap.parse_args()
    assert A.steps <= 15000
    rank, world = 0, 1
    if 'RANK' in os.environ:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    assert world in (1, 2, 4, 8)
    os.makedirs(A.out, exist_ok=True)
    torch.manual_seed(0)
    t0 = time.time()
    train, bytes_train = load_split('train')
    val, bytes_val = load_split('val')
    sampler = Sampler(train)
    sets = dict(val=fixed_set(val, 'val'), train=fixed_set(train, 'train'))
    if rank == 0:
        print(f'data on GPU: train {len(train)} samples {bytes_train / 2**30:.1f} GB, val {len(val)} samples {bytes_val / 2**30:.1f} GB, load {time.time() - t0:.0f}s', flush=True)
    model, M = load_object_model(), Metrics()
    M.lp_map.requires_grad_(False)
    with torch.no_grad():
        diff = max(float((model.code(model.encode(s['views'], s['vid'], s['anchor'], s['nb'])) - s['code_g0']).abs().max()) for s in val[:20] + train[:20])
    if rank == 0:
        print(f'G0 initialisation: max |code - frozen G0 code| over 40 samples = {diff:.5f}', flush=True)
    assert diff < 5e-3, diff
    enc = [p for m in (model.app, model.att, model.geo, model.fuse) for p in m.parameters()]
    dec = list(model.decoder.parameters())
    opt = torch.optim.AdamW([dict(params=enc, lr=LR_ENC), dict(params=dec, lr=LR_DEC)], weight_decay=0.01, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    start, history, best = 0, {}, None
    latest = f'{A.out}/latest.pt'
    if not A.bench and os.path.exists(latest):
        c = torch.load(latest)
        model.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        start, history, best = c['step'], c['history'], c['best']
    net = Step(model, M)
    if world > 1:
        net = DDP(net, broadcast_buffers=False)

    def record(step):
        global best
        v = {name: validate(model, M, data, rank, world) for name, data in sets.items()}
        history[step] = v
        if rank == 0:
            print('val', step, ' | '.join(f"{n}: psnr {x['all']['psnr']:.3f} lpips {x['all']['lpips']:.4f} cov {x['all']['coverage']:.3f} iou {x['all']['iou']:.3f} bg {x['all']['bg_alpha']:.3f}"
                                          for n, x in v.items()), flush=True)
            if best is None or v['val']['all']['lpips'] < best['lpips']:
                best = dict(step=step, lpips=v['val']['all']['lpips'])
                torch.save(model.state_dict(), f'{A.out}/best.pt')
            torch.save(model.state_dict(), f'{A.out}/model_{step}.pt')
            torch.save(dict(step=step, model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), history=history, best=best), latest + '.tmp')
            os.replace(latest + '.tmp', latest)
            json.dump(dict(history=history, best=best, params=dict(encoder=sum(p.numel() for p in enc), decoder=sum(p.numel() for p in dec)), world=world),
                      open(f'{A.out}/val.json', 'w'), indent=1)

    if start == 0 and not A.bench:
        record(0)
    total = 60 if A.bench else A.steps
    log = open(f'{A.out}/log.jsonl', 'a') if rank == 0 and not A.bench else None
    torch.cuda.reset_peak_memory_stats()
    t0, t_mark = time.time(), None
    for step in range(start + 1, total + 1):
        picked = sampler.step(step - 1)
        loss, terms = net(jobs_of(picked, rank, world), step)
        assert torch.isfinite(loss), step
        opt.zero_grad(set_to_none=True)
        (loss * world).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(enc + dec, 1.0, error_if_nonfinite=True)
        opt.step(); sch.step()
        if A.bench and step == 10:
            torch.cuda.synchronize(); t_mark = time.time()
        if step % 100 == 0 or step <= 3:
            if world > 1:
                dist.all_reduce(terms)
            if rank == 0:
                rec = dict(step=step, l1=float(terms[0]), lpips=float(terms[1]), sil=float(terms[2]), grad=float(gnorm), t=round(time.time() - t0, 1),
                           peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
                if log:
                    log.write(json.dumps(rec) + '\n'); log.flush()
                print(rec, flush=True)
        if not A.bench and (step % EVAL_EVERY == 0 or step == total):
            record(step)
    if A.bench:
        torch.cuda.synchronize()
        s_per_step = (time.time() - t_mark) / (total - 10)
        t1 = time.time(); validate(model, M, sets['val'], rank, world); t_val = time.time() - t1
        if rank == 0:
            r = dict(world=world, gpu=torch.cuda.get_device_name(), seconds_per_step=s_per_step, validation_set_seconds=t_val,
                     peak_gb=torch.cuda.max_memory_allocated() / 2**30, minutes_10k=(10000 * s_per_step + 11 * 2 * t_val) / 60,
                     minutes_15k=(15000 * s_per_step + 16 * 2 * t_val) / 60)
            json.dump(r, open(f'{A.out}/bench.json', 'w'), indent=1)
            print('bench', json.dumps(r), flush=True)
    elif rank == 0:
        print(f"training done at step {total}, {time.time() - t0:.0f}s, best step {best['step']} val lpips {best['lpips']:.4f}")
    if world > 1:
        dist.destroy_process_group()
