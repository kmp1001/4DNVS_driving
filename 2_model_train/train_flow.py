"""Task 12.4: train the ONE full-condition scene diffusion model (formal run only after the start conditions hold).
  torchrun --nproc_per_node 2 train_flow.py --out results/train --lambda-render L --batch B [--steps 10000]
  python train_flow.py --overfit 4 --out results/sanity --steps S --lambda-render L      (short sanity check on fixed samples)
AdamW lr 1e-4 (weight decay 0, fused), 500 warmup steps then constant, gradient clip 1.0, BF16 DiT (decoder / renderer
fp32), no EMA. Sample of (rank, step, b) is deterministic: scene-chunk uniform over the training pairs, domain from
dataset.choose_domain. Render supervision every 4th step. History and HD map dropped independently with p = 0.2 (off in
--overfit). Checkpoint + validation (fixed val samples) every 500 steps; resumes from <out>/latest.pt."""
import argparse, json, os, time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from flow import *

LR, WARMUP, STEPS, SAVE = 1e-4, 500, 10000, 500
VAL_SAMPLES = 16


def load_data(scenes):
    return {s: SceneData(s) for s in scenes}


def make_sample(data, pair, seed, norm, render):
    s, k = pair
    return assemble(data[s], k, np.random.default_rng(seed), norm, render=render)


@torch.no_grad()
def validate(model, dec, M, vals, norm):
    """losses at fixed t and fixed noise on the fixed validation samples, full conditions."""
    out = {}
    for t in [0.1, 0.5, 0.9, 0.99]:
        rows = []
        for n, s in enumerate(vals):
            g = torch.Generator('cuda').manual_seed(1000 + n)
            r = forward_losses(model, dec, M, [s], norm, np.random.default_rng(n), g, render_step=t >= 0.5, drop=0.0, t_fixed=t)
            rows.append(dict({k: float(v) for k, v in r.items() if k != 'stats'}, **r['stats']))
        out[f't{t}'] = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in rows[0]}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--lambda-render', type=float, required=True)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--overfit', type=int, default=0)
    ap.add_argument('--norm', default=NORM)
    ap.add_argument('--scenes', nargs='*', help='training scenes (default: all)')
    ap.add_argument('--checkpoint-blocks', action='store_true')
    A = ap.parse_args()
    assert A.steps <= STEPS
    ddp = 'RANK' in os.environ
    rank, world = 0, 1
    if ddp:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world <= 2, 'at most 2 GPUs'
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.makedirs(A.out, exist_ok=True)
    torch.manual_seed(0)
    norm = load_norm(A.norm)
    scenes = A.scenes or scene_names('train')
    assert all(SPLIT_OF[s] == 'train' for s in scenes)
    data = load_data(scenes)
    train_pairs = [(s, k) for s in scenes for k in data[s].chunks]
    dec, M = Decoders(), Metrics()
    net = build_model(A.checkpoint_blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    start = 0
    if os.path.exists(f'{A.out}/latest.pt'):
        c = torch.load(f'{A.out}/latest.pt')
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        start = c['step']
    # objects are absent from some samples, so some parameters can be unused in a step
    model = DDP(net, find_unused_parameters=True) if ddp else net
    fixed, vals = None, None
    if A.overfit:
        rng = np.random.default_rng(2)
        picks = [train_pairs[i] for i in rng.permutation(len(train_pairs))[:A.overfit]]
        fixed = [make_sample(data, p, [3, n], norm, True) for n, p in enumerate(picks)]
        json.dump([dict(scene=s, chunk=k, seed=[3, n]) for n, (s, k) in enumerate(picks)], open(f'{A.out}/overfit_samples.json', 'w'))
    elif rank == 0:
        val_data = load_data(scene_names('val'))
        val_pairs = [(s, k) for s in val_data for k in val_data[s].chunks]
        rng = np.random.default_rng(1)
        vals = [make_sample(val_data, val_pairs[i], [1, n], norm, True) for n, i in enumerate(rng.permutation(len(val_pairs))[:VAL_SAMPLES])]
    if rank == 0:
        json.dump(dict(vars(A), world=world, lr=LR, warmup=WARMUP, params=sum(p.numel() for p in net.parameters()), pairs=len(train_pairs)),
                  open(f'{A.out}/config.json', 'w'), indent=1)
        log = open(f'{A.out}/log.jsonl', 'a')
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(start + 1, A.steps + 1):
        render_step = step % RENDER_EVERY == 0
        rng = np.random.default_rng([rank, step])
        t_data = time.time()
        if fixed:
            samples = [fixed[(step * A.batch + b) % len(fixed)] for b in range(A.batch)]
        else:
            samples = [make_sample(data, train_pairs[rng.integers(len(train_pairs))], [rank, step, b], norm, render_step) for b in range(A.batch)]
        t_data = time.time() - t_data
        g = torch.Generator('cuda').manual_seed(step * world + rank)
        out = forward_losses(model, dec, M, samples, norm, rng, g, render_step, drop=0.0 if A.overfit else DROP)
        loss = out['fm'] + LAMBDA_OCC * out['occ'] + (A.lambda_render * out['render'] if render_step else 0.0)
        assert torch.isfinite(loss), (step, out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        opt.step(); sch.step()
        if rank == 0:
            rec = dict(step=step, data_s=round(t_data, 3), grad=gnorm, t_total=round(time.time() - t0, 1),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), objects=sum(len(s['objects']) for s in samples),
                       **{k: float(v.detach()) for k, v in out.items() if k != 'stats'}, **out['stats'])
            log.write(json.dumps(rec) + '\n'); log.flush()
            if step % 50 == 0 or step <= 5:
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        if step % SAVE == 0 or step == A.steps:
            if rank == 0:
                torch.save(dict(step=step, model=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict()), f'{A.out}/latest.tmp')
                os.replace(f'{A.out}/latest.tmp', f'{A.out}/latest.pt')
                torch.save(net.state_dict(), f'{A.out}/model_{step}.pt')
                if vals:
                    v = validate(net, dec, M, vals, norm)
                    with open(f'{A.out}/val.jsonl', 'a') as f:
                        f.write(json.dumps(dict(step=step, **v)) + '\n')
                    print('val', step, json.dumps(v), flush=True)
            if ddp:
                dist.barrier()
    if rank == 0:
        print(f'done at step {A.steps}, {time.time() - t0:.0f}s')
    if ddp:
        dist.destroy_process_group()
