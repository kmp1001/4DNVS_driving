"""Task 12.4: train the ONE full-condition scene diffusion model (formal run only after the start conditions hold).
  torchrun --standalone --nproc_per_node 2 train_flow.py --out results/train      (formal run: 2 GPUs x batch 1 = global 2)
  python train_flow.py --overfit 4 --out results/sanity --steps S --lambda-render L      (short sanity check on fixed samples)
AdamW lr 1e-4 (weight decay 0, fused), 500 warmup steps then constant, gradient clip 1.0, BF16 DiT (decoder / renderer
fp32), no EMA, loss = flow.total_loss (static + 1.0 vehicle + 1.0 render + 0.1 silhouette). Gradient norms of every loss term, static and vehicle branch, at each validation. Sample of (rank, step, b) is deterministic: scene-chunk uniform over the training pairs, domain from
dataset.choose_domain. Render supervision every 4th step. History and HD map dropped independently with p = 0.2 (off in
--overfit). Checkpoint every 500 steps (latest.pt + model_<step>.pt; resumes from latest.pt). Every 1000 steps and at the
end: quick_eval on 4 fixed validation samples (full sampling from pure noise, real rendering, structure statistics;
split over the ranks) -> <out>/eval/step_<s>.json and images, plus gradient norms.
V2: --init <V1 weights> starts a new run from them (keep-channel input weights zero; fresh optimiser and schedule).
--overfit: the evaluation (--eval-every > 0) runs on the overfit samples themselves; their rendering targets are drawn at
every render step from all views of their chunk (dataset.pick_targets); on render steps the samples are taken in turn over
steps and ranks, so every sample gets the same number of rendering updates (counted -> <out>/render_counts.json)."""
import argparse, hashlib, json, os, time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from flow import *
from quick_eval import VAL_ITEMS, all_targets, eval_item, summary, table, val_item

LR, WARMUP, STEPS, SAVE, EVAL = 1e-4, 500, 10000, 500, 1000


def grad_norms(model, dec, M, s, norm):
    """gradient norm of every loss term w.r.t. the DiT parameters, and w.r.t. the predictions of the static and vehicle
    branches (render loss included), at t = 0.75. One forward per term (same seeds), so no graph is kept next to the
    loaded data. As a training step, only 2 target views (an evaluation sample carries all of them)."""
    s = dict(s, targets=s['targets'][::max(len(s['targets']) // 2, 1)][:2])
    params = list(model.parameters())
    norm_of = lambda xs: float(torch.cat([x.flatten().float() for x in xs if x is not None] or [torch.zeros(1, device='cuda')]).norm())
    out = {}
    for name in ['fm_static', 'occ_static', 'fm_object', 'occ_object', 'sparse_static', 'sparse_object', 'free_static', 'free_object', 'render', 'sil']:
        torch.cuda.empty_cache()
        r = forward_losses(model, dec, M, [s], norm, np.random.default_rng(0), torch.Generator('cuda').manual_seed(0), True, drop=0.0, t_fixed=0.75,
                           keep_outputs=True)
        if name not in r:
            continue
        static = list(r['outputs']['static'])
        objects = [x for o in r['outputs']['objects'] for x in o]
        g = torch.autograd.grad(r[name], params + static + objects, allow_unused=True)
        out[name] = dict(loss=float(r[name]), params=norm_of(g[:len(params)]), static_outputs=norm_of(g[len(params):len(params) + len(static)]),
                         object_outputs=norm_of(g[len(params) + len(static):]))
        del r, g
    return out


def load_data(scenes):
    return {s: SceneData(s) for s in scenes}


def make_sample(data, pair, seed, norm, render):
    s, k = pair
    return assemble(data[s], k, np.random.default_rng(seed), norm, render=render)


def evaluate_step(net, dec, M, items, norm, out, step, rank, world):
    """items of this rank: (index, SceneData, sample)."""
    d = f'{out}/eval'
    os.makedirs(d, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    mine = [eval_item(net, dec, M, data, s, norm, 100 + n, f'{d}/step_{step}_{s["scene"]}_c{s["chunk"]}') for n, data, s in items]
    torch.save(mine, f'{d}/step_{step}_rank{rank}.pt')
    if world > 1:
        dist.barrier()
    if rank == 0:
        every = [x for r in range(world) for x in torch.load(f'{d}/step_{step}_rank{r}.pt')]
        res = dict(step=step, summary=summary(every), items=every, grad_norms=grad_norms(net, dec, M, items[0][2], norm))
        net.zero_grad(set_to_none=True)
        json.dump(res, open(f'{d}/step_{step}.json', 'w'))
        print('eval', step, f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB\n' + table(res['summary']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--lambda-render', type=float, default=LAMBDA_RENDER)
    ap.add_argument('--lambda-object', type=float, default=LAMBDA_OBJECT)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--overfit', type=int, default=0)
    ap.add_argument('--norm', default=NORM)
    ap.add_argument('--init', help='V1 model weights to start a new run from (flow.expand_v1_state)')
    ap.add_argument('--scenes', nargs='*', help='training scenes (default: all)')
    ap.add_argument('--checkpoint-blocks', action='store_true')
    ap.add_argument('--eval-every', type=int, default=EVAL, help='0: no evaluation (benchmark / sanity runs)')
    A = ap.parse_args()
    assert A.steps <= STEPS
    ddp = 'RANK' in os.environ
    rank, world = 0, 1
    if ddp:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world <= 8
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.makedirs(A.out, exist_ok=True)
    torch.manual_seed(0)
    norm = load_norm(A.norm)
    scenes = A.scenes or scene_names('train')
    assert all(SPLIT_OF[s] == 'train' for s in scenes)
    t_load = time.time()
    data = load_data(scenes)
    train_pairs = [(s, k) for s in scenes for k in data[s].chunks]
    dec, M = Decoders(), Metrics()
    net = build_model(A.checkpoint_blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    start = 0
    if os.path.exists(f'{A.out}/latest.pt'):
        c = torch.load(f'{A.out}/latest.pt', map_location=f'cuda:{torch.cuda.current_device()}')
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        start = c['step']
    elif A.init:
        net.load_state_dict(expand_v1_state(torch.load(A.init, map_location=f'cuda:{torch.cuda.current_device()}')))
    # objects are absent from some samples, so some parameters can be unused in a step
    model = DDP(net, find_unused_parameters=True) if ddp else net
    fixed, items = None, []
    if A.overfit:
        rng = np.random.default_rng(2)
        picks = [train_pairs[i] for i in rng.permutation(len(train_pairs))[:A.overfit]]
        fixed = [all_targets(data[p[0]], make_sample(data, p, [3, n], norm, True)) for n, p in enumerate(picks)]
        if A.eval_every:
            items = [(n, data[picks[n][0]], fixed[n]) for n in range(rank, len(fixed), world)]
        json.dump([dict(scene=s, chunk=k, seed=[3, n]) for n, (s, k) in enumerate(picks)], open(f'{A.out}/overfit_samples.json', 'w'))
    elif A.eval_every:
        for n in range(rank, len(VAL_ITEMS), world):
            val_data = SceneData(VAL_ITEMS[n])
            items.append((n, val_data, val_item(val_data, norm)))
    if rank == 0:
        print(f'loaded {len(scenes)} training scenes, {len(items)} evaluation samples on rank 0: {time.time() - t_load:.0f}s, '
              f'{torch.cuda.memory_allocated() / 2**30:.1f} GB', flush=True)
    if rank == 0:
        json.dump(dict(vars(A), world=world, global_batch=world * A.batch, lr=LR, warmup=WARMUP, params=sum(p.numel() for p in net.parameters()), pairs=len(train_pairs),
                       lambda_sil=LAMBDA_SIL, norm_sha256=hashlib.sha256(open(A.norm, 'rb').read()).hexdigest(), manifest=f'{S9}/results/manifest.json'),
                  open(f'{A.out}/config.json', 'w'), indent=1)
        log = open(f'{A.out}/log.jsonl', 'a')
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    render_counts = torch.zeros(max(A.overfit, 1), dtype=torch.long, device='cuda')       # of this process (since its start)
    for step in range(start + 1, A.steps + 1):
        render_step = step % RENDER_EVERY == 0
        rng = np.random.default_rng([rank, step])
        t_data = time.time()
        if fixed:
            # drawn independently of the render-step cycle (a fixed index pattern gave some samples no rendering loss)
            if render_step:
                ids = [((step // RENDER_EVERY - 1) * world * A.batch + rank * A.batch + b) % len(fixed) for b in range(A.batch)]
                samples = [dict(fixed[i], targets=pick_targets(fixed[i]['targets'], np.random.default_rng([11, step, rank, b]))) for b, i in enumerate(ids)]
                for i, s in zip(ids, samples):
                    assert s['targets'], 'sample without a rendering target'
                    render_counts[i] += 1
            else:
                ids = [int(np.random.default_rng([7, step, rank, b]).integers(len(fixed))) for b in range(A.batch)]
                samples = [fixed[i] for i in ids]
        else:
            samples = [make_sample(data, train_pairs[rng.integers(len(train_pairs))], [rank, step, b], norm, render_step) for b in range(A.batch)]
        t_data = time.time() - t_data
        g = torch.Generator('cuda').manual_seed(step * world + rank)
        out = forward_losses(model, dec, M, samples, norm, rng, g, render_step, drop=0.0 if A.overfit else DROP)
        loss = total_loss(out, A.lambda_object, A.lambda_render)
        assert torch.isfinite(loss), (step, out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        opt.step(); sch.step()
        if rank == 0:
            rec = dict(step=step, sample=ids if fixed else None, cameras=[[t['c'] for t in s['targets']] for s in samples] if render_step else None,
                       data_s=round(t_data, 3), grad=gnorm, t_total=round(time.time() - t0, 1),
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
            if A.eval_every and (step % A.eval_every == 0 or step == A.steps):
                evaluate_step(net, dec, M, items, norm, A.out, step, rank, world)
                torch.cuda.empty_cache()
            if ddp:
                dist.barrier()
    if A.overfit:
        if ddp:
            dist.all_reduce(render_counts)
        if rank == 0:
            json.dump(dict(first_step=start + 1, last_step=A.steps, rendering_updates_per_sample=render_counts.tolist()), open(f'{A.out}/render_counts.json', 'w'))
            print('rendering updates per sample', render_counts.tolist())
    if rank == 0:
        print(f'done at step {A.steps}, {time.time() - t0:.0f}s')
    if ddp:
        dist.destroy_process_group()
