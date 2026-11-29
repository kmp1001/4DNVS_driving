"""Training of the two pipeline stages (pipeline.py), independently of each other, on all training scenes.
  torchrun --standalone --nproc_per_node N train_pipeline.py --stage geo  --out results/pipe_geo  --steps S
  torchrun --standalone --nproc_per_node N train_pipeline.py --stage feat --out results/pipe_feat --steps S
Each GPU: one scene-chunk sample per step (uniform over the training pairs, random domain, dataset.choose_domain),
global batch = N. AdamW lr 1e-4, weight decay 0, 500 warmup steps then constant, gradient clip 1, BF16 DiT, no EMA.
History and HD map dropped independently with p = 0.2. feat: rendering loss every 4th step on 2 target views.
Initialisation: random (user 2026-11-29: no V2 weights). Checkpoints: latest.pt (resume) and model_<step>.pt every --save."""
import argparse, json, os, time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pipeline import *

LR, WARMUP = 1e-4, 500

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['geo', 'feat'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--save', type=int, default=1000)
    ap.add_argument('--init', help='weights to start a new run from (default: none, random initialisation)')
    ap.add_argument('--scenes', nargs='*', help='training scenes (default: all)')
    A = ap.parse_args()
    rank, world = 0, 1
    if 'RANK' in os.environ:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.makedirs(A.out, exist_ok=True)
    torch.manual_seed(0)
    norm = load_norm()
    scenes = A.scenes or scene_names('train')
    assert all(SPLIT_OF[s] == 'train' for s in scenes)
    t_load = time.time()
    data = {s: SceneData(s) for s in scenes}
    empty = {s: load_empty(s) for s in scenes} if A.stage == 'geo' else None
    train_pairs = [(s, k) for s in scenes for k in data[s].chunks]
    if A.stage == 'geo':
        net = build_geometry(A.init)
    else:
        net, dec, M = build_feature(A.init), Decoders(), Metrics()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    start = 0
    if os.path.exists(f'{A.out}/latest.pt'):
        c = torch.load(f'{A.out}/latest.pt', map_location=f'cuda:{torch.cuda.current_device()}')
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        start = c['step']
    # unused heads (velocity in stage 1, occupancy in stage 2) and samples without vehicles
    model = DDP(net, find_unused_parameters=True) if world > 1 else net
    if rank == 0:
        print(f'{len(scenes)} scenes, {len(train_pairs)} pairs loaded in {time.time() - t_load:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GB, from step {start}', flush=True)
        json.dump(dict(vars(A), world=world, lr=LR, warmup=WARMUP, params=sum(p.numel() for p in net.parameters()), pairs=len(train_pairs)),
                  open(f'{A.out}/config.json', 'w'), indent=1)
        log = open(f'{A.out}/log.jsonl', 'a')
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(start + 1, A.steps + 1):
        rng = np.random.default_rng([rank, step])
        render_step = A.stage == 'feat' and step % RENDER_EVERY == 0
        t_step = time.time()
        scene, k = train_pairs[rng.integers(len(train_pairs))]
        s = assemble(data[scene], k, np.random.default_rng([rank, step, 1]), norm, render=render_step)
        t_data = time.time() - t_step
        if A.stage == 'geo':
            out = geometry_losses(model, attach_empty(s, empty[scene]), rng)
        else:
            g = torch.Generator('cuda').manual_seed(step * world + rank)
            out = feature_losses(model, dec, M, s, norm, rng, g, render_step)
        assert torch.isfinite(out['loss']), (step, out)
        opt.zero_grad(set_to_none=True)
        out['loss'].backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        opt.step(); sch.step()
        if rank == 0:
            rec = dict(step=step, scene=scene, chunk=k, render_step=render_step, grad=gnorm, data_s=round(t_data, 3), step_s=round(time.time() - t_step, 3),
                       t_total=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       **{n: float(v.detach()) for n, v in out.items() if n != 'stats'}, **out['stats'])
            log.write(json.dumps(rec) + '\n'); log.flush()
            if step % 50 == 0 or step <= 5:
                print({n: round(v, 4) if isinstance(v, float) else v for n, v in rec.items()}, flush=True)
        if step % A.save == 0 or step == A.steps:
            if rank == 0:
                torch.save(dict(step=step, model=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict()), f'{A.out}/latest.tmp')
                os.replace(f'{A.out}/latest.tmp', f'{A.out}/latest.pt')
                torch.save(net.state_dict(), f'{A.out}/model_{step}.pt')
            if world > 1:
                dist.barrier()
    if rank == 0:
        print(f'done at step {A.steps}, {time.time() - t0:.0f}s')
    if world > 1:
        dist.destroy_process_group()
