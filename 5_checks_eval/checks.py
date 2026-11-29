"""Task 12.1-12.3: functional checks and benchmarks (nothing is trained here).
  python checks.py encode  [scene]        evidence.encode_points == the frozen G0 encoder of stage 8 on the same points
  python checks.py tiles   [scene]        tiled local attention == full attention
  python checks.py retrieval scenes...    properties of the retrieved history, conflict share, agreement with the teacher
  python checks.py dit                    shapes, shifted windows, cross-window and static <-> vehicle interaction
  python checks.py bench   scene [--ckpt] data / retrieval / DiT / decoder / renderer time and memory, loss gradient norms
  python checks.py domain  scene          the same for larger dense domains
  python checks.py coverage scenes...     share of side / rear target pixels inside candidate domains
  python checks.py sanity  --ckpt C --samples results/sanity/overfit_samples.json --norm N    sampling from pure noise
Results: results/checks/<name>.json"""
import argparse, hashlib, json, os, time
from torchvision.utils import save_image
from evaluate import *
from train_flow import grad_norms
from quick_eval import all_targets, eval_item, summary, table

OUT = f'{S9}/results/checks'


def dump(name, obj):
    os.makedirs(OUT, exist_ok=True)
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1)
    print(json.dumps(obj, indent=1))


def mono_parts(scene, k):
    sc = Scene6(scene)
    G = load_chunk(scene, k, ['mono'])
    parts = []
    for view in chunk_views(sc, k, G, ['mono']):
        everything = dict(static=torch.ones(H_, W_, dtype=torch.bool, device='cuda'), owned={})
        p, _ = view_points(sc, G, view, everything, {})
        if p is not None:
            parts.append(p)
    return sc, parts


@torch.no_grad()
def check_encode(A):
    scene = A.scenes[0] if A.scenes else scene_names('val')[0]
    sc, parts = mono_parts(scene, min(Scene6(scene).chunks))
    k = min(sc.chunks)
    g0 = load_g0()
    d = build(sc, k, 'mono', load_cache(scene, k, 'mono', root=ROOT))
    z_ref, anchor_ref = g0.encode(d, None)
    e = encode_points(g0, parts, full_limit=10**9)
    pos = lookup(d['cell_index'], e['idx'])
    assert bool((pos >= 0).all())
    diff = (e['z'] - z_ref[pos]).abs()
    dump('encode', dict(scene=scene, chunk=k, tokens=len(e['z']), reference_tokens=len(z_ref), anchor_max_diff=float((e['anchor'] - anchor_ref[pos]).abs().max()),
                        z_mean_abs_diff=float(diff.mean()), z_max_abs_diff=float(diff.max()), z_std=float(z_ref.std())))


@torch.no_grad()
def check_tiles(A):
    scene = A.scenes[0] if A.scenes else scene_names('val')[0]
    k = min(Scene6(scene).chunks)
    sc, parts = mono_parts(scene, k)
    g0 = load_g0()
    full = encode_points(g0, parts, full_limit=10**9)
    tiled = encode_points(g0, parts, full_limit=1000)
    diff = (full['z'] - tiled['z']).abs()
    dump('tiles', dict(scene=scene, chunk=k, tokens=len(full['z']), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                       share_over_1e_3=float((diff.amax(1) > 1e-3).float().mean())))


@torch.no_grad()
def check_retrieval(A):
    norm = load_norm(A.norm)
    out = {}
    for scene in A.scenes:
        data = SceneData(scene, vehicles=False)
        tot = defaultdict(int)
        seconds = []
        for k in data.chunks:
            for n in range(4):
                lo, _ = choose_domain(data, k, np.random.default_rng([k, n]))
                shape = torch.tensor(DOMAIN)
                t0 = time.time()
                cur, his, ev = static_evidence(data, k, lo, shape, norm)
                torch.cuda.synchronize()
                seconds.append(time.time() - t0)
                h, c = ev['history'], ev['current']
                assert bool((h['chunk'] < k).all()) and bool((c['chunk'] == k).all())
                assert bool(in_grid(h['idx'].long(), lo - 1, shape + 2).all()) and bool(in_grid(c['idx'].long(), lo, shape).all())
                if len(h['idx']):
                    key = flat_key(h['idx'], lo - 1, shape + 2)
                    assert len(torch.unique(key)) == len(key), 'one history candidate per voxel'
                    s, f = visibility_votes(h['anchor'], data.obs([k]), veto_max=VETO * h['dist'])
                    assert not bool(((f >= 2) & (f >= 2 * (s + 1))).any()), 'a conflicting token survived'
                for key in ev['stats']:
                    tot[key] += ev['stats'][key]
                tot['current_tokens'] += len(c['idx'])
                label = static_labels(data.teacher, lo, shape)[0] if data.teacher else None
                cur_p = cur[..., K_PCA + 3].reshape(-1) > 0
                his_p = his[..., K_PCA + 3].reshape(-1) > 0
                for name, m in [('current', cur_p), ('history_only', his_p & ~cur_p), ('no_evidence', ~his_p & ~cur_p)]:
                    tot[f'{name}_voxels'] += int(m.sum())
                    if label is not None:
                        tot[f'{name}_teacher_occupied'] += int((m & (label == 1)).sum())
                        tot[f'{name}_teacher_free'] += int((m & (label == 0)).sum())
        rec = dict(tot)
        rec['conflict_share_of_candidates'] = tot['conflicts'] / max(tot['candidates'], 1)
        for name in ['current', 'history_only', 'no_evidence']:
            known = tot[f'{name}_teacher_occupied'] + tot[f'{name}_teacher_free']
            rec[f'{name}_occupied_share_of_labelled'] = tot[f'{name}_teacher_occupied'] / max(known, 1)
        rec['retrieval_seconds_mean'] = float(np.mean(seconds))
        out[scene] = rec
    dump('retrieval', out)


def synthetic_sample(shape=DOMAIN, objects=((24, 12, 10), (28, 14, 12))):
    g = torch.Generator('cuda').manual_seed(0)
    r = lambda *n: torch.randn(*n, device='cuda', generator=g)
    objs = [dict(cond=r(*s, OBJECT_COND), lo=torch.tensor([-s[0] // 2, -s[1] // 2, -s[2] // 2]), category=0, size=np.array([4.5, 1.9, 1.6]),
                 ref_pos=r(3), traj=r(8, TRAJ_C), traj_mask=torch.ones(8, dtype=torch.bool, device='cuda')) for s in objects]
    return dict(static_cond=r(*shape, STATIC_COND), lo=torch.tensor([0, 0, -8]), ego_pos=torch.zeros(3, device='cuda'), ego_heading=0.0, objects=objs)


def check_dit(A):
    torch.manual_seed(0)
    net = build_model()
    s = synthetic_sample()
    ys = torch.randn(1, *DOMAIN, Y_C, device='cuda')
    yo = [[torch.randn(*o['cond'].shape[:3], Y_C, device='cuda') for o in s['objects']]]
    t = torch.tensor([0.5], device='cuda')
    out = {'parameters': sum(p.numel() for p in net.parameters())}
    occ, vel, obj = net([s], ys, yo, t)
    out['shapes'] = dict(occupancy=list(occ.shape), velocity=list(vel.shape), objects=[[list(a.shape), list(b.shape)] for a, b in obj[0]])
    out['zero_init_output_max'] = float(vel.abs().max())
    # shifted windows: every patch exactly once, windows never wider than WINDOW (no wrap-around)
    from dit import window_index, WINDOW
    grid = (32, 32, 8)
    coords = torch.stack(torch.meshgrid(*[torch.arange(n) for n in grid], indexing='ij'), -1).reshape(-1, 3).cuda()
    for shifted in [False, True]:
        idx = window_index(grid, shifted, 'cuda')
        flat = idx[idx >= 0]
        assert len(flat) == len(coords) and len(torch.unique(flat)) == len(coords)
        extent = max(int((coords[w[w >= 0]].amax(0) - coords[w[w >= 0]].amin(0) + 1 - torch.tensor(WINDOW).cuda()).max()) for w in idx)
        out[f'windows_{"shifted" if shifted else "regular"}'] = dict(n=len(idx), max_length=idx.shape[1], max_extent_over_window=extent)
    # interaction: the zero-initialised gates / feedback / heads block every path at step 0, so they get small random values
    with torch.no_grad():
        for m in [b.adaln[-1] for b in net.blocks] + [b.to_fine for b in net.blocks] + [net.final_adaln[-1], net.occ_head, net.vel_head]:
            m.weight.normal_(0, 0.02); m.bias.normal_(0, 0.02)
    for name, n_blocks in [('all_blocks', len(net.blocks)), ('one_regular_block', 1)]:
        blocks = net.blocks
        net.blocks = blocks[:n_blocks]
        a = ys.clone().requires_grad_(True)
        b = [[x.clone().requires_grad_(True) for x in yo[0]]]
        _, vel, obj = net([s], a, b, t)
        far = vel[0, 32:, 32:]                                     # regular window (1,1); inputs of window (0,0) are probed
        g_static, g_obj = torch.autograd.grad(far.pow(2).sum(), [a, b[0][0]], retain_graph=True)
        r = dict(grad_far_window_wrt_window00=float(g_static[0, :32, :32].abs().sum()), grad_static_wrt_vehicle0=float(g_obj.abs().sum()))
        g_s, g_o = torch.autograd.grad(obj[0][0][1].pow(2).sum(), [a, b[0][1]])
        r.update(grad_vehicle0_wrt_static=float(g_s.abs().sum()), grad_vehicle0_wrt_vehicle1=float(g_o.abs().sum()))
        with torch.no_grad():
            base = net([s], ys, yo, t)[1]
            changed = ys.clone()
            changed[0, :32, :32] = torch.randn_like(changed[0, :32, :32])
            moved = net([s], changed, yo, t)[1]
            r['repeat_difference'] = float((net([s], ys, yo, t)[1] - base)[0, 32:, 32:].abs().mean())
        r['far_window_output_change'] = float((moved - base)[0, 32:, 32:].abs().mean())
        r['output_scale'] = float(base[0, 32:, 32:].abs().mean())
        out[name] = r
        net.blocks = blocks
    dump('dit', out)


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, dict(seconds=round(time.time() - t0, 4), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))


def bench_sample(model, dec, M, data, k, norm, shape, use_checkpoint, repeats=3):
    """timings of one sample (last of `repeats` runs, first runs warm up)."""
    model.use_checkpoint = use_checkpoint
    r = {}
    lo = ego_domain(data.sc, k, shape)
    for _ in range(repeats):
        s, r['assemble'] = timed(lambda: assemble(data, k, None, norm, shape, lo=lo))
        _, r['retrieval_static'] = timed(lambda: static_evidence(data, k, lo, torch.tensor(shape), norm))
        full, r['assemble_render'] = timed(lambda: assemble(data, k, np.random.default_rng(0), norm, shape, render=True, lo=lo))
    r['tokens'] = dict(static_fine=int(np.prod(shape)) // 8, static_global=int(np.prod(shape)) // 8 // 64, objects=len(s['objects']),
                       object_fine=sum(int(o['shape'].prod()) // 8 for o in s['objects']), context=len(full['context']['static']['idx']), targets=len(full['targets']))
    batch = [conditions(s)]
    ys = torch.randn(1, *shape, Y_C, device='cuda')
    yo = [[torch.randn(*o['shape'].tolist(), Y_C, device='cuda') for o in s['objects']]]
    t = torch.tensor([0.75], device='cuda')

    def forward():
        with autocast():
            return model(batch, ys, yo, t)

    for _ in range(repeats):
        with torch.no_grad():
            _, r['dit_forward_no_grad'] = timed(forward)
        out, r['dit_forward'] = timed(forward)
        _, r['dit_backward'] = timed(lambda: (out[0].mean() + out[1].mean() + sum(a.mean() + b.mean() for a, b in out[2][0])).backward())
        del out
        code = torch.randn(int(np.prod(shape)), K_PCA, device='cuda', requires_grad=True)
        centres = grid_centres(s['lo'], s['shape'])
        g, r['decoder_forward'] = timed(lambda: dec(dec.static, code, centres, True))
        tgt = full['targets'][0]
        img, r['render_forward'] = timed(lambda: render(g, tgt['w2c'][None], tgt['K'][None], H_, W_)[0])
        _, r['render_and_decoder_backward'] = timed(lambda: img.mean().backward())
        del g, img
        model.zero_grad(set_to_none=True)
        for render_step in [False, True]:
            name = 'step_render' if render_step else 'step_plain'
            gen = torch.Generator('cuda').manual_seed(0)
            def step():
                out = forward_losses(model, dec, M, [full], norm, np.random.default_rng(0), gen, render_step, drop=0.0, t_fixed=0.75)
                total_loss(out).backward()
                return out
            _, r[name] = timed(step)
            model.zero_grad(set_to_none=True)
    return r, full


def check_bench(A):
    """step time and memory of the FINAL domain: assembly, DiT, decoder, renderer, a full optimisation step (AdamW state
    included) without and with rendering; memory of the loaded scene data."""
    norm = load_norm(A.norm)
    base = torch.cuda.memory_allocated()
    data = SceneData(A.scenes[0])
    scene_gb = (torch.cuda.memory_allocated() - base) / 2**30
    dec, M = Decoders(), Metrics()
    model = load_model(A.ckpt).requires_grad_(True).train() if A.ckpt else build_model()
    k = data.chunks[len(data.chunks) // 2]
    r, s = bench_sample(model, dec, M, data, k, norm, DOMAIN, False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0, fused=True)
    for n in range(8):
        render_step = n % 4 == 3
        def step():
            sample_, = [assemble(data, k, np.random.default_rng(n), norm, DOMAIN, render=render_step)]
            out = forward_losses(model, dec, M, [sample_], norm, np.random.default_rng(n), torch.Generator('cuda').manual_seed(n), render_step)
            opt.zero_grad(set_to_none=True)
            total_loss(out).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return sample_
        smp, t = timed(step)
        r.setdefault('optimiser_step_render' if render_step else 'optimiser_step_plain', []).append(
            dict(t, objects=len(smp['objects']), object_tokens=sum(int(o['shape'].prod()) // 8 for o in smp['objects'])))
    r.update(gpu=torch.cuda.get_device_name(), scene_chunk=[A.scenes[0], k], loaded_scene_gb=scene_gb, trained_checkpoint=A.ckpt,
             grad_norms=grad_norms(model, dec, M, assemble(data, k, np.random.default_rng(0), norm, DOMAIN, render=True), norm))
    dump('bench_ckpt' if A.ckpt else 'bench', r)


def check_domain(A):
    norm = load_norm(A.norm)
    data, dec, M = SceneData(A.scenes[0]), Decoders(), Metrics()
    model = build_model()
    k = data.chunks[len(data.chunks) // 2]
    out = dict(gpu=torch.cuda.get_device_name())
    for shape in [(64, 64, 16), (96, 96, 16), (128, 128, 16), (128, 128, 32), (192, 192, 16)]:
        for ckpt in [False, True]:
            name = f"{'x'.join(map(str, shape))}{'_checkpoint' if ckpt else ''}"
            try:
                r, _ = bench_sample(model, dec, M, data, k, norm, shape, ckpt, repeats=2)
                out[name] = {n: r[n] for n in ['tokens', 'dit_forward', 'dit_backward', 'decoder_forward', 'render_forward', 'render_and_decoder_backward', 'step_plain', 'step_render']}
            except torch.cuda.OutOfMemoryError as e:
                out[name] = 'out of memory: ' + str(e).split('\n')[0]
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            dump('domain', out)


@torch.no_grad()
def check_coverage(A):
    """per camera: share of the valid multi-view depth pixels (not sky, < 80 m) whose 3D point lies in the domain placed
    `forward` m ahead of the ego; 'xy' ignores the height limit."""
    sizes_ = [(64, 64, 16), (96, 96, 16), (128, 128, 16), (192, 192, 16), (192, 192, 32)]
    acc = defaultdict(lambda: np.zeros(3))
    for scene in A.scenes:
        sc = Scene6(scene)
        for k in sorted(sc.chunks):
            for g in ['front', 'back']:
                G = torch.load(f'{RT}/{scene}/c{k}/mv.pt', mmap=True)[g]
                for j, (t, c) in enumerate(G['views']):
                    w2c, K = sc.cam(t, c)
                    D = metric_depth(G, j)
                    vv, uu = ((D < 80) & (sc.seg(t, c).cuda() != SEG_SKY)).nonzero(as_tuple=True)
                    X = unproject_pixels(vv[::7], uu[::7], D[vv, uu][::7], w2c, K)
                    for shape in sizes_:
                        for forward in [0.0, 4.0, 8.0]:       # 4 m = evaluation domain
                            lo = ego_domain(sc, k, shape, forward)
                            a, b = lo.cuda() * VOX, (lo + torch.tensor(shape)).cuda() * VOX
                            xy = ((X[:, :2] >= a[:2]) & (X[:, :2] < b[:2])).all(1)
                            full = xy & (X[:, 2] >= a[2]) & (X[:, 2] < b[2])
                            acc['x'.join(map(str, shape)), forward, c] += [int(full.sum()), int(xy.sum()), len(X)]
    out = {}
    for (shape, forward, c), v in sorted(acc.items()):
        out.setdefault(f'{shape} forward {forward}', {})[CAM_NAMES[c]] = dict(inside=round(v[0] / v[2], 3), inside_xy=round(v[1] / v[2], 3))
    dump('coverage', out)


CAM_NAMES = ['front', 'front_left', 'front_right', 'back_left', 'back_right', 'back']


def check_sanity(A):
    """the overfit checkpoint sampled from PURE NOISE on its own training samples (same domains), all cameras: quick_eval
    metrics and structure statistics, plus occupancy / feature errors against the teacher labels."""
    norm, model, dec, M = load_norm(A.norm), load_model(A.ckpt), Decoders(), Metrics()
    os.makedirs(f'{OUT}/sanity', exist_ok=True)
    cache, items, errors = {}, [], []
    for n, p in enumerate(json.load(open(A.samples))):
        data = cache.setdefault(p['scene'], SceneData(p['scene']))
        s = all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))
        items.append(eval_item(model, dec, M, data, s, norm, 100 + n, f'{OUT}/sanity/sample{n}'))
        r = sample(model, [s], norm, 100 + n)[0]
        rec = dict(scene=p['scene'], chunk=p['chunk'])
        grids = [(s['label'], s['y'], r['y'], r['occ'])] + [(o['label'], o['y'], y, occ) for o, (y, occ) in zip(s['objects'], r['objects'])]
        for part, sel in [('static', grids[:1]), ('vehicles', grids[1:])]:
            if not sel:
                continue
            label = torch.cat([g[0].reshape(-1) for g in sel])
            stats = norm['static' if part == 'static' else 'object']
            target = torch.cat([clean_target(g[0], g[1], stats).reshape(-1, Y_C) for g in sel])
            raw = torch.cat([g[1].reshape(-1, Y_C) for g in sel])
            pred = torch.cat([g[2].reshape(-1, Y_C) for g in sel])
            occ = torch.cat([g[3].reshape(-1) for g in sel]) > 0
            o, f = label == 1, label == 0
            if not o.any():
                continue
            offset = (pred * stats['y_std'] + stats['y_mean'])[:, :3].clamp(-0.5, 0.5)
            rec[part] = dict(precision=float((occ & o).sum() / (occ & (o | f)).sum().clamp(min=1)), recall=float((occ & o).sum() / o.sum()),
                             all_occupied_precision=float(o.sum() / (o | f).sum()), code_mse=float((pred - target)[o][:, 3:].pow(2).mean()),
                             code_mse_mean_predictor=float(target[o][:, 3:].pow(2).mean()), offset_error_m=float(((offset - raw[:, :3])[o] * VOX).norm(dim=1).mean()),
                             offset_error_centre_m=float((raw[o, :3] * VOX).norm(dim=1).mean()))
        errors.append(rec)
    res = dict(ckpt=A.ckpt, errors=errors, summary=summary(items), items=items)
    json.dump(res, open(f'{OUT}/sanity.json', 'w'))
    print(json.dumps(errors, indent=1))
    print(table(res['summary']))


def check_repr(A):
    """every vehicle cache carries the frozen representation: tag, written after the frozen weights, and two scenes
    re-encoded with the frozen model give the stored codes."""
    frozen = os.path.getmtime(OBJ_WEIGHTS)
    out = dict(weights=OBJ_WEIGHTS, sha256=open(f'{os.path.dirname(OBJ_WEIGHTS)}/sha256.txt').read().split()[0], tag=OBJ_TAG)
    now = hashlib.sha256(open(OBJ_WEIGHTS, 'rb').read()).hexdigest()
    assert now == out['sha256'], 'frozen weights changed'
    scenes = scene_names('train') + scene_names('val')
    for kind, path in [('evidence', lambda s: f'{CACHE}/evidence_obj_{OBJ_TAG}/{s}.pt'), ('teacher', lambda s: teacher_files(s)[1])]:
        for s in scenes:
            d = torch.load(path(s))
            assert d['repr'] == OBJ_TAG and os.path.getmtime(path(s)) > frozen, path(s)
        out[kind] = dict(scenes=len(scenes), all_tagged_and_newer_than_weights=True)
    model, (mu, V) = load_object_model(OBJ_WEIGHTS).eval().requires_grad_(False), pca16()
    for s in A.scenes or ['nus_0525', 'nus_0420']:
        new = build_bank(Scene6(s), 'object', model, mu, V)['objects']
        old = torch.load(f'{CACHE}/evidence_obj_{OBJ_TAG}/{s}.pt')['objects']
        assert new.keys() == old.keys()
        diff = torch.cat([(new[i]['code'] - old[i]['code']).abs().amax(1) for i in new])
        out[f'reencoded_{s}'] = dict(tokens=len(diff), max_code_difference=float(diff.max()), share_over_1e_3=float((diff > 1e-3).float().mean()))
    dump('repr', out)


@torch.no_grad()
def check_token_noise(A):
    """effect of the run-to-run floating point differences on rendering: the stored static teacher against a second
    build of it (consistency root), same domain / targets."""
    dec, M = Decoders(None), Metrics()
    out = {}
    for scene in A.scenes or ['nus_0315', 'nus_0525']:
        data = SceneData(scene, vehicles=False)
        a = torch.load(teacher_files(scene)[0])['static']
        b = torch.load(f'/fs/nexus-scratch/jlin1219/dggt_s9_consistency/teacher_v2/{scene}_global.pt')['static']
        rows = []
        for k in data.chunks:
            lo, shape = ego_domain(data.sc, k), torch.tensor(DOMAIN)
            s = dict(lo=lo, shape=shape, objects=[], context=context_tokens(data, k, lo, shape, []))
            ctx = context_gaussians(dec, s['context'])
            parts = [token_scene(dec, s, {x: t[x].cuda() for x in ('idx', 'code', 'anchor')}, {})[0] for t in (a, b)]
            for t in data.sc.chunks[k]:
                for c in range(6):
                    target = render_target(data, k, t, c, lo, shape, [])
                    if int(target['mask'].sum()) < 500:
                        continue
                    r = [render_method(dec, s, p, {}, ctx, target) for p in parts]
                    m = [image_metrics(M, s, target, dict(all=target['mask']), *x)['all'] for x in r]
                    d = (r[0][0] - r[1][0]).abs().amax(0)[target['mask']]
                    rows.append(dict(max_pixel_difference=float(d.max()), share_pixels_over_2_255=float((d > 2 / 255).float().mean()),
                                     psnr_difference=abs(m[0]['psnr'] - m[1]['psnr']), lpips_difference=abs(m[0]['lpips'] - m[1]['lpips'])))
        out[scene] = dict(targets=len(rows), **{f'{n}_{k}': float(f([r[k] for r in rows])) for k in rows[0] for n, f in [('mean', np.mean), ('max', np.max)]})
    dump('token_noise', out)


def check_audit(A):
    """the required corrections, tested on one real training sample."""
    norm = load_norm(A.norm)
    data = SceneData(A.scenes[0])
    k = data.chunks[-1]
    s = assemble(data, k, np.random.default_rng(0), norm, render=True)
    g = torch.Generator('cuda').manual_seed(0)
    out = {}
    label = s['label']
    yt, v = noisy_state(label, s['y'], torch.tensor(1.0, device='cuda'), norm['static'], g)
    out['unknown_state_at_t1_is_null'] = bool((yt[label == -1] == 0).all()) and bool((yt[label == 0] == 0).all())
    rng = np.random.default_rng(0)
    ts = np.array([sample_t(n % RENDER_EVERY == RENDER_EVERY - 1, rng) for n in range(400000)])
    out['t'] = dict(share_zero=float((ts == 0).mean()), mean_of_rest=float(ts[ts > 0].mean()), share_rest_below_half=float((ts[ts > 0] < 0.5).mean()),
                    render_step_min=float(ts[RENDER_EVERY - 1::RENDER_EVERY].min()))
    pads, supervised = 0, 0
    for o in s['objects']:
        pad = o['label'] == PADDING
        st, _ = noisy_state(o['label'], o['y'], torch.tensor(0.3, device='cuda'), norm['object'], g)
        assert bool((pad == ~o['valid']).all()) and bool((st[pad] == 0).all())
        pads += int(pad.sum()); supervised += int(((o['label'] >= 0) & pad).sum())
    out['padding'] = dict(voxels=pads, supervised=supervised, noisy_state_zero=True)
    labels = torch.cat([s['label'].reshape(-1)] + [o['label'].reshape(-1) for o in s['objects']])
    weights = torch.cat([s['weight'].reshape(-1)] + [o['weight'].reshape(-1) for o in s['objects']])
    out['confidence'] = dict(occupied=int((labels == 1).sum()), low_confidence_occupied=int(((labels == 1) & (weights == LOW_CONF)).sum()),
                             weights_of_occupied=sorted(set(weights[labels == 1].tolist())), weights_of_free=sorted(set(weights[labels == 0].tolist())))
    err, logit = torch.rand_like(weights), torch.randn_like(weights)
    a = class_losses(labels, weights, err, logit)[0]
    b = class_losses(labels, torch.ones_like(weights), err, logit)[0]
    out['confidence']['loss_changes_with_weights'] = float(a) != float(b)
    outside, vehicle_px = 0, 0
    for t in s['targets']:
        for m in t['vehicles'].values():
            vehicle_px += int(m.sum())
            outside += int((m & ~t['vehicle_mask']).sum())
        assert not bool((t['static_mask'] & t['vehicle_mask']).any())
    out['target_vehicle_mask'] = dict(instance_pixels=vehicle_px, missing_from_target=outside, note='instance mask, no depth / box filter')
    model, dec = build_model(), Decoders()
    r = forward_losses(model, dec, Metrics(), [s], norm, np.random.default_rng(0), g, True, drop=0.0, t_fixed=0.75)
    assert torch.isfinite(total_loss(r))
    total_loss(r).backward()
    out['losses'] = {k: float(v) for k, v in r.items() if k != 'stats'}
    out['silhouette_pixels'] = dict(foreground=[int(t['vehicle_fit'].sum()) for t in s['targets']], background=[int(t['vehicle_back'].sum()) for t in s['targets']],
                                    overlap=int(sum((t['vehicle_back'] & t['vehicle_mask']).sum() for t in s['targets'])))
    model.zero_grad(set_to_none=True)
    res = sample(model, [s], norm, 0, steps=2)[0]
    out['sampling_padding_zero'] = all(bool((y[~o['valid']] == 0).all()) for o, (y, _) in zip(s['objects'], res['objects']))
    res['occ'] = torch.zeros_like(res['occ']) + 0.3
    parts, obj = support_gaussians(dec, s, res, norm, 0.5)
    ref = predicted_gaussians(dec, dec.static, res['y'].reshape(-1, Y_C)[:100], grid_centres(s['lo'], s['shape'])[:100], norm['static'])
    ratio = parts[0][2][:100 * N_GS] / ref[2].clamp(min=1e-9)
    out['inference_opacity_gating'] = dict(opacity_over_decoder=float(ratio.median()), sigmoid_logit=float(torch.sigmoid(torch.tensor(0.3))))
    dump('audit', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['encode', 'tiles', 'retrieval', 'dit', 'bench', 'domain', 'coverage', 'sanity', 'repr', 'token_noise', 'audit'])
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--ckpt')
    ap.add_argument('--samples')
    ap.add_argument('--norm', default=NORM)
    A = ap.parse_intermixed_args()
    assert all(SPLIT_OF[s] in ('train', 'val') for s in A.scenes)
    globals()[f'check_{A.what}'](A)
