"""V2 checks before the one overfit run (nothing is trained, no weights written): (a) weight transfer, (b) keep voxels,
(c) history dropout, (d) free / teacher conflicts, (e) rendering supervision of all four samples, plus one evaluation
item and the gradient-norm path so the training job's evaluation is known to run. -> results/v2_checks/checks.json"""
import copy, json, os, time
from quick_eval import *
from train_flow import grad_norms
from dit import HierarchicalDiT

OUT = f'{S9}/results/v2_checks'
RUN = f'{S9}/results/sanity_final'
INIT = f'{S9}/results/train/model_1000.pt'
rep = {}
t_start = time.time()


def note(name, value):
    rep[name] = value
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f'{OUT}/checks.json', 'w'), indent=1)
    print(name, json.dumps(value), f'[{time.time() - t_start:.0f}s]', flush=True)


def equal(a, b):
    return a.shape == b.shape and bool((a == b).all())


norm, dec, M = load_norm(), Decoders(), Metrics()
picks = json.load(open(f'{RUN}/overfit_samples.json'))
cache, samples = {}, []
for p in picks:
    data = cache.setdefault(p['scene'], SceneData(p['scene']))
    samples.append((data, all_targets(data, assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm, render=True))))
grids = lambda s: [s] + s['objects']

# ---------------------------------------------------------------- (a) weight transfer
v1 = torch.load(INIT)
old = HierarchicalDiT(STATIC_COND - 1, OBJECT_COND - 1, TRAJ_C).cuda().eval()
old.load_state_dict(v1)
net = build_model().eval()
net.load_state_dict(expand_v1_state(v1))
a = {}
for name in ['static_in.weight', 'object_in.weight']:
    W, Wn = v1[name], net.state_dict()[name]
    C = W.shape[1] // 8
    a[name] = dict(old_columns=W.shape[1], new_columns=Wn.shape[1], copied_per_voxel=all(equal(Wn[:, v * (C + 1):v * (C + 1) + C], W[:, v * C:(v + 1) * C].cuda()) for v in range(8)),
                   new_columns_zero=all(bool((Wn[:, v * (C + 1) + C] == 0).all()) for v in range(8)))
a['other_weights_identical'] = all(equal(net.state_dict()[n].cpu(), v1[n].cpu()) for n in v1 if n not in a)
for n, (data, s) in enumerate(samples):
    g = torch.Generator('cuda').manual_seed(n)
    batch = conditions(s)
    batch_old = dict(batch, static_cond=batch['static_cond'][..., :-1], objects=[dict(o, cond=o['cond'][..., :-1]) for o in batch['objects']])
    y = torch.randn(1, *s['shape'].tolist(), Y_C, device='cuda', generator=g)
    yo = [[torch.randn(*o['shape'].tolist(), Y_C, device='cuda', generator=g) for o in s['objects']]]
    t = torch.tensor([0.6], device='cuda')
    for prec in ['fp32', 'bf16']:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=prec == 'bf16'):
            o1, o2 = old([batch_old], y, yo, t), net([batch], y, yo, t)
        flat = lambda o: torch.cat([o[0].flatten(), o[1].flatten()] + [x.flatten() for r in o[2] for p_ in r for x in p_])
        x1, x2 = flat(o1), flat(o2)
        a[f'sample{n}_{prec}'] = dict(max_abs_diff=float((x1 - x2).abs().max()), output_abs_mean=float(x1.abs().mean()),
                                      keep_channel_ones=int(batch['static_cond'][..., -1].sum()))
note('a_weight_transfer', a)
del old

# ---------------------------------------------------------------- (b) keep voxels  and  (d) conflicts
b, d = {}, {}
for n, (data, s) in enumerate(samples):
    r = {}
    for h in (True, False):
        exact = True
        for gr in grids(s):
            nm = norm['static' if gr is s else 'object']
            f = gr['fix'][h]
            sup = supervision(gr['label'], f)[0]
            for tv in [0.0, 0.3, 0.75, 1.0]:
                yt, _ = noisy_state(sup, gr['y'], torch.tensor(tv, device='cuda'), nm, torch.Generator('cuda').manual_seed(1), f)
                exact &= equal(yt[f['keep']], f['y_ev'][f['keep']])
        r[f'noisy_state_keep_equals_evidence_h{int(h)}'] = exact
    # sampler: the input of every model call
    calls, ok = [], []

    def hook(module, args):
        y_static, y_objects = args[1], args[2]
        f = s['fix'][True]
        good = equal(y_static[0][f['keep']], f['y_ev'][f['keep']])
        for o, y in zip(s['objects'], y_objects[0]):
            good &= equal(y[o['fix'][True]['keep']], o['fix'][True]['y_ev'][o['fix'][True]['keep']])
        ok.append(good)

    handle = net.register_forward_pre_hook(hook)
    result = sample(net, [s], norm, 100 + n)[0]
    handle.remove()
    r['sampler_calls'] = len(ok)
    r['sampler_keep_equals_evidence_every_call'] = all(ok)
    f = s['fix'][True]
    r['sampler_final_keep_equals_evidence'] = equal(result['y'][f['keep']], f['y_ev'][f['keep']])
    r['sampler_keep_occupancy_prob_min'] = float(torch.sigmoid(result['occ'][f['keep']]).min())
    # training / evaluation rendering rule: keep Gaussians are the raw decoded tokens; with every other voxel empty the
    # scene renders exactly like the evidence-only fusion B
    g_train = grid_gaussians(dec, dec.static, f, result['y'], result['occ'], s['lo'], s['shape'], norm['static'])[0]
    ref = token_gaussians(dec, dec.static, f['tok'])
    r['keep_gaussians_equal_raw_decoder'] = all(equal(x[:len(z)], z) for x, z in zip(g_train, ref))
    empty = dict(y=result['y'], occ=torch.full_like(result['occ'], -30), use_history=True,
                 objects=[(y, torch.full_like(o_, -30)) for y, o_ in result['objects']])
    scene_e = diffusion_scene(dec, s, empty, norm, THRESHOLD)
    scene_b = token_scene(dec, s, fuse(s['evidence']['current'], s['evidence']['history'], s['lo'], s['shape']),
                          {o['inst']: fuse(o['tokens']['current'], o['tokens']['history'], o['lo'], o['shape']) for o in s['objects']})
    ctx = context_gaussians(dec, s['context'])
    r['empty_completion_vs_B_max_pixel_diff'] = max(float((render_method(dec, s, scene_e[0], scene_e[1], ctx, t)[0] -
                                                           render_method(dec, s, scene_b[0], scene_b[1], ctx, t)[0]).abs().max()) for t in s['targets'][::6])
    r['counts'] = {k: dict(keep=int(sum(g_['fix'][h]['keep'].sum() for g_ in gs)), free=int(sum(g_['fix'][h]['free'].sum() for g_ in gs)))
                   for h in (True, False) for k, gs in [(f'static_h{int(h)}', [s]), (f'object_h{int(h)}', s['objects'])] if gs}
    b[f'sample{n}'] = r
    note('b_keep', b)

    # loss gradients w.r.t. the model outputs at keep / conflict voxels (render step, with and without history)
    for h, drop in [(True, 0.0), (False, 1.0)]:
        keep_s = dict(s, targets=pick_targets(s['targets'], np.random.default_rng(n)))
        out = forward_losses(net.train(), dec, M, [keep_s], norm, np.random.default_rng(n), torch.Generator('cuda').manual_seed(n), True,
                             drop=drop, t_fixed=0.75, keep_outputs=True)
        occ, vel = out['outputs']['static']
        leaves = [occ, vel] + [x for o in out['outputs']['objects'] for x in o]
        fixes = [s['fix'][h]] + [o['fix'][h] for o in s['objects']]
        masks_keep = [m for f_ in fixes[:1] for m in (f_['keep'][None], f_['keep'][None])] + [m for f_ in fixes[1:] for m in (f_['keep'], f_['keep'])]
        conflicts = [supervision(g_['label'], f_)[3] for g_, f_ in zip(grids(s), fixes)]
        masks_conf = [conflicts[0][None], conflicts[0][None]] + [m for c in conflicts[1:] for m in (c, c)]
        gk, gc = {}, {}
        for term in ['fm_static', 'occ_static', 'sparse_static', 'free_static', 'fm_object', 'occ_object', 'sparse_object', 'free_object', 'render', 'sil']:
            if term not in out:
                continue
            grads = torch.autograd.grad(out[term], leaves, retain_graph=True, allow_unused=True)
            at = lambda masks: max([float(x[m].abs().max()) for x, m in zip(grads, masks) if x is not None and m.any()] or [0.0])
            elsewhere = max([float(x.abs().max()) for x in grads if x is not None] or [0.0])
            gk[term] = dict(at_keep=at(masks_keep), anywhere=elsewhere)
            if term not in ('render', 'sil'):                         # image losses may act on conflict voxels (they stay generated)
                gc[term] = dict(at_conflict=at(masks_conf), anywhere=elsewhere)
        del out, grads
        b[f'sample{n}'][f'loss_grad_h{int(h)}'] = gk
        conf = sum(int(c.sum()) for c in conflicts)
        exact = True
        for g_, f_, c in zip(grids(s), fixes, conflicts):
            nm = norm['static' if g_ is s else 'object']
            yt, v = noisy_state(supervision(g_['label'], f_)[0], g_['y'], torch.tensor(0.75, device='cuda'), nm, torch.Generator('cuda').manual_seed(2), f_)
            exact &= bool(torch.allclose(yt[c], -0.25 * v[c], atol=1e-6))          # null path: y_t = (1-t) e, v = -e
        d[f'sample{n}_h{int(h)}'] = dict(conflict_static=int(conflicts[0].sum()), conflict_object=conf - int(conflicts[0].sum()),
                                         teacher_occupied_nonkeep=int(sum(((g_['label'] == 1) & ~f_['keep']).sum() for g_, f_ in zip(grids(s), fixes))),
                                         conflict_on_null_path=exact, grad=gc)
    note('b_keep', b)
    note('d_conflict', d)

# ---------------------------------------------------------------- (c) history dropout: a scene without ANY past chunk
c = {}
net.eval()
for n, (data, s) in enumerate(samples):
    k = s['chunk']
    only = copy.copy(data)
    pick = lambda tok: {name: x[tok['chunk'] == k] for name, x in tok.items()}
    only.static, only.objects = pick(data.static), {i: pick(t) for i, t in data.objects.items()}
    only.views, only.chunks = {k: data.views[k]}, [k]
    q = assemble(only, k, None, norm, lo=s['lo'])
    x, y = conditions(s, False), conditions(q, False)
    same_inputs = equal(x['static_cond'], y['static_cond']) and all(equal(o['cond'], p_['cond']) and equal(o['traj'], p_['traj']) for o, p_ in zip(x['objects'], y['objects']))
    same_fix = all(equal(g1['fix'][False][key], g2['fix'][False][key]) for g1, g2 in zip(grids(s), grids(q)) for key in ('keep', 'y_ev', 'free'))
    same_tok = all(equal(g1['fix'][False]['tok'][key], g2['fix'][False]['tok'][key]) for g1, g2 in zip(grids(s), grids(q)) for key in ('idx', 'code', 'anchor'))
    ctx_q = context_tokens(only, k, s['lo'], s['shape'], [o['inst'] for o in s['objects']])
    cc = s['context_cur']
    same_ctx = all(equal(cc['static'][key], ctx_q['static'][key]) for key in ('idx', 'code', 'anchor')) and sorted(cc['objects']) == sorted(ctx_q['objects']) and \
        all(equal(cc['objects'][i][key], ctx_q['objects'][i][key]) for i in cc['objects'] for key in ('idx', 'code', 'anchor'))
    r1 = sample(net, [s], norm, 100 + n, steps=10, use_history=False)[0]
    r2 = sample(net, [q], norm, 100 + n, steps=10, use_history=False)[0]
    c[f'sample{n}'] = dict(chunk=k, past_chunks=[j for j in data.chunks if j < k], objects_equal=len(s['objects']) == len(q['objects']), model_inputs_identical=same_inputs,
                           keep_values_free_identical=same_fix, keep_tokens_identical=same_tok, render_context_identical=same_ctx,
                           history_channels_zero=bool((x['static_cond'][..., CUR_C:CUR_C + HIS_C] == 0).all()),
                           sampler_output_max_diff=float((r1['y'] - r2['y']).abs().max()), sampler_occ_max_diff=float((r1['occ'] - r2['occ']).abs().max()),
                           keep_static_with_history=int(s['fix'][True]['keep'].sum()), keep_static_dropped=int(s['fix'][False]['keep'].sum()),
                           context_static_with_history=len(s['context']['static']['idx']), context_static_dropped=len(cc['static']['idx']))
    note('c_history_dropout', c)

# ---------------------------------------------------------------- (e) rendering supervision schedule (3000 steps, 2 ranks)
counts, cams, with_c = [0] * 4, [defaultdict(int) for _ in range(4)], [0] * 4
for step in range(RENDER_EVERY, 3001, RENDER_EVERY):
    for rank in range(2):
        i = ((step // RENDER_EVERY - 1) * 2 + rank) % 4
        picked = pick_targets(samples[i][1]['targets'], np.random.default_rng([11, step, rank, 0]))
        counts[i] += 1
        with_c[i] += any(side_rear_unseen(t) for t in picked)
        for t in picked:
            cams[i][t['c']] += 1
note('e_render_supervision', dict(render_updates_per_sample=counts, updates_with_side_or_rear_unseen_view=with_c, camera_counts=[dict(x) for x in cams],
                                  pool=[dict(targets=len(s['targets']), side_rear_with_C=sum(side_rear_unseen(t) for t in s['targets']),
                                             C_pixel_share=float(sum(t['regions']['C'].sum() for t in s['targets']) / sum(t['mask'].sum() for t in s['targets'])))
                                        for _, s in samples]))

# ---------------------------------------------------------------- evaluation path of the training job
data, s = samples[0]
item = eval_item(net, dec, M, data, s, norm, 100)
gn = grad_norms(net.train(), dec, M, s, norm)
note('evaluation_path', dict(structure=item['structure'], unsupported=item['unsupported'], gaussians=item['method_gaussians'], grad_norm_terms=sorted(gn),
                             peak_gb=torch.cuda.max_memory_allocated() / 2**30))
note('seconds', time.time() - t_start)
