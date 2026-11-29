"""After the V2 overfit run, nothing is trained: (1) the final V2 weights on the validation sample nus_0315 (same sample,
targets and seed as stage 1; NOT a training sample) -> results/v2_overfit/val_nus0315.json + images; (2) check (c)
follow-up: the history-dropped sampler output of a sample against the same scene without any past chunk differed by
~1e-2 although all inputs were identical -> repeat of the same input, then both with deterministic kernels
-> results/v2_checks/history_dropout_repeat.json"""
import copy, json
from quick_eval import *

S_RUN = f'{S9}/results/v2_overfit'
norm, dec, M = load_norm(), Decoders(), Metrics()
net = load_model(f'{S_RUN}/model_3000.pt')

data = SceneData('nus_0315')
s = val_item(data, norm)
item = eval_item(net, dec, M, data, s, norm, 100, f'{S_RUN}/val_nus0315')
json.dump(item, open(f'{S_RUN}/val_nus0315.json', 'w'))
print('nus_0315 chunk', item['chunk'], 'done', flush=True)

p = json.load(open(f'{S_RUN}/overfit_samples.json'))[0]
data = SceneData(p['scene'])
s = assemble(data, p['chunk'], np.random.default_rng(p['seed']), norm)
k = s['chunk']
only = copy.copy(data)
pick = lambda tok: {name: x[tok['chunk'] == k] for name, x in tok.items()}
only.static, only.objects = pick(data.static), {i: pick(t) for i, t in data.objects.items()}
only.views, only.chunks = {k: data.views[k]}, [k]
q = assemble(only, k, None, norm, lo=s['lo'])
run = lambda x: sample(net, [x], norm, 100, steps=10, use_history=False)[0]
diff = lambda a, b: dict(y=float((a['y'] - b['y']).abs().max()), occ=float((a['occ'] - b['occ']).abs().max()))
out = dict(scene=p['scene'], chunk=k, ego_equal=bool(torch.equal(torch.as_tensor(s['ego_pos']), torch.as_tensor(q['ego_pos']))) and s['ego_heading'] == q['ego_heading'])
a = run(s)
out['default_same_input_twice'] = diff(a, run(s))
out['default_dropped_vs_no_past'] = diff(a, run(q))
torch.use_deterministic_algorithms(True, warn_only=True)
a = run(s)
out['deterministic_same_input_twice'] = diff(a, run(s))
out['deterministic_dropped_vs_no_past'] = diff(a, run(q))
json.dump(out, open(f'{S9}/results/v2_checks/history_dropout_repeat.json', 'w'), indent=1)
print(out)
