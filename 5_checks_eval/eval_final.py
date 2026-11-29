"""Final Feature Diffusion localisation experiment (user 2026-11-29). No training. All cached chunks of the 8 validation
scenes (test stays isolated). Same evidence, context, target views and decoding rule for every configuration
(flow.completed_scene: keep voxels = raw real tokens; every other support voxel decoded with the decoder opacity):
  B              keep (current + retrieved history) only
  pred_5000      stage-1 support (5000 steps, sigmoid >= 0.5) + stage-2 features at 5000 steps
  teacher_5000   teacher support (keep + teacher occupied) + stage-2 features at 5000 steps
  teacher_latent teacher support + teacher offset / code outside keep (keep stays the real evidence of B)
  teacher_1000   teacher support + stage-2 features at 1000 steps
Fixed sampling protocol: 25 Euler steps, seed 100 (the noise of a voxel does not depend on the support or checkpoint),
deterministic kernels. Pixel regions: those of the evaluator, plus
  new      evaluated pixels B does not cover (alpha < 0.5) and ALL four completed configurations cover: appearance of the
           newly generated content on identical pixels (independent of coverage differences)
  covered  evaluated pixels B does cover: what the added Gaussians do to existing evidence
  python eval_final.py --shard i n"""
import argparse, json, os, time
from collections import defaultdict
from torchvision.utils import save_image
from pipeline import *
from evaluate import SHOW_CAMS, geometry_metrics, image_metrics, lidar_map, load_model, render_method
from quick_eval import all_targets

OUT = f'{S9}/results/pipe_final'
CKPT = f'{S9}/results/pipe_feat/model_{{}}.pt'
GEO = f'{S9}/results/pipe_geo/model_5000.pt'
CONFIGS = ['B', 'pred_5000', 'teacher_5000', 'teacher_latent', 'teacher_1000']
GENERATED = CONFIGS[1:]
REGIONS_ = ['all', 'A', 'B', 'C', 'static', 'vehicle', 'new', 'covered']
SEED = 100


def fixed_result(support, ys):
    """result dict of completed_scene for given variables on a support."""
    occ = [torch.where(m, KEEP_LOGIT, -100.0) for m in support]
    return dict(y=ys[0], occ=occ[0], objects=list(zip(ys[1:], occ[1:])), use_history=True)


def latent_errors(s, result, norm):
    """generated against teacher variables on the teacher voxels outside keep (static and vehicles pooled)."""
    off, code = [], []
    for (branch, grid), y in zip(grids(s), [result['y']] + [y for y, _ in result['objects']]):
        m = open_voxels(grid, True) & (grid['label'] == 1)
        teacher = (grid['y'] - norm[branch]['y_mean']) / norm[branch]['y_std']
        d = y[m] - teacher[m]
        off.append((d[:, :3] * norm[branch]['y_std'][:3] * VOX).norm(dim=1))
        code.append(d[:, 3:].pow(2).mean(1))
    off, code = torch.cat(off), torch.cat(code)
    return dict(voxels=len(off), offset_error_m=float(off.mean()), code_mse_normalised=float(code.mean())) if len(off) else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    A = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(f'{OUT}/images', exist_ok=True)
    norm, dec, M = load_norm(), Decoders(), Metrics()
    geo = load_model(GEO)
    feat = {}
    for step in [1000, 5000]:
        feat[step] = build_feature(CKPT.format(step)).eval().requires_grad_(False)
    for scene in scene_names('val')[A.shard[0]::A.shard[1]]:
        data = SceneData(scene)
        cloud = lidar_map(data.sc)
        for k in data.chunks:
            name = f'{scene}_c{k}'
            if os.path.exists(f'{OUT}/{name}.json'):
                continue
            t0 = time.time()
            s = all_targets(data, assemble(data, k, None, norm, lo=ego_domain(data.sc, k)))
            keep = [g['fix'][True]['keep'] for _, g in grids(s)]
            teacher = [training_support(g, True)[0] for _, g in grids(s)]
            pred = predict_support(geo, s)
            latent = [(g['y'] - norm[b]['y_mean']) / norm[b]['y_std'] for b, g in grids(s)]
            results = dict(B=fixed_result(keep, [torch.zeros_like(y) for y in latent]),
                           pred_5000=sample_features(feat[5000], s, pred, SEED),
                           teacher_5000=sample_features(feat[5000], s, teacher, SEED),
                           teacher_latent=fixed_result(teacher, latent),
                           teacher_1000=sample_features(feat[1000], s, teacher, SEED))
            scenes = {n: completed_scene(dec, s, results[n], norm, SUPPORT_THRESHOLD) for n in CONFIGS}
            out = dict(scene=scene, chunk=k, chunk_order=data.chunks.index(k))
            out['latent'] = {n: latent_errors(s, results[n], norm) for n in ['teacher_5000', 'teacher_1000']}
            out['support'] = {}
            for n, support in [('pred', pred), ('teacher', teacher)]:
                c = defaultdict(int)
                for (branch, grid), m in zip(grids(s), support):
                    gen = m & open_voxels(grid, True)
                    c[f'{branch}/generated'] += int(gen.sum())
                    for lname, value in [('occupied', 1), ('unknown', -1), ('free', 0)]:
                        c[f'{branch}/{lname}'] += int((gen & (grid['label'] == value)).sum())
                out['support'][n] = dict(c)
            out['gaussians'] = {n: int(sum(len(p[0]) for p in x[0]) + sum(len(g[0]) for g in x[1].values())) for n, x in scenes.items()}
            out['lidar'] = {n: geometry_metrics(cloud, s, x[2]) for n, x in scenes.items()}
            ctx = context_gaussians(dec, s['context'])
            rows, pixels, views = {n: [] for n in CONFIGS}, defaultdict(int), defaultdict(list)
            mid = data.sc.chunks[k][len(data.sc.chunks[k]) // 2]
            for target in s['targets']:
                renders = {n: render_method(dec, s, scenes[n][0], scenes[n][1], ctx, target) for n in CONFIGS}
                covered = renders['B'][2] >= 0.5
                new = target['mask'] & ~covered
                for n in GENERATED:
                    new &= renders[n][2] >= 0.5
                regions = dict(target['regions'], new=new, covered=target['mask'] & covered)
                for r in REGIONS_:
                    pixels[r] += int(regions[r].sum())
                for n, (img, depth, alpha, veh) in renders.items():
                    rows[n].append(image_metrics(M, s, target, regions, img, depth, alpha, veh))
                    if target['t'] == mid and target['c'] in SHOW_CAMS:
                        views[target['c']].append(torch.where(target['mask'][None], img, img * 0.35))
                if target['t'] == mid and target['c'] in SHOW_CAMS:
                    views[target['c']].append(target['image'])
            out['pixels'] = dict(pixels)
            out['render'] = {n: {r: dict({key: float(np.mean([x[r][key] for x in rr if r in x])) for key in ['lpips', 'psnr', 'coverage']},
                                         targets=sum(r in x for x in rr)) for r in REGIONS_ if any(r in x for x in rr)} for n, rr in rows.items()}
            cams = [c for c in SHOW_CAMS if c in views]
            save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), f'{OUT}/images/{name}.png', nrow=len(cams))
            out['seconds'] = time.time() - t0
            json.dump(out, open(f'{OUT}/{name}.json.tmp', 'w'), indent=1)
            os.replace(f'{OUT}/{name}.json.tmp', f'{OUT}/{name}.json')
            print(name, '%.0fs' % out['seconds'], 'new LPIPS', {n: round(v['new']['lpips'], 3) for n, v in out['render'].items() if 'new' in v},
                  'all', {n: round(v['all']['lpips'], 3) for n, v in out['render'].items()}, flush=True)
    print('done, peak %.1f GB' % (torch.cuda.max_memory_allocated() / 2**30))
