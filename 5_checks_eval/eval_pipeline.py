"""Whole pipeline on VALIDATION scenes: student inputs -> stage-1 support -> stage-2 features -> Gaussian rendering, with
the existing renderer and metrics (evaluate.py). Methods: B (real evidence: current + history), pipeline, teacher.
  python eval_pipeline.py --out DIR [--geo ckpt] [--feat ckpt] [--scenes ...] [--all-chunks] [--shard i n]
Without --geo the support is the teacher's (monitoring of stage 2 alone, not an inference result); without --feat only the
support is evaluated. Support statistics use teacher labels and the LiDAR map (evaluation only). Test stays isolated."""
import argparse, json, os, time
from collections import defaultdict
from torchvision.utils import save_image
from pipeline import *
from evaluate import SHOW_CAMS, geometry_metrics, image_metrics, lidar_map, load_model, render_method, teacher_tokens, token_scene
from quick_eval import VAL_ITEMS, all_targets
from scipy.spatial import cKDTree

REGIONS_ = ['all', 'A', 'B', 'C', 'static', 'vehicle']


def support_stats(s, support, h=True):
    out = {}
    for (branch, grid), m in zip(grids(s), support):
        cand = open_voxels(grid, h)
        gen = m & cand
        label = grid['label']
        for name, x in [('generated', gen), ('teacher', cand & (label == 1)), ('hit_teacher', gen & (label == 1)), ('in_unknown', gen & (label == -1)),
                        ('in_free', gen & (label == 0)), ('keep', grid['fix'][h]['keep'])]:
            out[f'{branch}/{name}'] = out.get(f'{branch}/{name}', 0) + int(x.sum())
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--geo')
    ap.add_argument('--feat')
    ap.add_argument('--scenes', nargs='*')
    ap.add_argument('--all-chunks', action='store_true', help='every cached chunk (default: the third, as quick_eval)')
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--threshold', type=float, default=SUPPORT_THRESHOLD)
    A = ap.parse_args()
    scenes = (A.scenes or VAL_ITEMS)[A.shard[0]::A.shard[1]]
    assert all(SPLIT_OF[s] == 'val' for s in scenes)
    os.makedirs(A.out, exist_ok=True)
    norm, dec, M = load_norm(), Decoders(), Metrics()
    geo = load_model(A.geo) if A.geo else None
    feat = None
    if A.feat:
        feat = build_feature().eval()
        state = torch.load(A.feat)
        feat.load_state_dict(state['model'] if 'model' in state else state)
    for scene in scenes:
        data = SceneData(scene)
        cloud = lidar_map(data.sc)
        chunks = data.chunks if A.all_chunks else [data.chunks[min(2, len(data.chunks) - 1)]]
        for k in chunks:
            s = all_targets(data, assemble(data, k, None, norm, lo=ego_domain(data.sc, k)))
            name = f'{scene}_c{k}'
            t0 = time.time()
            if geo is not None:
                support = predict_support(geo, s, threshold=A.threshold)
            else:
                support = [g['fix'][True]['keep'] | (open_voxels(g, True) & (g['label'] == 1)) for _, g in grids(s)]
            torch.cuda.synchronize()
            out = dict(scene=scene, chunk=k, support_source='stage1' if geo is not None else 'teacher', geometry_seconds=time.time() - t0,
                       support=support_stats(s, support))
            centres = grid_centres(s['lo'], s['shape'])
            keep = s['fix'][True]['keep'].reshape(-1)
            X = torch.cat([s['fix'][True]['tok']['anchor'], centres[support[0].reshape(-1) & ~keep]])
            methods = dict(B=token_scene(dec, s, fuse(s['evidence']['current'], s['evidence']['history'], s['lo'], s['shape']),
                                         {o['inst']: fuse(o['tokens']['current'], o['tokens']['history'], o['lo'], o['shape']) for o in s['objects']}),
                           teacher=token_scene(dec, s, *teacher_tokens(data.teacher)))
            if feat is not None:
                t0 = time.time()
                result = sample_features(feat, s, support, 100)
                torch.cuda.synchronize()
                out['feature_seconds'] = time.time() - t0
                methods['pipeline'] = completed_scene(dec, s, result, norm, SUPPORT_THRESHOLD)
                X = methods['pipeline'][2]['static'][1]               # decoded anchors (voxel centre + generated offset)
            lo, hi = s['lo'].numpy() * VOX, (s['lo'] + s['shape']).numpy() * VOX
            ref = cKDTree(cloud[((cloud >= lo - 1) & (cloud < hi + 1)).all(1)])
            lidar = lambda x: dict(geometry_metrics(cloud, s, dict(static=(None, x))),
                                   unsupported=float((ref.query(x.cpu().numpy(), distance_upper_bound=1.0, workers=-1)[0] > 1.0).mean()),
                                   anchors=len(x))
            out['lidar'] = dict(support=lidar(X), B=lidar(methods['B'][2]['static'][1]), teacher=lidar(methods['teacher'][2]['static'][1]))
            ctx = context_gaussians(dec, s['context'])
            rows, views = {n: [] for n in methods}, defaultdict(list)
            mid = data.sc.chunks[k][len(data.sc.chunks[k]) // 2]
            for target in s['targets']:
                for n, sc_ in methods.items():
                    img, depth, alpha, veh = render_method(dec, s, sc_[0], sc_[1], ctx, target)
                    rows[n].append(image_metrics(M, s, target, target['regions'], img, depth, alpha, veh))
                    if target['t'] == mid and target['c'] in SHOW_CAMS:
                        views[target['c']].append(torch.where(target['mask'][None], img, img * 0.35))
                if target['t'] == mid and target['c'] in SHOW_CAMS:
                    views[target['c']].append(target['image'])
            out['render'] = {n: {r: {key: float(np.mean([x[r][key] for x in rr if r in x])) for key in ['lpips', 'psnr', 'coverage']}
                                 for r in REGIONS_ if any(r in x for x in rr)} for n, rr in rows.items()}
            out['gaussians'] = {n: int(sum(len(p[0]) for p in m[0]) + sum(len(g[0]) for g in m[1].values())) for n, m in methods.items()}
            cams = [c for c in SHOW_CAMS if c in views]
            save_image(torch.stack([x for row in zip(*[views[c] for c in cams]) for x in row]), f'{A.out}/{name}_views.png', nrow=len(cams))
            json.dump(out, open(f'{A.out}/{name}.json', 'w'), indent=1)
            print(name, json.dumps(dict(support=out['support'], lidar=out['lidar']['support'], gaussians=out['gaussians'],
                                        lpips={n: {r: round(v['lpips'], 3) for r, v in x.items()} for n, x in out['render'].items()})), flush=True)
    print('peak %.1f GB' % (torch.cuda.max_memory_allocated() / 2**30))
