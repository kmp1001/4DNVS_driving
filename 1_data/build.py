"""Build the Stage-9 caches.
  python build.py evidence [scenes...]            -> cache/evidence/<scene>.pt          (student inputs only)
  python build.py teacher [scenes...]             -> cache/teacher/<scene>_global.pt
  python build.py teacher --per-chunk [scenes...] -> cache/teacher/<scene>_chunk<k>.pt  (comparison only)
  python build.py norm [--out F] [scenes...]      -> cache/norm.pt  (training scenes with a global teacher)
(scenario maps: scenario.py, CPU.) --shard i n splits the scene list over processes / GPUs.
NOTE: the caches hold vehicle codes of the CURRENT dynamic representation; do not run all scenes before the Object
Decoder / dynamic encoder decision is final."""
import argparse, json, os, time
from dataset import *


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['evidence', 'teacher', 'norm'])
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--per-chunk', action='store_true')
    ap.add_argument('--out', default=NORM, help='norm: output file')
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    A = ap.parse_intermixed_args()
    scenes = A.scenes or (scene_names('train') if A.what == 'norm' else scene_names('train') + scene_names('val'))
    assert all(SPLIT_OF[s] in ('train', 'val') for s in scenes)
    if A.what == 'norm':
        compute_norm(scenes, A.out)
        raise SystemExit
    g0, (mu, V) = load_g0(), pca16()
    os.makedirs(f'{CACHE}/log', exist_ok=True)
    for s in scenes[A.shard[0]::A.shard[1]]:
        sc = Scene6(s)
        todo = [('', None)] if A.what == 'evidence' else ([(f'_chunk{k}', [k]) for k in sorted(sc.chunks)] if A.per_chunk else [('_global', sorted(sc.chunks))])
        for suffix, chunks in todo:
            path = f'{CACHE}/{A.what}/{s}{suffix}.pt'
            if os.path.exists(path):
                continue
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            if A.what == 'evidence':
                out = build_bank(sc, g0, mu, V)
                tokens = dict(static=len(out['static']['idx']), vehicles=len(out['objects']), vehicle_tokens=sum(len(t['idx']) for t in out['objects'].values()))
            else:
                out = build_teacher(sc, g0, mu, V, chunks)
                tokens = dict(static=len(out['static']['idx']), vehicles=len(out['objects']), vehicle_tokens=sum(len(t['idx']) for t in out['objects'].values()),
                              static_stats=out['static_stats'])
            save(out, path)
            rec = dict(file=path, seconds=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       bytes=os.path.getsize(path), **tokens)
            json.dump(rec, open(f'{CACHE}/log/{A.what}_{s}{suffix}.json', 'w'))
            print(json.dumps(rec), flush=True)
