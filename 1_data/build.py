"""Build the Stage-9 caches (versioned; see s9.py).
  python build.py evidence [scenes]        -> cache/evidence/<scene>.pt                       static, student inputs (S1 node)
  python build.py evidence-obj [scenes]    -> cache/evidence_obj_<tag>/<scene>.pt             vehicles, frozen Object Encoder
  python build.py teacher [scenes]         -> cache/teacher_v2/<scene>_global.pt              static teacher
  python build.py teacher-obj [scenes]     -> cache/teacher_obj_<tag>/<scene>_global.pt       vehicle teacher
  python build.py teacher[-obj] --per-chunk [scenes] / --loco [scenes]   -> ..._chunk<k>.pt / cache/teacher_v2_loco
  python build.py runtime [scenes]         -> RT/<scene>/c<k>/{targets,mv}.pt (copied from the stage-6 cache)
  python build.py norm [--out F] [scenes]  -> cache/norm_<tag>.pt  (training scenes)
(scenario maps: scenario.py, CPU.) --shard i n splits the scene list over processes / GPUs (build.sbatch: 4 processes,
24 CPUs). Chunk files and segmentation maps of a scene are read by --io-threads threads ahead of use.
NOTE: vehicle caches only after the vehicle representation is accepted and frozen."""
import argparse, json, os, shutil, time
from concurrent.futures import ThreadPoolExecutor
import cv2
from dataset import *


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, f'{path}.{os.getpid()}_{os.uname().nodename}.tmp')          # unique: parallel jobs may race
    os.replace(f'{path}.{os.getpid()}_{os.uname().nodename}.tmp', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['evidence', 'evidence-obj', 'teacher', 'teacher-obj', 'runtime', 'norm'])
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--per-chunk', action='store_true')
    ap.add_argument('--loco', action='store_true', help='leave-one-chunk-out teachers (held-out check)')
    ap.add_argument('--out', default=NORM, help='norm: output file')
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--io-threads', type=int, default=4)
    ap.add_argument('--compute-threads', type=int, default=2, help='torch threads of this process')
    ap.add_argument('--root', default=CACHE, help='output root (consistency checks write elsewhere)')
    A = ap.parse_intermixed_args()
    scenes = A.scenes or (scene_names('train') if A.what == 'norm' else scene_names('train') + scene_names('val'))
    assert all(SPLIT_OF[s] in ('train', 'val') for s in scenes)
    torch.set_num_threads(A.compute_threads)
    cv2.setNumThreads(1)
    pool = ThreadPoolExecutor(A.io_threads)
    if A.what == 'norm':
        compute_norm(scenes, A.out)
        raise SystemExit
    if A.what == 'runtime':
        for s in scenes[A.shard[0]::A.shard[1]]:
            for k in sorted(Scene6(s).chunks):
                d = f'{RT}/{s}/c{k}'
                if os.path.exists(f'{d}/mv.pt'):
                    continue
                os.makedirs(d, exist_ok=True)
                shutil.copyfile(f'{ROOT}/{s}/c{k}/targets.pt', f'{d}/targets.pt')
                mv = {}
                for g in GROUPS_MV:
                    x = torch.load(f'{ROOT}/{s}/c{k}/{g}.pt', mmap=True)
                    mv[g] = dict(views=x['views'], depth=x['depth'].clone(), view_scale=x['view_scale'].clone())
                save(mv, f'{d}/mv.pt')
            print('runtime', s, flush=True)
        raise SystemExit
    vehicle = A.what.endswith('-obj')
    mu, V = pca16()
    encoder = load_object_model(OBJ_WEIGHTS).eval().requires_grad_(False) if vehicle else load_g0()
    what = 'object' if vehicle else 'static'
    os.makedirs(f'{CACHE}/log', exist_ok=True)
    for s in scenes[A.shard[0]::A.shard[1]]:
        sc = Scene6(s)
        ks = sorted(sc.chunks)
        if A.what.startswith('evidence'):
            todo = [(f"{CACHE}/{'evidence_obj_' + OBJ_TAG if vehicle else 'evidence'}/{s}.pt", None)]
        elif A.loco:
            todo = [(f'{CACHE}/teacher_v2_loco/{s}_loco{k}.pt', [j for j in ks if j != k]) for k in ks]
        else:
            scopes = [(f'chunk{k}', [k]) for k in ks] if A.per_chunk else [('global', ks)]
            todo = [(teacher_files(s, scope)[int(vehicle)], chunks) for scope, chunks in scopes]
        todo = [(path.replace(CACHE, A.root), chunks) for path, chunks in todo]
        todo = [x for x in todo if not os.path.exists(x[0])]
        if todo:
            prefetch(sc, ['mono'] if A.what.startswith('evidence') else GROUPS_MV, pool)
        for path, chunks in todo:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            if chunks is None:
                out = build_bank(sc, what, encoder, mu, V)
            else:
                out = build_teacher(sc, what, encoder, mu, V, chunks)
            tok = out.get('objects') if vehicle else None
            tokens = dict(vehicles=len(tok), vehicle_tokens=sum(len(t['idx']) for t in tok.values())) if vehicle else dict(static=len(out['static']['idx']))
            if 'static_stats' in out:
                tokens['static_stats'] = out['static_stats']
            save(out, path)
            rec = dict(file=path, seconds=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       bytes=os.path.getsize(path), **tokens)
            json.dump(rec, open(f"{CACHE}/log/{A.what}_{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-3]}.json", 'w'))
            print(json.dumps(rec), flush=True)
