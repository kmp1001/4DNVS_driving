"""results/manifest.json: sha256 of every input of the formal training (weights, PCA, normalisation, all caches)."""
import hashlib, json, os, time
from concurrent.futures import ThreadPoolExecutor
from teacher import *
from dataset import NORM, load_norm


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return path, h.hexdigest()


if __name__ == '__main__':
    load_norm()
    scenes = scene_names('train') + scene_names('val')
    files = dict(object_encoder_decoder=OBJ_WEIGHTS, g0=G0, pca=PCA_PATH, normalisation=NORM)
    groups = dict(static_evidence=[f'{CACHE}/evidence/{s}.pt' for s in scenes], object_evidence=[f'{CACHE}/evidence_obj_{OBJ_TAG}/{s}.pt' for s in scenes],
                  static_teacher_v2=[teacher_files(s)[0] for s in scenes], object_teacher=[teacher_files(s)[1] for s in scenes],
                  scenario=[f'{CACHE}/scenario/{s}.npz' for s in scenes])
    with ThreadPoolExecutor(8) as pool:
        out = dict(created=time.strftime('%F %T'), representation=OBJ_TAG, teacher_rule='teacher_v2 (distance-aware, veto 1.25)',
                   files={n: dict(zip(('path', 'sha256'), sha(p))) for n, p in files.items()},
                   caches={n: dict(pool.map(sha, paths)) for n, paths in groups.items()})
    for s in scenes:
        for p in [f'{CACHE}/evidence_obj_{OBJ_TAG}/{s}.pt', teacher_files(s)[1]]:
            assert torch.load(p)['repr'] == OBJ_TAG, p
    json.dump(out, open(f'{S9}/results/manifest.json', 'w'), indent=1)
    print('manifest:', {n: len(v) for n, v in out['caches'].items()}, {n: v['sha256'][:12] for n, v in out['files'].items()})
