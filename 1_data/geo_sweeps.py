"""Raw LIDAR_TOP sweeps of a few scenes (every sweep of the scene) as rays, for the geometry-only supervision (labels and
losses only, never a model input). -> cache/lidar_rays/<scene>.npz in global coordinates minus the prepared scene origin
(the frame of lidar_map.npy): xyz [N,3] float32 points, sweep [N] int32, origin [S,3] float32 sensor positions, time [S].
Points within 2 m of the sensor in xy are dropped (as stage-6 prep).   python geo_sweeps.py nus_0420 ..."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage3/scripts')
from nus_boxes import quat_T

W = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
NUS = '/fs/gamma-datasets/nuscenes'
OUT = f'{W}/stage9/cache/lidar_rays'
L = lambda n: json.load(open(f'{NUS}/v1.0-trainval/{n}.json'))


def read(job):
    filename, T, origin = job
    pts = np.fromfile(f'{NUS}/{filename}', np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    pts = pts[np.linalg.norm(pts[:, :2], axis=1) > 2.0]
    return (pts @ T[:3, :3].T + T[:3, 3] - origin).astype(np.float32), (T[:3, 3] - origin).astype(np.float32)


if __name__ == '__main__':
    names = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    scene = {s['name'].replace('scene-', 'nus_'): s['token'] for s in L('scene')}
    tok2name = {scene[n]: n for n in names}
    samples = {s['token']: tok2name[s['scene_token']] for s in L('sample') if s['scene_token'] in tok2name}
    lidar_sensor = {s['token'] for s in L('sensor') if s['channel'] == 'LIDAR_TOP'}
    calib = {c['token']: c for c in L('calibrated_sensor') if c['sensor_token'] in lidar_sensor}
    sd = {n: [] for n in names}
    for d in L('sample_data'):
        if d['calibrated_sensor_token'] in calib and d['sample_token'] in samples:
            sd[samples[d['sample_token']]].append(d)
    need = {d['ego_pose_token'] for n in names for d in sd[n]}
    ep = {e['token']: e for e in L('ego_pose') if e['token'] in need}
    for n in names:
        origin = np.array(json.load(open(f'{W}/data/prepared_s6/{n}/meta.json'))['origin'])
        sweeps = sorted(sd[n], key=lambda d: d['timestamp'])
        jobs = []
        for d in sweeps:
            c, e = calib[d['calibrated_sensor_token']], ep[d['ego_pose_token']]
            jobs.append((d['filename'], quat_T(e['rotation'], e['translation']) @ quat_T(c['rotation'], c['translation']), origin))
        with Pool(8) as pool:
            res = pool.map(read, jobs)
        xyz = np.concatenate([r[0] for r in res])
        np.savez(f'{OUT}/{n}.npz', xyz=xyz, sweep=np.concatenate([np.full(len(r[0]), j, np.int32) for j, r in enumerate(res)]),
                 origin=np.stack([r[1] for r in res]), time=np.array([d['timestamp'] * 1e-6 for d in sweeps]))
        print(n, 'sweeps', len(res), 'points', len(xyz), flush=True)
