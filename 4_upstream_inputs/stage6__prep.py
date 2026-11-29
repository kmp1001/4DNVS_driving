"""Stage-6 copy of stage3/scripts/prep_nus_full.py: scenes given on the command line (default: the two measurement
scenes), output data/prepared_s6/<scene>, middle-of-interval sweeps for ALL six cameras (t = 500 + k)."""
import json, os, gc, bisect, sys
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage3/scripts')
import numpy as np
from nus_boxes import quat_T, box_at, inside

W = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
NUS = '/fs/gamma-datasets/nuscenes'
R = f'{NUS}/v1.0-trainval'
CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_BACK']
VEH = ['vehicle.car', 'vehicle.truck', 'vehicle.bus.bendy', 'vehicle.bus.rigid', 'vehicle.trailer', 'vehicle.construction',
       'vehicle.emergency.ambulance', 'vehicle.emergency.police']
L = lambda n: json.load(open(f'{R}/{n}.json'))

names = sys.argv[1:] or json.load(open(f'{W}/stage6/data/measure.json'))['measure']
split_info = {x['scene']: x for v in json.load(open(f'{W}/stage6/data/splits_v2.json')).values() for x in v}
scene = {s['name']: s for s in L('scene')}
tok2name = {scene[n]['token']: n for n in names}
samples = [s for s in L('sample') if s['scene_token'] in tok2name]
sample = {s['token']: s for s in samples}
sensor = {s['token']: s['channel'] for s in L('sensor')}
calib = {c['token']: c for c in L('calibrated_sensor')}
category = {c['token']: c for c in L('category')}
instance = {i['token']: i for i in L('instance')}
print('sample_data', flush=True)
sd = {n: {c: [] for c in CAMS + ['LIDAR_TOP']} for n in names}
for d in L('sample_data'):
    s = sample.get(d['sample_token'])
    if s is None:
        continue
    ch = sensor[calib[d['calibrated_sensor_token']]['sensor_token']]
    n = tok2name[s['scene_token']]
    if ch in sd[n]:
        sd[n][ch].append(d)
gc.collect()
need = {d['ego_pose_token'] for n in names for c in sd[n] for d in sd[n][c]}
print('ego_pose', flush=True)
ep = {e['token']: e for e in L('ego_pose') if e['token'] in need}
gc.collect()
anns = {}
for a in L('sample_annotation'):
    if a['sample_token'] in sample:
        anns.setdefault(a['sample_token'], []).append(a)
panoptic = {p['sample_data_token']: p['filename'] for p in L('panoptic')}


def s2g(d):
    c, e = calib[d['calibrated_sensor_token']], ep[d['ego_pose_token']]
    return quat_T(e['rotation'], e['translation']) @ quat_T(c['rotation'], c['translation'])


for n in names:
    short = n.replace('scene-', 'nus_')
    out = f'{W}/data/prepared_s6/{short}'
    for sub in ['images', 'lidar', 'seg', 'sky_masks']:
        os.makedirs(f'{out}/{sub}', exist_ok=True)
    for c in sd[n]:
        sd[n][c].sort(key=lambda d: d['timestamp'])
    kfs = sorted([s for s in samples if s['scene_token'] == scene[n]['token']], key=lambda s: s['timestamp'])
    key = {c: {d['sample_token']: d for d in sd[n][c] if d['is_key_frame']} for c in sd[n]}
    K = np.zeros((600, 6, 3, 3)); c2w = np.zeros((600, 6, 4, 4)); size = np.tile([1600, 900], (6, 1))
    times = {}

    def add(t, c, d):
        dst = f'{out}/images/{t:03d}_{c}.jpg'
        if not os.path.islink(dst):
            os.symlink(f"{NUS}/{d['filename']}", dst)
        K[t, c] = calib[d['calibrated_sensor_token']]['camera_intrinsic']
        c2w[t, c] = s2g(d)
        times[f'{t}_{c}'] = d['timestamp'] * 1e-6

    boxes, inst, pano = [], {}, {}
    for k, s in enumerate(kfs):
        bx = []
        for a in anns.get(s['token'], []):
            i = a['instance_token']
            cat = category[instance[i]['category_token']]['name']
            inst.setdefault(i, dict(category=cat, centers=[]))['centers'].append(a['translation'])
            bx.append(dict(inst=i, center=a['translation'], size=a['size'], quat=a['rotation'],
                           visibility=int(a['visibility_token'] or 0), n_lidar=a['num_lidar_pts']))
        boxes.append(dict(time=s['timestamp'] * 1e-6, boxes=bx))
    for i, v in inst.items():
        c = np.array(v.pop('centers'))
        v['moving'] = bool(np.linalg.norm(c.max(0) - c.min(0)) > 1.0)
        v['vehicle'] = v['category'] in VEH
    origin = None
    for k, s in enumerate(kfs):
        ld = key['LIDAR_TOP'][s['token']]
        pts = np.fromfile(f"{NUS}/{ld['filename']}", np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
        keep = np.linalg.norm(pts[:, :2], axis=1) > 2.0
        l2w = s2g(ld)
        for c, cam in enumerate(CAMS):
            d = key[cam][s['token']]
            add(k, c, d)
            M = np.linalg.inv(c2w[k, c]) @ l2w
            p = pts[keep] @ M[:3, :3].T + M[:3, 3]
            p = p[p[:, 2] > 1.0]
            uv = p @ K[k, c].T
            uv = uv[:, :2] / uv[:, 2:]
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < 1600) & (uv[:, 1] >= 0) & (uv[:, 1] < 900)
            np.save(f'{out}/lidar/{k:03d}_{c}.npy', np.concatenate([uv[ok], p[ok, 2:]], 1).astype(np.float32))
        if origin is None:
            origin = c2w[0, 0][:3, 3].copy()
        lab = np.load(f"{NUS}/{panoptic[ld['token']]}")['data']
        veh_idx = [cc['index'] for cc in category.values() if cc['name'] in VEH]
        sel = np.isin(lab // 1000, veh_idx) & keep
        pano[str(k)] = (pts[sel] @ l2w[:3, :3].T + l2w[:3, 3] - origin).astype(np.float32)
    front = sd[n]['CAM_FRONT']
    fts = [d['timestamp'] for d in front]
    sweeps = []
    for k in range(len(kfs) - 1):
        a, b = key['CAM_FRONT'][kfs[k]['token']]['timestamp'], key['CAM_FRONT'][kfs[k + 1]['token']]['timestamp']
        i = bisect.bisect_left(fts, (a + b) / 2)
        j = min([x for x in (i - 1, i) if 0 <= x < len(fts)], key=lambda x: abs(fts[x] - (a + b) / 2))
        assert a < fts[j] < b
        add(500 + k, 0, front[j]); sweeps.append(k)
        for c, cam in enumerate(CAMS[1:], 1):                 # the same instant for the other cameras
            lst = sd[n][cam]
            ts = [d['timestamp'] for d in lst]
            i2 = bisect.bisect_left(ts, fts[j])
            j2 = min([x for x in (i2 - 1, i2) if 0 <= x < len(ts)], key=lambda x: abs(ts[x] - fts[j]))
            add(500 + k, c, lst[j2])
    np.savez(f'{out}/calib.npz', K=K, c2w=c2w, size=size)
    # ---- accumulated static LiDAR map
    cloud = []
    moving = {i for i, v in inst.items() if v['moving']}
    for d in sd[n]['LIDAR_TOP']:
        pts = np.fromfile(f"{NUS}/{d['filename']}", np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
        pts = pts[np.linalg.norm(pts[:, :2], axis=1) > 2.0]
        M = s2g(d)
        p = pts @ M[:3, :3].T + M[:3, 3]
        t = d['timestamp'] * 1e-6
        drop = np.zeros(len(p), bool)
        for i in moving:
            b = box_at(boxes, i, t)
            if b is not None:
                drop |= inside(p, b, 0.2)
        cloud.append((p[~drop] - origin).astype(np.float32))
    cloud = np.concatenate(cloud)
    _, first = np.unique(np.floor(cloud / 0.1).astype(np.int64), axis=0, return_index=True)
    np.save(f'{out}/lidar_map.npy', cloud[first])
    np.savez(f'{out}/panoptic_veh.npz', **pano)
    meta = dict(scene=short, dataset='nuscenes', n_cams=6, cams=CAMS, n_keyframes=len(kfs), sweeps=sweeps, times=times,
                boxes=boxes, instances=inst, origin=origin.tolist(), description=scene[n]['description'],
                category='stage6', usable_chunks=split_info[n]['usable_chunks'])
    json.dump(meta, open(f'{out}/meta.json', 'w'))
    p = c2w[:len(kfs), 0, :3, 3]
    print(short, 'keyframes', len(kfs), 'instances', len(inst), 'moving', len(moving), 'map points', len(first),
          'path length m', round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 1), flush=True)
