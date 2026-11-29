"""Functional check of the map alignment: BEV overlay (layers, ego path, static LiDAR points near the ground) and the
road pixels of the front camera against the drivable layer.   usage: check_map.py SCENE [SCENE ...]  (CPU)"""
import json, sys
import numpy as np
from PIL import Image
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
for scene in sys.argv[1:]:
    d = np.load(f'{B_}/stage9/cache/scenario/{scene}.npz')
    bev, i0, j0 = d['bev'], int(d['i0']), int(d['j0'])
    meta = json.load(open(f'{B_}/data/prepared_s6/{scene}/meta.json'))
    cal = np.load(f'{B_}/data/prepared_s6/{scene}/calib.npz')
    T = cal['c2w'][0, 0]
    x = T[:3, 2].copy(); x[2] = 0; x /= np.linalg.norm(x)
    R = np.stack([x[:2], np.array([-x[1], x[0]])])
    cell = lambda xy: np.floor(((xy - T[:2, 3]) @ R.T) / 0.25).astype(int) - np.array([i0, j0])
    drv, lane = bev[0] > 0, bev[1] > 0
    img = np.zeros(drv.shape + (3,), np.uint8) + 255
    img[drv] = (190, 190, 190); img[lane] = (170, 200, 240); img[bev[5] > 0] = (250, 180, 90)
    img[bev[2] > 0] = (0, 0, 220); img[bev[3] > 0] = (220, 0, 0); img[bev[4] > 0] = (0, 120, 0)
    cloud = np.load(f'{B_}/data/prepared_s6/{scene}/lidar_map.npy') + np.array(meta['origin'])
    kf = cal['c2w'][:meta['n_keyframes'], 0]
    ci = cell(cloud[:, :2])
    ok = ((ci >= 0) & (ci < np.array(drv.shape))).all(1)
    # LiDAR points 1.2-1.8 m below the front camera of the nearest keyframe = ground
    from scipy.spatial import cKDTree
    dist, j = cKDTree(kf[:, :2, 3]).query(cloud[:, :2])
    ground = ok & (dist < 30) & (np.abs(cloud[:, 2] - (kf[j, 2, 3] - 1.5)) < 0.3)
    img[ci[ground, 0], ci[ground, 1]] = (img[ci[ground, 0], ci[ground, 1]] * 0.6).astype(np.uint8)
    e = cell(kf[:, :2, 3])
    for p in e:
        img[p[0] - 3:p[0] + 4, p[1] - 3:p[1] + 4] = (255, 0, 255)
    Image.fromarray(img[::-1, ::-1]).save(f'{B_}/stage9/results/map_{scene}.png')
    print(scene, 'lane cells inside drivable', float((lane & drv).sum() / max(lane.sum(), 1)),
          'ego cells on drivable', float(drv[e[:, 0], e[:, 1]].mean()), 'ego cells on lane', float(lane[e[:, 0], e[:, 1]].mean()))
