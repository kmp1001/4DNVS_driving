"""Task 5: scenario conditions aligned with the GSF voxel grid.

HD map: the nuScenes map expansion v1.3 vector layers (the source primitives the MapNVS maps are converted from),
rasterised per scene on a 0.25 m BEV grid in the scene frame (cell (i, j) = voxel index in x, y):
  drivable        drivable_area polygons (with holes)
  lane            lane polygons (lane_connector records only carry placeholder rectangles, so intersections have no
                  lane area or lane direction; they are covered by drivable)
  lane_divider    lane_divider lines          road_divider    road_divider lines
  road_boundary   outline of the rasterised drivable area (cells removed by a 3x3 erosion)
  ped_crossing    ped_crossing polygons
  dir_x, dir_y    lane direction: for every cell of a lane polygon the heading of the nearest pose of its arcline path
                  (official nuscenes arcline_path_utils.discretize_lane, 0.25 m), unit vectors averaged where lanes overlap
  valid           cell inside the map canvas
The 2D map carries no height; relative height in the condition = voxel z - mean front-camera z of the chunk (/4 m).
usage: scenario.py SCENE [SCENE ...]  (CPU)"""
import json, sys
import numpy as np
import cv2
from multiprocessing import Pool
from scipy.spatial import cKDTree
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path.append(f'{B_}/stage9/libs')
from arcline_path_utils import discretize_lane

MAPS = '/fs/gamma-datasets/nuscenes/maps/expansion'
OUT = f'{B_}/stage9/cache/scenario'
VOX, MARGIN, SHIFT = 0.25, 80.0, 8
LAYERS = ['drivable', 'lane', 'lane_divider', 'road_divider', 'road_boundary', 'ped_crossing', 'dir_x', 'dir_y', 'valid']
_maps = {}


def load_map(location):
    if location not in _maps:
        m = json.load(open(f'{MAPS}/{location}.json'))
        node = {n['token']: (n['x'], n['y']) for n in m['node']}
        ring = lambda tokens: np.array([node[t] for t in tokens])
        poly = {p['token']: [ring(p['exterior_node_tokens'])] + [ring(h['node_tokens']) for h in p['holes']] for p in m['polygon']}
        line = {l['token']: ring(l['node_tokens']) for l in m['line'] if l['node_tokens']}
        m['_poly'], m['_line'] = poly, line
        _maps[location] = m
    return _maps[location]


def rasterise(scene):
    meta = json.load(open(f'{B_}/data/prepared_s6/{scene}/meta.json'))
    calib = np.load(f'{B_}/data/prepared_s6/{scene}/calib.npz')
    splits = json.load(open(f'{B_}/stage6/data/splits_v2.json'))
    location = next(x['location'] for v in splits.values() for x in v if x['scene'] == scene.replace('nus_', 'scene-'))
    m = load_map(location)
    # scene frame of stage-6 (model.Scene6): origin = CAM_FRONT at keyframe 0, x = its heading on the ground
    T = calib['c2w'][0, 0]
    x = T[:3, 2].copy(); x[2] = 0; x /= np.linalg.norm(x)
    R = np.stack([x[:2], np.array([-x[1], x[0]])])                  # rows: scene x, scene y in global xy
    origin = T[:2, 3]
    to_scene = lambda p: (p - origin) @ R.T
    heading = np.arctan2(x[1], x[0])
    ego = to_scene(calib['c2w'][:meta['n_keyframes'], 0, :2, 3])
    i0, j0 = np.floor((ego.min(0) - MARGIN) / VOX).astype(int)
    i1, j1 = np.ceil((ego.max(0) + MARGIN) / VOX).astype(int)
    nx, ny = i1 - i0, j1 - j0
    lo, hi = np.array([i0, j0]) * VOX, np.array([i1, j1]) * VOX

    def cv_pts(p):
        """scene xy -> cv2 fixed-point (column = y cell, row = x cell, integer coordinates = cell centres)."""
        q = p / VOX - np.array([i0, j0]) - 0.5
        return np.round(q[:, ::-1] * (1 << SHIFT)).astype(np.int32)

    def visible(p):
        return (p.max(0) >= lo).all() and (p.min(0) <= hi).all()

    def fill(mask, token):
        rings = [to_scene(r) for r in m['_poly'][token]]
        if visible(rings[0]):
            cv2.fillPoly(mask, [cv_pts(r) for r in rings], 1, lineType=cv2.LINE_8, shift=SHIFT)
            return True
        return False

    def draw(mask, token):
        p = to_scene(m['_line'][token])
        if visible(p):
            cv2.polylines(mask, [cv_pts(p)], False, 1, thickness=1, lineType=cv2.LINE_8, shift=SHIFT)

    L = {n: np.zeros((nx, ny), np.uint8) for n in LAYERS[:6]}
    for a in m['drivable_area']:
        for token in a['polygon_tokens']:
            fill(L['drivable'], token)
    for a in m['ped_crossing']:
        fill(L['ped_crossing'], a['polygon_token'])
    for name in ['lane_divider', 'road_divider']:
        for a in m[name]:
            if a['line_token'] in m['_line']:
                draw(L[name], a['line_token'])
    L['road_boundary'] = L['drivable'] & (1 - cv2.erode(L['drivable'], np.ones((3, 3), np.uint8)))
    direction = np.zeros((nx, ny, 2))
    for a in m['lane']:               # lane_connector polygons are placeholder rectangles in the map expansion: not used
        one = np.zeros((nx, ny), np.uint8)
        if not fill(one, a['polygon_token']):
            continue
        L['lane'] |= one
        path = m['arcline_path_3'].get(a['token'])
        cells = np.argwhere(one)
        if not path or not len(cells):
            continue
        poses = np.array(discretize_lane(path, VOX))
        pos = to_scene(poses[:, :2])
        nearest = cKDTree(pos).query((cells + np.array([i0, j0]) + 0.5) * VOX)[1]
        yaw = poses[nearest, 2] - heading
        np.add.at(direction, (cells[:, 0], cells[:, 1]), np.stack([np.cos(yaw), np.sin(yaw)], 1))
    norm = np.linalg.norm(direction, axis=2, keepdims=True)
    direction = np.where(norm > 1e-6, direction / np.maximum(norm, 1e-6), 0)
    gi, gj = np.meshgrid((np.arange(i0, i1) + 0.5) * VOX, (np.arange(j0, j1) + 0.5) * VOX, indexing='ij')
    glob = np.stack([gi, gj], -1) @ R + origin
    valid = ((glob >= 0) & (glob <= np.array(m['canvas_edge']))).all(-1)
    bev = np.stack([L[n].astype(np.float16) for n in LAYERS[:6]] + [direction[..., 0].astype(np.float16), direction[..., 1].astype(np.float16),
                                                                    valid.astype(np.float16)])
    np.savez_compressed(f'{OUT}/{scene}.npz', bev=bev, i0=i0, j0=j0)
    print(scene, location, bev.shape, {n: int(bev[k].sum(dtype=np.float64)) for k, n in enumerate(LAYERS[:6])}, flush=True)


if __name__ == '__main__':
    import os
    os.makedirs(OUT, exist_ok=True)
    with Pool(min(8, len(sys.argv) - 1)) as pool:
        pool.map(rasterise, sys.argv[1:])
