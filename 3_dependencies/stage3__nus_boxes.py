"""nuScenes box helpers (numpy). Box = dict(center[3], size[w,l,h], quat[w,x,y,z]) in global coordinates."""
import numpy as np


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_T(q, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = quat_R(q), t
    return M


def pose(box):
    return quat_T(box['quat'], box['center'])


def box_at(keyframes, inst, t, max_gap=0.3):
    """box of an instance at time t [s]: linear centre / size and quaternion slerp between the two annotated keyframes
    around t (at most 0.75 s apart); outside the track, the end box if it is within max_gap, else None."""
    track = [(k['time'], b) for k in keyframes for b in k['boxes'] if b['inst'] == inst]
    before = [x for x in track if x[0] <= t]
    after = [x for x in track if x[0] >= t]
    if before and after:
        (ta, a), (tb, b) = before[-1], after[0]
        if tb - ta < 1e-6:
            return a
        if tb - ta <= 0.75:
            w = (t - ta) / (tb - ta)
            qa, qb = np.array(a['quat']), np.array(b['quat'])
            d = float(qa @ qb)
            if d < 0:
                qb, d = -qb, -d
            if d > 0.9995:
                q = qa + w * (qb - qa)
            else:
                th = np.arccos(d)
                q = (np.sin((1 - w) * th) * qa + np.sin(w * th) * qb) / np.sin(th)
            return dict(center=((1 - w) * np.array(a['center']) + w * np.array(b['center'])).tolist(),
                        size=a['size'], quat=(q / np.linalg.norm(q)).tolist())
    end = min(track, key=lambda x: abs(x[0] - t)) if track else None
    return end[1] if end and abs(end[0] - t) <= max_gap else None


def inside(points, box, margin=0.0):
    """points [N,3] global -> inside the box (enlarged by margin on every side)."""
    local = (points - np.array(box['center'])) @ quat_R(box['quat'])
    w, l, h = box['size']
    return (np.abs(local[:, 0]) <= l / 2 + margin) & (np.abs(local[:, 1]) <= w / 2 + margin) & (np.abs(local[:, 2]) <= h / 2 + margin)


def corners(box):
    w, l, h = box['size']
    c = np.array([[x, y, z] for x in (-l / 2, l / 2) for y in (-w / 2, w / 2) for z in (-h / 2, h / 2)])
    return c @ quat_R(box['quat']).T + np.array(box['center'])
