"""Floating glazed rings (the eye motif): a thick disc with a round hole that orbits the sculpture
while spinning like a slowly turning coin. Shared by the builds that use them."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

TAU = 2 * math.pi


def ring_mesh(scale=1.0, R_mid=0.0110, a=0.0058, b=0.0030, nu=72, nv=24):
    R_mid, a, b = R_mid * scale, a * scale, b * scale
    u = np.linspace(0, TAU, nu, endpoint=False); v = np.linspace(0, TAU, nv, endpoint=False)
    U, V = np.meshgrid(u, v, indexing='ij')
    e = 0.55
    cv, sv = np.cos(V), np.sin(V)
    rx = a * np.sign(cv) * np.abs(cv) ** e
    rz = b * np.sign(sv) * np.abs(sv) ** e
    R = R_mid + rx
    P = np.stack([R * np.cos(U), R * np.sin(U), rz], -1).reshape(-1, 3)
    UV = np.stack([U / TAU, V / TAU], -1).reshape(-1, 2)
    idx = []
    for i in range(nu):
        for j in range(nv):
            a0 = i * nv + j; a1 = ((i + 1) % nu) * nv + j; a2 = ((i + 1) % nu) * nv + (j + 1) % nv; a3 = i * nv + (j + 1) % nv
            idx += [[a0, a1, a2], [a0, a2, a3]]
    I = np.array(idx)
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    cen = P[I].mean(1); ang = np.arctan2(cen[:, 1], cen[:, 0])
    tube = np.stack([R_mid * np.cos(ang), R_mid * np.sin(ang), np.zeros(len(I))], 1)
    if np.mean(np.sum(f * (cen - tube), 1) > 0) < 0.5:
        I = I[:, ::-1]; f = -f
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, I[:, k], f)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return P, N, UV, I


def ring_motion(rg, T, NK, rprof, qmul, qaxis):
    p = rg['ph']; t = T
    th = p + rg['dir'] * TAU * t + 0.15 * np.sin(TAU * 2 * t + p)
    y = (rg['H'] + rg['A'] * np.sin(TAU * rg.get('bob', 2) * t + p * 1.3)
         + rg.get('incl', 0.0) * np.sin(th - rg.get('incl_ph', 0.0))            # optional tilted orbit
         + 0.35 * rg['A'] * np.sin(TAU * 3 * t + p * 0.4))
    r = rprof(th, y) + rg['gap'] + 0.004 * np.sin(TAU * 3 * t + p)
    r = gaussian_filter1d(np.r_[r[:-1], r[:-1], r[:-1]], 4)[NK - 1:2 * NK - 1]
    r = np.maximum(r, rg.get('rmin', 0.0))
    pos = np.stack([r * np.sin(th), y, r * np.cos(th)], -1); pos[-1] = pos[0]
    tilt = math.radians(28) * np.sin(TAU * t + p * 0.7) + math.radians(10) * np.sin(TAU * 3 * t + p)
    spin = TAU * rg.get('spins', 2) * t * rg['dir']
    turn = math.radians(35) * np.sin(TAU * 2 * t + p * 1.9)
    q = qmul(qmul(qmul(qaxis([0, 1, 0], th), qaxis([0, 1, 0], turn)), qaxis([1, 0, 0], tilt)), qaxis([0, 0, 1], spin))
    for k in range(1, len(q)):
        if np.dot(q[k], q[k - 1]) < 0: q[k] = -q[k]
    q[-1] = q[0]
    return pos, q


def place_rings(RINGS, LEAVES, SP, T, NK, rprof, qmul, qaxis, qrot, min_body=0.0155, min_other=0.012):
    """Find each ring a clear path: push it out from the sculpture if it gets close, shift its phase
    if it meets a leaf or an earlier ring. Appends the placed rings to LEAVES."""
    tree = cKDTree(SP)
    for rg in RINGS:
        if 'base_mesh' in rg:   # any other floating object (e.g. a flower lifted from the scan), scaled
            bp, bn, buv, bi = rg['base_mesh']; rg['mesh'] = (bp * rg['scale'], bn, buv, bi)
        else:
            rg['mesh'] = ring_mesh(rg['scale'])
        for attempt in range(80):
            pos, q = ring_motion(rg, T, NK, rprof, qmul, qaxis)
            wp = qrot(q[:, None, :], rg['mesh'][0][None]) + pos[:, None, :]
            dmin = tree.query(wp.reshape(-1, 3))[0].min()
            near = min(np.linalg.norm(wp[:, ::6, None] - o['wp'][:, None, ::40], axis=-1).min() for o in LEAVES)
            if dmin >= min_body and near >= min_other: break
            if dmin < min_body: rg['gap'] += 0.0015
            else: rg['ph'] += 0.29
        rg.update(pos=pos, quat=q, wp=wp, clear=dmin, clear_moving=dmin)
        size_cm = (np.ptp(rg['mesh'][0][:, :2], 0).max() * 100) if 'base_mesh' in rg else rg['scale'] * 3.4
        print(f"{rg['name']}: {size_cm:.1f} cm across, closest to sculpture {dmin * 100:.1f} cm, "
              f"closest to a leaf or ring {near * 100:.1f} cm")
        LEAVES.append(rg)
