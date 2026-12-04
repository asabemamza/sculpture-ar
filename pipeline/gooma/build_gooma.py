"""Lady Tara AR build v2.
- Sculpture: geometry + texture untouched; glazed leaves on it get a gentle skinned flutter.
- 5 floating leaves: fuller 3D shape, softer glaze, paths that hug the sculpture's silhouette.
Outputs lady-tara.glb (Android/web) and lady-tara.usdz (iPhone), plus render data for previews."""
import struct, json, math, sys, os, zipfile, pickle
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter, gaussian_filter1d
sys.path.insert(0, '/home/claude/ar/tools')
from seg import segment
from leaf3d import build_leaf

SRC = 'gooma_src4k.glb'
FPS, SECS = 30, 12
S = 4.0   # AR display scale: the sculpture opens at 4x life size (about 1.4 m tall)
NK = FPS * SECS + 1
T = np.linspace(0, 1, NK)
TAU = 2 * math.pi

# ------------------------------------------------------------ source
d = open(SRC, 'rb').read()
jl = struct.unpack('<I', d[12:16])[0]
J = json.loads(d[20:20 + jl])
bo = 20 + jl; bl = struct.unpack('<I', d[bo:bo + 4])[0]
SRCBIN = d[bo + 8:bo + 8 + bl]

def acc(i):
    a = J['accessors'][i]; bv = J['bufferViews'][a['bufferView']]
    ct = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]
    n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    arr = np.frombuffer(SRCBIN, ct, a['count'] * n, off)
    return arr.reshape(-1, n) if n > 1 else arr

prim = J['meshes'][0]['primitives'][0]
SP = acc(prim['attributes']['POSITION']).astype(np.float64)
SUV = acc(prim['attributes']['TEXCOORD_0']).astype(np.float64)
SI = acc(prim['indices']).astype(np.int64).reshape(-1, 3)
NV = len(SP)

leaves_tris, weld, Minc = segment(SP, SUV, SI, 'gooma_tex4k.jpg')
NW = weld.max() + 1
fn = np.cross(SP[SI[:, 1]] - SP[SI[:, 0]], SP[SI[:, 2]] - SP[SI[:, 0]])
accn = np.zeros((NW, 3))
for k in range(3): np.add.at(accn, weld[SI[:, k]], fn)
SN = accn[weld]; SN /= np.maximum(np.linalg.norm(SN, axis=1, keepdims=True), 1e-12)
WP = np.zeros((NW, 3)); WP[weld] = SP
WN = accn / np.maximum(np.linalg.norm(accn, axis=1, keepdims=True), 1e-12)

# welded vertex adjacency (for smoothing / edge rings)
WT = weld[SI]
from scipy.sparse import coo_matrix
e = np.concatenate([WT[:, [0, 1]], WT[:, [1, 2]], WT[:, [2, 0]]])
ADJ = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(NW, NW)).tocsr()
ADJ.data[:] = 1
DEG = np.asarray(ADJ.sum(1)).ravel()

# ------------------------------------------------------------ sculpture leaf rig
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

rng = np.random.default_rng(7)
wleaf = np.zeros((len(leaves_tris), NW))
JOINTS = []   # dicts: pivot, axis_lift, axis_sway, amp, freq, phase
for li, tris in enumerate(leaves_tris):
    vs = np.unique(WT[tris])
    p = WP[vs]; n_avg = WN[vs].mean(0); n_avg /= np.linalg.norm(n_avg)
    c = p.mean(0)
    q = p - c; q -= np.outer(q @ n_avg, n_avg)               # in tangent plane
    w_, v_ = np.linalg.eigh(q.T @ q); ax = v_[:, 2]
    s = q @ ax
    if ax[1] < 0: ax, s = -ax, -s                             # +ax points up
    sb = -s                                                   # 0 at the top (stem) end, grows toward the tip
    s0, s1 = np.percentile(sb, 4), np.percentile(sb, 96)
    u = (sb - s0) / max(s1 - s0, 1e-6)
    tipdir = -ax
    pivot = c + tipdir * s0                                   # hinge at the stem end
    w = smoothstep(0.05, 0.95, u)
    # soften towards the leaf outline so the seam with the body never tears
    inside = np.zeros(NW, bool); inside[vs] = True
    dist = np.full(NW, 0.0); cur = ~inside
    for r in range(1, 4):
        grow = (ADJ @ cur.astype(float)) > 0
        newly = grow & ~cur
        dist[newly & inside] = r
        cur = cur | newly
    dist[inside & (dist == 0)] = 4
    edge = np.clip(dist[vs] / 3.0, 0, 1)
    wv = np.zeros(NW); wv[vs] = w * (0.35 + 0.65 * edge)
    for _ in range(3):                                        # gentle diffusion
        wv = 0.5 * wv + 0.5 * (ADJ @ wv) / np.maximum(DEG, 1)
    wleaf[li] = wv
    lift = np.cross(tipdir, n_avg); lift /= np.linalg.norm(lift)   # rotating tip toward +normal
    length = (s1 - s0)
    JOINTS.append(dict(pivot=pivot, lift=lift, sway=n_avg, length=length,
                       amp=min(math.radians(rng.uniform(19.0, 23.0)), 0.0175 / (1.25 * max(length, 0.02))),
                       f=int(rng.integers(2, 4)), ph=rng.uniform(0, TAU)))

# each vertex follows at most one leaf joint (the strongest)
best = wleaf.argmax(0); bw = wleaf.max(0)
bw[bw < 0.01] = 0
VJ = np.where(bw > 0, best + 1, 0)            # joint index per welded vertex (0 = root)
VW = np.clip(bw, 0, 1)
vj = VJ[weld]; vw = VW[weld]                  # per original vertex
print(f'sculpture leaves rigged: {len(JOINTS)}; vertices influenced: {(vw > 0).sum()}')

def qaxis(axis, ang):
    ang = np.asarray(ang); h = ang / 2
    q = np.zeros(ang.shape + (4,)); q[..., 0] = np.cos(h); q[..., 1:] = np.sin(h)[..., None] * np.asarray(axis)
    return q
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)
def qrot(q, v):
    w = q[..., :1]; u = q[..., 1:]; t = 2 * np.cross(u, v); return v + w * t + np.cross(u, t)

for jd in JOINTS:
    lift_ang = jd['amp'] * (0.5 + 0.5 * np.sin(TAU * jd['f'] * T + jd['ph'])) \
               + 0.25 * jd['amp'] * (0.5 + 0.5 * np.sin(TAU * (jd['f'] * 2 + 1) * T + jd['ph'] * 1.7))
    sway_ang = math.radians(4.5) * np.sin(TAU * (jd['f'] - 1 if jd['f'] > 1 else 1) * T + jd['ph'] * 0.6)
    q = qmul(qaxis(jd['lift'], lift_ang), qaxis(jd['sway'], sway_ang))
    q[-1] = q[0]
    jd['quat'] = q

def skin_frame(k, P=SP):
    out = P.copy()
    m = vj > 0
    jidx = vj[m] - 1
    Q = np.stack([JOINTS[j]['quat'][k] for j in range(len(JOINTS))])[jidx]
    piv = np.stack([j['pivot'] for j in JOINTS])[jidx]
    moved = qrot(Q, P[m] - piv) + piv
    out[m] = (1 - vw[m, None]) * P[m] + vw[m, None] * moved
    return out

mx = 0
for k in range(0, NK, 6):
    mx = max(mx, np.linalg.norm(skin_frame(k) - SP, axis=1).max())
print(f'largest flutter movement on the sculpture: {mx*1000:.1f} mm')

# ------------------------------------------------------------ floating leaves
def leaf_mesh(L, aspect, nu=9, nv=13):
    W = L * aspect
    u = np.linspace(0, 1, nu); v = np.linspace(0, 1, nv)
    U, V = np.meshgrid(u, v)                 # V: 0 tip ... 1 stem
    xr = (U - 0.5) * 2                       # -1..1 across
    s = 0.5 - V                              # +0.5 tip, -0.5 stem
    x = xr * W / 2; z = s * L
    y = (-W * 0.20 * np.sqrt(xr * xr + 0.03)          # folded along the midrib (edges drop)
         - L * 0.26 * s * s                             # arched lengthwise
         - L * 0.10 * np.clip(s, 0, None) ** 3 * 8      # tip droops a little more
         + W * 0.06 * np.sin(xr * math.pi) * (s + 0.5)) # slight asymmetric wave
    a = 0.35 * s
    x2 = x * np.cos(a) - y * np.sin(a); y2 = x * np.sin(a) + y * np.cos(a)
    P = np.stack([x2, y2, z], -1).reshape(-1, 3); P -= P.mean(0)
    UV = np.stack([U, V], -1).reshape(-1, 2)
    idx = []
    for jv in range(nv - 1):
        for iu in range(nu - 1):
            a0 = jv * nu + iu; b0 = a0 + 1; c0 = a0 + nu; d0 = c0 + 1
            idx += [a0, c0, b0, b0, c0, d0]
    I = np.array(idx).reshape(-1, 3)
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, I[:, k], f)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return P, N, UV, I

TEX = {'a': 'gleaf_a.png', 'b': 'gleaf_b.png'}
ASPECT = {k: Image.open(p).size[0] / Image.open(p).size[1] for k, p in TEX.items()}

# radial silhouette of the sculpture: max radius per (angle, height), widened for leaf size
NA, NY = 72, 45
ang_all = np.arctan2(SP[:, 0], SP[:, 2]); rad_all = np.hypot(SP[:, 0], SP[:, 2])
ai = ((ang_all + math.pi) / TAU * NA).astype(int) % NA
yi = np.clip((SP[:, 1] / 0.45 * NY).astype(int), 0, NY - 1)
RM = np.zeros((NA, NY)); np.maximum.at(RM, (ai, yi), rad_all)
RM = maximum_filter(RM, size=(7, 5), mode=('wrap', 'nearest'))
RM = gaussian_filter1d(RM, 1.5, axis=0, mode='wrap')
def rprof(th, y):
    a = ((np.asarray(th) + math.pi) / TAU * NA) % NA
    a0 = np.floor(a).astype(int) % NA; a1 = (a0 + 1) % NA; fa = a - np.floor(a)
    yy = np.clip(np.asarray(y) / 0.45 * NY - 0.5, 0, NY - 1.001)
    y0 = np.floor(yy).astype(int); fy = yy - y0; y1 = np.minimum(y0 + 1, NY - 1)
    return ((1 - fa) * ((1 - fy) * RM[a0, y0] + fy * RM[a0, y1]) + fa * ((1 - fy) * RM[a1, y0] + fy * RM[a1, y1]))

LEAVES = [
    dict(name='Leaf_1', L=0.056, tex='a', H=0.175, A=0.105, tilt=0.4, dir=+1, ph=0.0, gap=0.026, rmin=0.06),
    dict(name='Leaf_2', L=0.050, tex='b', H=0.170, A=0.090, tilt=2.1, dir=+1, ph=1.26, gap=0.028, rmin=0.06),
    dict(name='Leaf_3', L=0.062, tex='b', H=0.160, A=0.080, tilt=3.7, dir=+1, ph=2.51, gap=0.026, rmin=0.06),
    dict(name='Leaf_4', L=0.046, tex='a', H=0.185, A=0.100, tilt=5.2, dir=+1, ph=3.77, gap=0.030, rmin=0.06),
    dict(name='Leaf_5', L=0.054, tex='b', H=0.150, A=0.070, tilt=1.2, dir=+1, ph=5.03, gap=0.028, rmin=0.06),
]

def leaf_motion(lf):
    p = lf['ph']; t = T
    th = p + lf['dir'] * TAU * t + 0.25 * np.sin(TAU * 2 * t + p * 1.7)          # uneven pace
    # tilted orbit: rises on one side of her, falls on the other, with a soft flutter on top
    y = (lf['H'] + lf['A'] * np.sin(th - lf['tilt'])
         + 0.012 * np.sin(TAU * 5 * t + p * 0.7) + 0.006 * np.sin(TAU * 9 * t + p * 2.9))
    y = np.maximum(y, 0.035)
    r = rprof(th, y) + lf['gap'] + 0.005 * np.sin(TAU * 3 * t + p * 2.3)
    r = gaussian_filter1d(np.r_[r[:-1], r[:-1], r[:-1]], 4)[NK - 1:2 * NK - 1]
    r = np.maximum(r, lf['rmin'])
    pos = np.stack([r * np.sin(th), y, r * np.cos(th)], -1)
    pos[-1] = pos[0]
    vel = np.gradient(np.r_[pos[-2:-1], pos, pos[1:2]], axis=0)[1:-1]
    yaw = np.unwrap(np.arctan2(vel[:, 0], vel[:, 2]))
    vh = np.hypot(vel[:, 0], vel[:, 2])
    pitch = -0.6 * np.arctan2(vel[:, 1], vh) + math.radians(10) * np.sin(TAU * 3 * t + p * 0.9)
    bank = -lf['dir'] * math.radians(26) + math.radians(18) * np.sin(TAU * 2 * t + p * 1.9) \
           + math.radians(6) * np.sin(TAU * 5 * t + p)
    q = qmul(qmul(qaxis([0, 1, 0], yaw), qaxis([1, 0, 0], pitch)), qaxis([0, 0, 1], bank))
    for k in range(1, len(q)):
        if np.dot(q[k], q[k - 1]) < 0: q[k] = -q[k]
    q[-1] = q[0]
    return pos, q

tree = cKDTree(SP)
SKF = {k: skin_frame(k) for k in range(0, NK, 3)}
for lf in LEAVES:
    P_, N_, UV_, I_, _ = build_leaf(TEX[lf['tex']], lf['L'], seed=int(lf['ph'] * 10))
    lf['mesh'] = (P_, N_, UV_, I_)
    for attempt in range(30):
        pos, q = leaf_motion(lf)
        P = lf['mesh'][0]
        wp = qrot(q[:, None, :], P[None]) + pos[:, None, :]
        dmin = tree.query(wp.reshape(-1, 3))[0].min()
        if dmin >= 0.016: break
        lf['gap'] += 0.0015
    lf['pos'], lf['quat'], lf['wp'], lf['clear'] = pos, q, wp, dmin
    lf['clear_moving'] = min(cKDTree(SKF[k]).query(wp[k])[0].min() for k in range(0, NK, 3))
    print(f"   {lf['name']}: closest to the moving sculpture leaves {lf['clear_moving']*100:.1f} cm")
    rad = np.hypot(pos[:, 0], pos[:, 2]) - rprof(np.arctan2(pos[:, 0], pos[:, 2]), pos[:, 1])
    print(f"{lf['name']}: closest to sculpture {dmin*100:.1f} cm; distance from silhouette {rad.min()*100:.1f}-{rad.max()*100:.1f} cm")
pw = 1
for i in range(len(LEAVES)):
    for k in range(i + 1, len(LEAVES)):
        dd = np.linalg.norm(LEAVES[i]['wp'][:, ::40, None] - LEAVES[k]['wp'][:, None, ::40], axis=-1).min()
        pw = min(pw, dd)
print(f'closest leaf-to-leaf {pw*100:.1f} cm')
if min(l['clear'] for l in LEAVES) < 0.015 or min(l['clear_moving'] for l in LEAVES) < 0.007 or pw < 0.006: print('CLEARANCE FAIL'); sys.exit(1)

# ------------------------------------------------------------ GLB
bin_out = bytearray(SRCBIN)
def pad4():
    while len(bin_out) % 4: bin_out.append(0)
def add_view(data, target=None):
    pad4(); off = len(bin_out); bin_out.extend(data)
    v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
    if target: v['target'] = target
    J['bufferViews'].append(v); return len(J['bufferViews']) - 1
def add_acc(arr, ctype, typ, target=None, minmax=False):
    arr = np.ascontiguousarray(arr); bv = add_view(arr.tobytes(), target)
    a = {'bufferView': bv, 'componentType': ctype, 'count': int(arr.shape[0]), 'type': typ}
    if minmax:
        a['min'] = np.atleast_1d(arr.min(0)).astype(float).tolist(); a['max'] = np.atleast_1d(arr.max(0)).astype(float).tolist()
    J['accessors'].append(a); return len(J['accessors']) - 1

prim['attributes']['POSITION'] = add_acc((SP * S).astype(np.float32), 5126, 'VEC3', 34962, True)
prim['attributes']['NORMAL'] = add_acc(SN.astype(np.float32), 5126, 'VEC3', 34962)
jidx4 = np.zeros((NV, 4), np.uint16); jidx4[:, 1] = vj
wts4 = np.zeros((NV, 4), np.float32); wts4[:, 0] = 1 - vw; wts4[:, 1] = vw
wts4[vj == 0, 1] = 0; wts4[vj == 0, 0] = 1
prim['attributes']['JOINTS_0'] = add_acc(jidx4, 5123, 'VEC4', 34962)
prim['attributes']['WEIGHTS_0'] = add_acc(wts4, 5126, 'VEC4', 34962)
J['materials'][0].setdefault('name', 'Gooma_Glaze')
J['meshes'][0].setdefault('name', 'Gooma')
J['nodes'][0].setdefault('name', 'Gooma')
for kk in ('translation', 'rotation', 'scale', 'matrix'): J['nodes'][0].pop(kk, None)

t_acc = add_acc((T * SECS).astype(np.float32), 5126, 'SCALAR', minmax=True)
channels, samplers = [], []
def anim(node, path, data):
    samplers.append({'input': t_acc, 'output': add_acc(data.astype(np.float32), 5126, 'VEC3' if path == 'translation' else 'VEC4'), 'interpolation': 'LINEAR'})
    channels.append({'sampler': len(samplers) - 1, 'target': {'node': node, 'path': path}})
def xyzw(q): return np.concatenate([q[..., 1:], q[..., :1]], -1)

# skeleton
J['nodes'].append({'name': 'Rig_Root'}); root_j = len(J['nodes']) - 1
leaf_j = []
for i, jd in enumerate(JOINTS):
    J['nodes'].append({'name': f'Rig_Leaf_{i:02d}', 'translation': (jd['pivot'] * S).tolist(),
                       'rotation': xyzw(jd['quat'][0]).tolist()})
    leaf_j.append(len(J['nodes']) - 1); anim(leaf_j[-1], 'rotation', xyzw(jd['quat']))
J['nodes'][root_j]['children'] = leaf_j
ibm = np.tile(np.eye(4, dtype=np.float32), (len(JOINTS) + 1, 1, 1))
for i, jd in enumerate(JOINTS): ibm[i + 1, :3, 3] = -jd['pivot'] * S
ibm_cm = np.ascontiguousarray(np.transpose(ibm, (0, 2, 1))).reshape(-1, 16)  # column-major
J['skins'] = [{'name': 'LeafFlutter', 'joints': [root_j] + leaf_j, 'skeleton': root_j,
               'inverseBindMatrices': add_acc(ibm_cm, 5126, 'MAT4')}]
J['nodes'][0]['skin'] = 0

mat_idx = {}
J.setdefault('extensionsUsed', [])
if 'KHR_materials_specular' not in J['extensionsUsed']: J['extensionsUsed'].append('KHR_materials_specular')
for key_, path in TEX.items():
    J['images'].append({'bufferView': add_view(open(path, 'rb').read()), 'mimeType': 'image/png'})
    J['samplers'].append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071})
    J['textures'].append({'source': len(J['images']) - 1, 'sampler': len(J['samplers']) - 1})
    J['materials'].append({'name': f'GlazedLeaf_{key_}', 'doubleSided': False,
                           'pbrMetallicRoughness': {'baseColorTexture': {'index': len(J['textures']) - 1},
                                                    'metallicFactor': 0.0, 'roughnessFactor': 0.5},
                           'extensions': {'KHR_materials_specular': {'specularFactor': 0.45}}})
    mat_idx[key_] = len(J['materials']) - 1

leaf_nodes = []
for lf in LEAVES:
    P, N, UV, I = lf['mesh']
    J['meshes'].append({'name': lf['name'] + '_Mesh', 'primitives': [{
        'attributes': {'POSITION': add_acc((P * S).astype(np.float32), 5126, 'VEC3', 34962, True),
                       'NORMAL': add_acc(N.astype(np.float32), 5126, 'VEC3', 34962),
                       'TEXCOORD_0': add_acc(UV.astype(np.float32), 5126, 'VEC2', 34962)},
        'indices': add_acc(I.astype(np.uint16).ravel(), 5123, 'SCALAR', 34963),
        'material': mat_idx[lf['tex']]}]})
    J['nodes'].append({'name': lf['name'], 'mesh': len(J['meshes']) - 1,
                       'translation': (lf['pos'][0] * S).tolist(), 'rotation': xyzw(lf['quat'][0]).tolist()})
    ni = len(J['nodes']) - 1; leaf_nodes.append(ni)
    anim(ni, 'translation', lf['pos'] * S); anim(ni, 'rotation', xyzw(lf['quat']))
J['nodes'].append({'name': 'FloatingLeaves', 'children': leaf_nodes})
J['scenes'][0]['nodes'] = [0, root_j, len(J['nodes']) - 1]
J['animations'] = [{'name': 'LeavesDrift', 'channels': channels, 'samplers': samplers}]
pad4(); J['buffers'] = [{'byteLength': len(bin_out)}]
js = json.dumps(J, separators=(',', ':')).encode()
while len(js) % 4: js += b' '
glb = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(bin_out)) + \
      struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(bin_out), b'BIN\x00') + bytes(bin_out)
open('gooma.glb', 'wb').write(glb)
print('GLB', round(len(glb) / 1e6, 2), 'MB')

# ------------------------------------------------------------ USDZ
def f3(a): return ', '.join(f'({x:.5f}, {y:.5f}, {z:.5f})' for x, y, z in a)
def f2(a): return ', '.join(f'({x:.5f}, {y:.5f})' for x, y in a)
def ints(a): return ', '.join(map(str, a))
def flts(a): return ', '.join(f'{x:.4f}' for x in a)
def m4(t): return f'( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}, 1) )'
def qs(q): return f'({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f})'

def material(name, tex_path, leaf):
    extra = ''
    if leaf:
        extra = (f'                int inputs:useSpecularWorkflow = 1\n'
                 f'                color3f inputs:specularColor = (0.14, 0.14, 0.14)\n'
                 f'                float inputs:roughness = 0.48\n')
    else:
        extra = ('                float inputs:metallic = 0\n'
                 '                float inputs:roughness = 0.6\n'
                 '                int inputs:useSpecularWorkflow = 0\n')
    return f'''
        def Material "{name}"
        {{
            token outputs:surface.connect = </Root/Materials/{name}/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Root/Materials/{name}/Tex.outputs:rgb>
{extra}                token outputs:surface
            }}
            def Shader "StReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                float2 inputs:fallback = (0, 0)
                token inputs:varname = "st"
                float2 outputs:result
            }}
            def Shader "Tex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{tex_path}@
                float2 inputs:st.connect = </Root/Materials/{name}/StReader.outputs:result>
                token inputs:sourceColorSpace = "sRGB"
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                float3 outputs:rgb
                float outputs:a
            }}
        }}'''

def usd_mesh(name, P, N, UV, I, mat, skel=None, indent='        '):
    st = np.stack([UV[:, 0], 1 - UV[:, 1]], 1)
    schemas = '"SkelBindingAPI", "MaterialBindingAPI"' if skel else '"MaterialBindingAPI"'
    sk = ''
    if skel:
        ji = np.stack([np.zeros(len(P), int), vj], 1).ravel()
        jw = np.stack([1 - vw, vw], 1); jw[vj == 0] = [1, 0]
        sk = f'''
            matrix4d primvars:skel:geomBindTransform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )
            int[] primvars:skel:jointIndices = [{ints(ji)}] (
                elementSize = 2
                interpolation = "vertex"
            )
            float[] primvars:skel:jointWeights = [{flts(jw.ravel())}] (
                elementSize = 2
                interpolation = "vertex"
            )
            rel skel:skeleton = <{skel}>'''
    return f'''
        def Mesh "{name}" (
            prepend apiSchemas = [{schemas}]
        )
        {{
            int[] faceVertexCounts = [{ints([3] * len(I))}]
            int[] faceVertexIndices = [{ints(I.ravel())}]
            rel material:binding = </Root/Materials/{mat}>
            normal3f[] normals = [{f3(N)}] (
                interpolation = "vertex"
            )
            point3f[] points = [{f3(P)}]
            texCoord2f[] primvars:st = [{f2(st)}] (
                interpolation = "vertex"
            )
            uniform token subdivisionScheme = "none"{sk}
        }}'''

jnames = ['root'] + [f'root/leaf{i:02d}' for i in range(len(JOINTS))]
jtok = ', '.join(f'"{n}"' for n in jnames)
bind = ', '.join([m4((0, 0, 0))] + [m4(jd['pivot'] * S) for jd in JOINTS])
rotsamples = ', '.join(f'{k}: [{qs((1, 0, 0, 0))}, ' + ', '.join(qs(jd['quat'][k]) for jd in JOINTS) + ']' for k in range(NK))
trans = f3(np.vstack([[0, 0, 0]] + [jd['pivot'] * S for jd in JOINTS]))
scales = ', '.join(['(1, 1, 1)'] * len(jnames))

parts = [f'''#usda 1.0
(
    customLayerData = {{
        string creator = "Gooma AR build v1"
    }}
    defaultPrim = "Root"
    metersPerUnit = 1
    upAxis = "Y"
    startTimeCode = 0
    endTimeCode = {NK - 1}
    timeCodesPerSecond = {FPS}
)

def Xform "Root"
{{
    def Scope "Materials"
    {{''',
    material('Gooma_Glaze', 'textures/gooma.jpg', False),
    material('GlazedLeaf_a', 'textures/leaf_a.png', True),
    material('GlazedLeaf_b', 'textures/leaf_b.png', True),
    f'''
    }}

    def Scope "Scenes" (
        kind = "sceneLibrary"
    )
    {{
    def Xform "Scene" (
        customData = {{
            bool preliminary_collidesWithEnvironment = 0
            string sceneName = "Scene"
        }}
        sceneName = "Scene"
    )
    {{
    token preliminary:anchoring:type = "plane"
    token preliminary:planeAnchoring:alignment = "horizontal"

    def SkelRoot "Gooma" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        def Skeleton "Skel" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            uniform token[] joints = [{jtok}]
            uniform matrix4d[] bindTransforms = [{bind}]
            uniform matrix4d[] restTransforms = [{bind}]
            rel skel:animationSource = </Root/Scenes/Scene/Gooma/Skel/Anim>

            def SkelAnimation "Anim"
            {{
                uniform token[] joints = [{jtok}]
                float3[] translations = [{trans}]
                quatf[] rotations.timeSamples = {{ {rotsamples} }}
                half3[] scales = [{scales}]
            }}
        }}''',
    usd_mesh('Geometry', SP * S, SN, SUV, SI, 'Gooma_Glaze', skel='/Root/Scenes/Scene/Gooma/Skel'),
    '''
    }
''']
for lf in LEAVES:
    P, N, UV, I = lf['mesh']
    P2, N2, UV2, I2 = P * S, N, UV, I
    tr = ', '.join(f'{k}: ({x:.5f}, {y:.5f}, {z:.5f})' for k, (x, y, z) in enumerate(lf['pos'] * S))
    qq = ', '.join(f'{k}: {qs(q)}' for k, q in enumerate(lf['quat']))
    parts.append(f'''
    def Xform "{lf['name']}"
    {{
        float3 xformOp:translate.timeSamples = {{ {tr} }}
        quatf xformOp:orient.timeSamples = {{ {qq} }}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
''' + usd_mesh('Geometry', P2, N2, UV2, I2, 'GlazedLeaf_' + lf['tex']) + '''
    }
''')
parts.append('    }\n    }\n}\n')
usda = ''.join(parts).encode()

def usdz_write(path, files):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        for name, data in files:
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_STORED
            off = z.fp.tell() + 30 + len(name.encode())
            padn = (64 - (off + 4) % 64) % 64
            zi.extra = struct.pack('<HH', 0x1986, padn) + b'\0' * padn
            z.writestr(zi, data)
usdz_write('gooma.usdz', [('gooma.usda', usda),
                              ('textures/gooma.jpg', open('gooma_tex4k.jpg', 'rb').read()),
                              ('textures/leaf_a.png', open(TEX['a'], 'rb').read()),
                              ('textures/leaf_b.png', open(TEX['b'], 'rb').read())])
print('USDZ', round(os.path.getsize('gooma.usdz') / 1e6, 2), 'MB')

pickle.dump(dict(JOINTS=[{k: v for k, v in j.items()} for j in JOINTS], vj=vj, vw=vw,
                 LEAVES=[{k: lf[k] for k in ('mesh', 'pos', 'quat', 'tex')} for lf in LEAVES],
                 SP=SP, SN=SN, SUV=SUV, SI=SI), open('render_data2.pkl', 'wb'))
