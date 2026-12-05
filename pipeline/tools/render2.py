"""Point-splat preview renderer for the v2 build (applies the leaf-flutter skinning)."""
import numpy as np, math, sys, os, pickle
from PIL import Image
from scipy import ndimage

def qrot(q, v):
    w = q[..., :1]; u = q[..., 1:]; t = 2 * np.cross(u, v); return v + w * t + np.cross(u, t)

class R:
    def __init__(self, data, base, density):
        self.D = pickle.load(open(data, 'rb')); D = self.D
        self.stex = np.array(Image.open(os.path.join(base, 'scan_tex.jpg')).convert('RGB')).astype(float) / 255
        self.ltex = {k: np.array(Image.open(os.path.join(base, f'leaf_tex_{k}2.png')).convert('RGBA'))
                     for k in sorted({str(l['tex']) for l in D['LEAVES']})}
        rng = np.random.default_rng(1)
        self.s_tri, self.s_w = self._samp(D['SP'], D['SI'], density, rng)
        uv = self._interp(D['SUV'], D['SI'], self.s_tri, self.s_w)
        self.SC = self._tex(self.stex, uv)[:, :3]
        self.SNs = self._interp(D['SN'], D['SI'], self.s_tri, self.s_w)
        self.leaf = []
        for lf in D['LEAVES']:
            P, N, UV, I = lf['mesh']
            tri, w = self._samp(P, I, density * 1.5, rng)
            p = self._interp(P, I, tri, w); n = self._interp(N, I, tri, w); uv = self._interp(UV, I, tri, w)
            c = self._tex(self.ltex[lf['tex']], uv, 255.0)
            keep = np.ones(len(c), bool)
            self.leaf.append((p[keep], n[keep], c[keep, :3]))

    @staticmethod
    def _samp(P, I, density, rng):
        A = 0.5 * np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1)
        cnt = rng.poisson(A * density) + 1
        tri = np.repeat(np.arange(len(I)), cnt)
        r1 = rng.random(len(tri)); r2 = rng.random(len(tri)); s = np.sqrt(r1)
        return tri, np.stack([1 - s, s * (1 - r2), s * r2], 1)
    @staticmethod
    def _interp(X, I, tri, w): return (X[I[tri]] * w[:, :, None]).sum(1)
    @staticmethod
    def _tex(tex, uv, scale=1.0):
        H, W = tex.shape[:2]
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        return tex[y, x].astype(float) / scale

    def skinned(self, k):
        D = self.D; P = D['SP'].copy(); vj, vw = D['vj'], D['vw']; m = vj > 0
        if not m.any(): return P
        jl = vj[m] - 1
        Q = np.stack([j['quat'][k] for j in D['JOINTS']])[jl]
        piv = np.stack([j['pivot'] for j in D['JOINTS']])[jl]
        P[m] = (1 - vw[m, None]) * P[m] + vw[m, None] * (qrot(Q, P[m] - piv) + piv)
        return P

    def render(self, k, az, size=(720, 900), dist=0.78, ty=0.20, fov=38, alpha=False, zoom=1.0, tgt=None):
        D = self.D; W, H = size
        SPk = self.skinned(k)
        pts = [self._interp(SPk, D['SI'], self.s_tri, self.s_w)]; nrm = [self.SNs]; col = [self.SC]
        for lf, (p, n, c) in zip(D['LEAVES'], self.leaf):
            q = lf['quat'][k]; t = lf['pos'][k]; sc = lf['scale'][k] if isinstance(lf.get('scale'), np.ndarray) else 1.0
            if sc < 0.01: continue
            pts.append(qrot(q, p * sc) + t); nrm.append(qrot(q, n)); col.append(c)
        P = np.concatenate(pts); N = np.concatenate(nrm); C = np.concatenate(col)
        a = math.radians(az)
        tg = np.array([0, ty, 0]) if tgt is None else np.asarray(tgt)
        eye = tg + np.array([dist * math.sin(a), 0.15 * dist, dist * math.cos(a)]) / zoom
        f = tg - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        rel = P - eye; x, y, z = rel @ r, rel @ u, rel @ f
        fpx = (H / 2) / math.tan(math.radians(fov / 2))
        px = W / 2 + fpx * x / z; py = H / 2 - fpx * y / z
        vd = -rel / np.linalg.norm(rel, axis=1, keepdims=True)
        nn = np.where((N * vd).sum(1, keepdims=True) < 0, -N, N)
        L = np.array([-0.4, 0.8, 0.5]); L /= np.linalg.norm(L)
        ndl = np.clip(nn @ L, 0, 1)
        h = vd + L; h /= np.linalg.norm(h, axis=1, keepdims=True)
        spec = np.clip((nn * h).sum(1), 0, 1) ** 30 * 0.12
        shade = C * (0.62 + 0.48 * ndl)[:, None] + spec[:, None]
        img = np.ones((H, W, 3)) * np.array([0.955, 0.953, 0.948])
        zb = np.full(H * W, np.inf); out = img.reshape(-1, 3)
        for ox, oy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ix = (px + ox).astype(int); iy = (py + oy).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (z > 0)
            idx = iy[ok] * W + ix[ok]; zz = z[ok]; cc = shade[ok]
            o = np.lexsort((zz, idx)); idx, zz, cc = idx[o], zz[o], cc[o]
            first = np.r_[True, idx[1:] != idx[:-1]]; idx, zz, cc = idx[first], zz[first], cc[first]
            b = zz < zb[idx]; zb[idx[b]] = zz[b]; out[idx[b]] = cc[b]
        hit = np.isfinite(zb).reshape(H, W); im3 = out.reshape(H, W, 3)
        for _ in range(2):
            kk = np.ones((3, 3)); cnt = ndimage.convolve(hit.astype(float), kk, mode='constant')
            hole = (~hit) & (cnt >= 5)
            for ch in range(3):
                s_ = ndimage.convolve(np.where(hit, im3[..., ch], 0), kk, mode='constant')
                im3[..., ch] = np.where(hole, s_ / np.maximum(cnt, 1), im3[..., ch])
            hit |= hole
        im = Image.fromarray((im3.clip(0, 1) * 255).astype(np.uint8))
        if alpha:
            a_ = ndimage.binary_opening(hit, iterations=1)
            im = Image.fromarray(np.dstack([np.array(im), (a_ * 255).astype(np.uint8)]), 'RGBA')
        return im

if __name__ == '__main__':
    base = sys.argv[1]; mode = sys.argv[2]
    if mode == 'check':
        r = R(os.path.join(base, 'render_data2.pkl'), base, 3e6)
        ims = [r.render(k, az, size=(450, 560)) for k, az in [(0, 0), (90, 60), (180, 150), (270, 250)]]
        m = Image.new('RGB', (1800, 560)); [m.paste(im, (i * 450, 0)) for i, im in enumerate(ims)]
        m.save(os.path.join(base, 'check2.png'))
    elif mode == 'flutter':   # close-up of sculpture leaves at rest vs max flutter
        r = R(os.path.join(base, 'render_data2.pkl'), base, 1.4e7)
        D = r.D; best = int(np.argmax([j['length'] for j in D['JOINTS']]))
        piv = D['JOINTS'][best]['pivot']; az = math.degrees(math.atan2(piv[0], piv[2]))
        amps = [np.abs(np.arcsin(np.linalg.norm(j['quat'][:, 1:], axis=1))) for j in D['JOINTS']]
        kmax = int(np.argmax(sum(amps))); kmin = int(np.argmin(sum(amps)))
        a = r.render(kmin, az, size=(600, 600), zoom=3.2, tgt=piv)
        b = r.render(kmax, az, size=(600, 600), zoom=3.2, tgt=piv)
        m = Image.new('RGB', (1200, 600)); m.paste(a, (0, 0)); m.paste(b, (600, 0)); m.save(os.path.join(base, 'flutter2.png'))
    elif mode == 'poster':
        r = R(os.path.join(base, 'render_data2.pkl'), base, 9e6)
        im = r.render(int(sys.argv[3]), 0, size=(1200, 1500), alpha=True)
        im.save(os.path.join(base, 'poster2.png')); im.save(os.path.join(base, 'poster2.webp'), quality=88)
    elif mode == 'video':
        r = R(os.path.join(base, 'render_data2.pkl'), base, 3.5e6)
        od = os.path.join(base, 'pv2'); os.makedirs(od, exist_ok=True)
        for j, k in enumerate(range(0, 360, 2)):
            r.render(k, 25 * math.sin(2 * math.pi * k / 360)).save(os.path.join(od, f'{j:04d}.png'))

def leaf_closeup(base, k=60):
    r = R(os.path.join(base, 'render_data2.pkl'), base, 2.5e7)
    D = r.D; ims = []
    for li, az_off in [(1, 25), (3, -30), (2, 60)]:
        t = D['LEAVES'][li]['pos'][k]
        az = math.degrees(math.atan2(t[0], t[2])) + az_off
        ims.append(r.render(k, az, size=(500, 500), zoom=5.5, tgt=t))
    m = Image.new('RGB', (1500, 500)); [m.paste(im, (i * 500, 0)) for i, im in enumerate(ims)]
    m.save(os.path.join(base, 'leaf_closeup3.png'))
if __name__ == '__main__' and sys.argv[2] == 'closeup':
    leaf_closeup(sys.argv[1])
