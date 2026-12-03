"""Solid, sculpted leaf mesh built from a leaf photo (RGBA, tip at top of image).

The outline comes from the photo's alpha. The leaf gets real thickness (thicker in the
middle, rounded at the rim), a folded midrib, carved veins taken from the photo's dark
vein lines, a wavy edge, an arch and a slight twist. Returns P, N, UV, I in metres."""
import numpy as np, math
from PIL import Image
from scipy import ndimage
from scipy.spatial import Delaunay
from skimage import measure


def build_leaf(tex_path, L, thick=0.0032, edge_thick=0.0009, rim_bulge=0.0005,
               groove=0.00045, mid_groove=0.0007, fold=0.20, arch=0.26, twist=0.35,
               wave=0.0022, grid_px=6.0, seed=0):
    rgba = np.array(Image.open(tex_path).convert('RGBA')).astype(float) / 255
    H, W = rgba.shape[:2]
    mask = ndimage.gaussian_filter(rgba[..., 3], 1.2)
    inside = mask > 0.5
    lab, n = ndimage.label(inside)
    if n > 1:
        sizes = ndimage.sum(inside, lab, range(1, n + 1)); inside = lab == (np.argmax(sizes) + 1)
    inside = ndimage.binary_fill_holes(inside)
    px2m = L / H                                     # metres per pixel (length runs along image height)
    dist = ndimage.distance_transform_edt(inside)
    dn = dist / dist.max()

    # ---- carved veins from the photo (dark thin lines), plus the midrib line
    lum = rgba[..., :3] @ np.array([0.3, 0.59, 0.11])
    veins = np.clip(ndimage.gaussian_filter(lum, 3.5) - ndimage.gaussian_filter(lum, 0.8), 0, None)
    veins = ndimage.gaussian_filter(veins, 0.9)
    veins /= max(np.percentile(veins[inside], 99), 1e-6)
    veins = np.clip(veins, 0, 1) * inside
    cols = np.arange(W)
    mid_x = np.array([(cols * inside[r]).sum() / max(inside[r].sum(), 1) for r in range(H)])
    rows_on = inside.sum(1) > 0
    mid_x[~rows_on] = np.interp(np.where(~rows_on)[0], np.where(rows_on)[0], mid_x[rows_on])
    mid_x = ndimage.gaussian_filter1d(mid_x, 12)

    # ---- outline (dense, evenly spaced)
    cs = measure.find_contours(inside.astype(float), 0.5)
    c = max(cs, key=len)                              # (row, col)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    m = int(min(260, max(120, s[-1] / 3.0)))
    ss = np.linspace(0, s[-1], m, endpoint=False)
    outline = np.stack([np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])], 1)
    if np.sum(outline[:-1, 1] * outline[1:, 0] - outline[1:, 1] * outline[:-1, 0]) < 0:   # make CCW in (col,row)
        outline = outline[::-1]

    # ---- interior points on a jittered grid
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[grid_px / 2:H:grid_px, grid_px / 2:W:grid_px]
    pts = np.stack([rr.ravel(), cc.ravel()], 1) + rng.uniform(-0.25, 0.25, (rr.size, 2)) * grid_px
    pts[:, 0] = np.clip(pts[:, 0], 0, H - 1); pts[:, 1] = np.clip(pts[:, 1], 0, W - 1)
    keep = dist[pts[:, 0].astype(int), pts[:, 1].astype(int)] > grid_px * 0.7
    pts2d = np.vstack([outline, pts[keep]])          # outline first
    M = len(outline)

    tri = Delaunay(pts2d[:, ::-1]).simplices         # (col,row) plane
    def ins(p):
        r = np.clip(p[:, 0].round().astype(int), 0, H - 1); q = np.clip(p[:, 1].round().astype(int), 0, W - 1)
        return mask[r, q] > 0.35
    cen = pts2d[tri].mean(1)
    ok = ins(cen)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ok &= ins((pts2d[tri[:, a]] + pts2d[tri[:, b]]) / 2)
        # drop long bridges across notches
        ok &= np.linalg.norm(pts2d[tri[:, a]] - pts2d[tri[:, b]], axis=1) < grid_px * 2.6
    tri = tri[ok]

    # orientation: want CCW seen from +y (leaf top) in leaf-space x (=col) / z (= -row)
    def area(t):
        p = pts2d[t]; x = p[..., 1]; z = -p[..., 0]
        return (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])
    # glTF CCW front with +y normal for (x, z): normal = (b-a) x (c-a); y-comp = dz*dx' - dx*dz'
    tri = np.where((area(tri) > 0)[:, None], tri[:, ::-1], tri)

    def sample(img, p):
        return ndimage.map_coordinates(img, [p[:, 0], p[:, 1]], order=1, mode='nearest')

    # ---- per-point attributes
    def attrs(p):
        x = (p[:, 1] - W / 2) * px2m                 # across
        z = (H / 2 - p[:, 0]) * px2m                  # along: + toward tip (image top)
        d = np.clip(sample(dn, p), 0, 1)
        t = edge_thick + (thick - edge_thick) * np.sqrt(d)
        vv = sample(veins, p)
        mx = np.interp(p[:, 0], np.arange(H), mid_x)
        dx_mid = (p[:, 1] - mx) * px2m
        midg = np.exp(-(dx_mid / (0.0011 + 0.0006 * d)) ** 2) * np.clip((H - p[:, 0]) / H * 1.4, 0.2, 1)
        relief = -groove * vv - mid_groove * midg     # carved into the top face
        return x, z, t, relief, dx_mid
    x, z, t, relief, dx_mid = attrs(pts2d)
    sl = z / L                                        # -0.5 stem .. +0.5 tip
    xr = np.clip(x / (np.abs(x).max() + 1e-9), -1, 1)
    # overall form: fold along the midrib, arch, tip droop, wavy margin
    form = (-fold * L * 0.25 * np.sqrt(xr * xr + 0.02) - arch * L * sl * sl
            - 0.08 * L * np.clip(sl, 0, None) ** 3 * 8)
    d_all = np.clip(sample(dn, pts2d), 0, 1)
    ang = np.arctan2(x, z * 0.6)
    form += wave * (1 - d_all) ** 1.6 * np.sin(ang * 5 + 0.7 * seed + sl * 4)

    top_y = form + t * 0.5 + relief
    bot_y = form - t * 0.5                           # underside kept smooth

    # ---- boundary loops of the top surface (these, not the raw contour, get the rim)
    ed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(ed, 1)
    u_, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = ed[cnt[inv.ravel()] == 1]
    nxt = {}
    for a_, b_ in bnd: nxt.setdefault(a_, []).append(b_)
    loops, used = [], set()
    for a_, b_ in bnd:
        if (a_, b_) in used: continue
        loop = [a_]; cur, nb = a_, b_; used.add((a_, b_))
        while nb != loop[0] and len(loop) < len(bnd) + 2:
            loop.append(nb)
            cand = [c_ for c_ in nxt.get(nb, []) if (nb, c_) not in used]
            if not cand: break
            used.add((nb, cand[0])); cur, nb = nb, cand[0]
        if len(loop) >= 3: loops.append(loop)

    NP = len(pts2d)
    X = list(x) + list(x); Z = list(z) + list(z); Y = list(top_y) + list(bot_y)
    UVl = [np.stack([pts2d[:, 1] / W, pts2d[:, 0] / H], 1)] * 2
    rim = []
    base = 2 * NP
    for loop in loops:
        lp = np.array(loop); o = pts2d[lp]
        tng = np.roll(o, -1, 0) - np.roll(o, 1, 0); tng /= np.maximum(np.linalg.norm(tng, axis=1, keepdims=True), 1e-9)
        nr = np.stack([tng[:, 1], -tng[:, 0]], 1)
        flip = ins(o + nr * 2.5) & ~ins(o - nr * 2.5)
        nr[flip] = -nr[flip]
        rp = o + nr * (rim_bulge / px2m)
        X += list((rp[:, 1] - W / 2) * px2m); Z += list((H / 2 - rp[:, 0]) * px2m)
        Y += list((top_y[lp] + bot_y[lp]) / 2)
        UVl.append(np.stack([np.clip(rp[:, 1], 0, W - 1) / W, np.clip(rp[:, 0], 0, H - 1) / H], 1))
        k = len(lp)
        for i in range(k):
            j = (i + 1) % k
            t0, t1 = lp[i], lp[j]; b0, b1 = t0 + NP, t1 + NP; r0, r1 = base + i, base + j
            # top boundary edge runs t0->t1 in the top triangle, so the rim uses t1->t0
            rim += [[t1, t0, r0], [t1, r0, r1], [r1, r0, b0], [r1, b0, b1]]
        base += k
    P = np.stack([np.array(X), np.array(Y), np.array(Z)], 1)
    UV = np.vstack(UVl)
    I_top = tri
    I_bot = tri[:, ::-1] + NP
    I_rim = np.array(rim)
    I = np.vstack([I_top, I_bot, I_rim])

    # twist along the length
    a = twist * (P[:, 2] / L)
    px_, py_ = P[:, 0].copy(), P[:, 1].copy()
    P[:, 0] = px_ * np.cos(a) - py_ * np.sin(a); P[:, 1] = px_ * np.sin(a) + py_ * np.cos(a)
    P -= P.mean(0)

    # make the rim faces point outward: check against centroid-based outward direction
    def face_normals(I):
        return np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    fn = face_normals(I)
    if np.mean(fn[:len(I_top), 1]) < 0:               # top must face +y
        I = I[:, ::-1]; fn = -fn
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, I[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    aspect = W / H
    return P, N, UV, I.astype(np.int64), aspect
