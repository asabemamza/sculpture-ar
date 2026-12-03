import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.vq import kmeans2

def segment(SP, SUV, SI, tex_path, rings=2):
    hsv = np.array(Image.open(tex_path).convert('RGB').convert('HSV')).astype(float)
    H, W = hsv.shape[:2]
    def leafy(uv):
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        c = hsv[y, x]; h = c[:, 0] * 360 / 255; s = c[:, 1] / 255; v = c[:, 2] / 255
        return (h > 52) & (h < 160) & (s > 0.13) & (v > 0.28)
    pts = [SUV[SI].mean(1)] + [SUV[SI[:, k]] for k in range(3)] + \
          [(SUV[SI[:, k]] + SUV[SI[:, (k + 1) % 3]]) / 2 for k in range(3)]
    tl = sum(leafy(p).astype(int) for p in pts) >= 3
    key = np.round(SP / 1e-5).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True); weld = weld.ravel()
    n = weld.max() + 1; nt = len(SI)
    WT = weld[SI]
    # triangle-vertex incidence for morphological closing on the surface
    M = csr_matrix((np.ones(nt * 3), (np.repeat(np.arange(nt), 3), WT.ravel())), shape=(nt, n))
    def dil(t):
        v = (M.T @ t.astype(float)) > 0; return (M @ v.astype(float)) > 0
    def ero(t):
        v = (M.T @ (~t).astype(float)) > 0; return ~((M @ v.astype(float)) > 0)
    for _ in range(rings): tl = dil(tl)
    for _ in range(rings): tl = ero(tl)
    T = WT[tl]
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    tri_idx = np.where(tl)[0]; tri_lab = lab[T[:, 0]]
    wpos = np.zeros((n, 3)); wpos[weld] = SP
    leaves = []
    for L in np.unique(tri_lab):
        tris = tri_idx[tri_lab == L]
        vs = np.unique(WT[tris])
        if len(vs) < 30: continue
        ext = np.ptp(wpos[vs], 0).max()
        if ext < 0.015: continue
        k = int(np.ceil(ext / 0.055))
        if k <= 1: leaves.append(tris); continue
        cen = SP[SI[tris]].mean(1)
        _, lb = kmeans2(cen, k, seed=1, minit='++')
        for j in range(k):
            tt = tris[lb == j]
            if len(tt) >= 20: leaves.append(tt)
    return leaves, weld, M
