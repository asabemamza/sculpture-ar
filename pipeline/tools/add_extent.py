"""Add USD extent / extentsHint to every Mesh and the SkelRoot in a USDZ, changing nothing else."""
import sys, re, zipfile, struct, numpy as np

def mesh_points(block):
    m = re.search(r'point3f\[\] points = \[(.*?)\]', block, re.S)
    return np.array(re.findall(r'\(([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)', m.group(1)), float)

def fmt(lo, hi):
    return f'[({lo[0]:.5f}, {lo[1]:.5f}, {lo[2]:.5f}), ({hi[0]:.5f}, {hi[1]:.5f}, {hi[2]:.5f})]'

def patch(usda, root_name, margin):
    starts = [m.start() for m in re.finditer(r'def (Mesh|Xform|SkelRoot|Skeleton|Scope|Material|Shader) "', usda)]
    out, last = [], 0
    meshes = [m for m in re.finditer(r'def Mesh "Geometry" \(\s*prepend apiSchemas = \[[^\]]*\]\s*\)\s*\{\n', usda)]
    sculpt_ext = None
    for m in meshes:
        nxt = min([s for s in starts if s > m.end()] + [len(usda)])
        P = mesh_points(usda[m.end():nxt])
        lo, hi = P.min(0), P.max(0)
        if '"SkelBindingAPI"' in m.group(0):          # the sculpture: allow for the leaf flutter
            lo, hi = lo - margin, hi + margin; lo[1] = max(lo[1], P.min(0)[1]); sculpt_ext = (lo, hi)
        out.append(usda[last:m.end()]); out.append(f'            float3[] extent = {fmt(lo, hi)}\n'); last = m.end()
    out.append(usda[last:]); usda = ''.join(out)
    sk = re.search(r'def SkelRoot "' + root_name + r'" \(\s*prepend apiSchemas = \["SkelBindingAPI"\]\s*\)\s*\{\n', usda)
    lo, hi = sculpt_ext
    ins = f'        float3[] extent = {fmt(lo, hi)}\n        float3[] extentsHint = {fmt(lo, hi)}\n'
    return usda[:sk.end()] + ins + usda[sk.end():]

def rewrite(src, dst, root_name, margin):
    z = zipfile.ZipFile(src); names = z.namelist()
    files = [(n, z.read(n)) for n in names]
    files[0] = (names[0], patch(files[0][1].decode(), root_name, margin).encode())
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED) as w:
        for name, data in files:
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_STORED
            off = w.fp.tell() + 30 + len(name.encode()); padn = (64 - (off + 4) % 64) % 64
            zi.extra = struct.pack('<HH', 0x1986, padn) + b'\0' * padn
            w.writestr(zi, data)

if __name__ == '__main__':
    rewrite(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
