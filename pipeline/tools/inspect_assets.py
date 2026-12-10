#!/usr/bin/env python3
"""Preflight an artwork GLB + USDZ pair BEFORE running the viewer asset pipeline.

The pipeline (smooth normals, hole capping, roughness, 3x scale) was calibrated against one
specific photogrammetry exporter. On a file from somewhere else those steps can be unnecessary,
or actively wrong: scaling a model that already carries a transform double-scales it, capping a
closed mesh adds junk, and re-adding normals to a model that has authored ones throws away the
artist's shading.

This script measures what is actually in the files and prints which steps are needed, which are
already done, and which would be unsafe. It changes nothing.

usage: inspect_assets.py <file.glb> [file.usdz]
"""
import json
import os
import struct
import sys
import zipfile
from collections import defaultdict

import numpy as np

try:
    from pxr import Usd, UsdGeom
    HAVE_USD = True
except ImportError:
    HAVE_USD = False

OK, WARN, BAD, INFO = 'ok', 'needs work', 'UNSAFE', 'info'
notes = []


def note(level, text):
    notes.append((level, text))


def read_accessor(g, blob, i):
    a = g['accessors'][i]
    bv = g['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    dt = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}[a['componentType']]
    n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    itemsize = n * np.dtype(dt).itemsize
    stride = bv.get('byteStride')
    if stride and stride != itemsize:
        return None, 'interleaved'
    arr = np.frombuffer(bytes(blob[off:off + a['count'] * itemsize]), dtype=dt)
    return (arr.reshape(a['count'], n) if n > 1 else arr), None


def inspect_glb(path):
    print('=' * 74)
    print('GLB  %s   %.2f MB' % (os.path.basename(path), os.path.getsize(path) / 1e6))
    print('=' * 74)
    d = open(path, 'rb').read()
    magic, ver, total = struct.unpack('<III', d[:12])
    if magic != 0x46546C67:
        note(BAD, 'not a GLB container')
        return
    jl, = struct.unpack('<I', d[12:16])
    g = json.loads(d[20:20 + jl])
    bo = 20 + jl
    bl, _ = struct.unpack('<II', d[bo:bo + 8])
    blob = d[bo + 8:bo + 8 + bl]
    print('  glTF %s, declared length matches file: %s' % (ver, total == len(d)))
    print('  generator: %s' % g.get('asset', {}).get('generator', 'unstated'))

    nmesh = len(g.get('meshes', []))
    nprim = sum(len(m['primitives']) for m in g.get('meshes', []))
    nmat = len(g.get('materials', []))
    nimg = len(g.get('images', []))
    print('  meshes %d | primitives %d | materials %d | images %d | nodes %d'
          % (nmesh, nprim, nmat, nimg, len(g.get('nodes', []))))
    if g.get('extensionsUsed'):
        print('  extensionsUsed: %s' % g['extensionsUsed'])
        note(WARN, 'uses glTF extensions; the pipeline rewrites buffers and does not preserve '
                   'extension-owned data. Review before processing.')
    if g.get('animations'):
        note(BAD, 'has animations; the pipeline rebuilds accessors and would break them')
    if g.get('skins'):
        note(BAD, 'has skins; the pipeline rebuilds accessors and would break them')
    if nmesh != 1 or nprim != 1:
        note(BAD, 'pipeline assumes ONE mesh with ONE primitive, found %d/%d. It will refuse to '
                  'run. Either merge the mesh or extend the script to loop over primitives.'
             % (nmesh, nprim))
        return
    if nmat > 1:
        note(WARN, '%d materials; roughness is only applied to material 0' % nmat)

    prim = g['meshes'][0]['primitives'][0]
    attrs = list(prim['attributes'].keys())
    print('  vertex attributes: %s' % attrs)
    if prim.get('mode', 4) != 4:
        note(BAD, 'primitive mode %s is not TRIANGLES' % prim.get('mode'))
        return
    if 'indices' not in prim:
        note(BAD, 'non-indexed geometry; hole detection assumes indices')
        return

    pos, err = read_accessor(g, blob, prim['attributes']['POSITION'])
    if err:
        note(BAD, 'interleaved vertex buffer; the pipeline does not handle this')
        return
    idx, _ = read_accessor(g, blob, prim['indices'])
    idx = idx.astype(np.int64).reshape(-1, 3)
    pos = pos.astype(np.float64)
    print('  vertices %d | triangles %d' % (len(pos), len(idx)))

    # --- normals
    if 'NORMAL' in prim['attributes']:
        nr, _ = read_accessor(g, blob, prim['attributes']['NORMAL'])
        L = np.linalg.norm(nr.astype(np.float64), axis=1)
        print('  NORMAL: present, unit-length %.4f..%.4f' % (L.min(), L.max()))
        note(OK, 'normals already authored. Do NOT regenerate them: you would discard the '
                 'original shading. Skip the smooth-normal step.')
    else:
        print('  NORMAL: ABSENT')
        note(WARN, 'no normals. glTF then mandates FLAT faceted shading on spec-compliant '
                   'renderers (Android Scene Viewer). three.js hides this by smoothing silently, '
                   'so the web page will look fine. Generate welded smooth normals.')

    # --- seam duplicates
    uniq = len(np.unique(np.round(pos, 6), axis=0))
    dup = len(pos) - uniq
    print('  unique 3D points %d (%d duplicates, %.1f%%)' % (uniq, dup, 100 * dup / max(len(pos), 1)))
    if dup:
        note(WARN, '%d duplicate positions from UV seams. Normals MUST be welded by position or '
                   'every seam keeps a hard crease.' % dup)

    # --- watertightness
    _, inv = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
    cnt = defaultdict(int)
    for t in inv[idx]:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            cnt[(a, b) if a < b else (b, a)] += 1
    openn = sum(1 for c in cnt.values() if c == 1)
    print('  open boundary edges: %d' % openn)
    if openn:
        wp = np.zeros((inv.max() + 1, 3))
        wp[inv] = pos
        bverts = {v for e, c in cnt.items() if c == 1 for v in e}
        ys = wp[sorted(bverts)][:, 1]
        onbase = (ys < pos[:, 1].min() + 0.002).mean()
        print('    %.0f%% of boundary vertices sit on the base plane' % (100 * onbase))
        note(WARN, 'mesh is HOLLOW (%d open edges). With backface culling you see through it and '
                   'the base dissolves into the surface. Cap the boundary loops.' % openn)
    else:
        note(OK, 'already watertight. Skip the capping step.')

    # --- material
    m = g['materials'][0] if nmat else {}
    pbr = m.get('pbrMetallicRoughness', {})
    rough = pbr.get('roughnessFactor')
    metal = pbr.get('metallicFactor')
    print('  material: roughness=%s metallic=%s doubleSided=%s alphaMode=%s baseColorTexture=%s'
          % (rough if rough is not None else 'ABSENT (defaults to 1.0)',
             metal if metal is not None else 'ABSENT (defaults to 1.0)',
             m.get('doubleSided', False), m.get('alphaMode', 'OPAQUE (default)'),
             'baseColorTexture' in pbr))
    if rough is None:
        note(WARN, 'roughnessFactor absent, so it defaults to 1.0 and renders glazed surfaces as '
                   'chalk. Set it explicitly.')
    if metal is None:
        note(BAD, 'metallicFactor absent, so it defaults to 1.0 (fully metallic). Almost certainly '
                  'wrong for ceramic. Set it to 0.')
    if m.get('alphaMode') in ('BLEND', 'MASK'):
        note(WARN, 'alphaMode is %s, so the model may render translucent. Confirm that is '
                   'intended.' % m.get('alphaMode'))

    # --- root transform
    root_i = g['scenes'][0]['nodes'][0]
    root = g['nodes'][root_i]
    print('  root node: %s' % {k: v for k, v in root.items() if k != 'children'})
    if 'matrix' in root:
        note(BAD, 'root node uses a matrix. The pipeline sets node["scale"], which a matrix '
                  'overrides. Decompose it first or the scale silently does nothing.')
    elif 'scale' in root:
        note(BAD, 'root already carries scale %s. Applying the 3x step again COMPOUNDS it. This '
                  'file looks already processed: rebuild from the pristine original instead.'
             % root['scale'])
    else:
        note(OK, 'no root scale yet, safe to apply the AR size multiplier.')
    if len(g.get('nodes', [])) > 1:
        note(WARN, '%d nodes; scale on the root only affects its subtree' % len(g['nodes']))

    # --- size and footing
    a = g['accessors'][prim['attributes']['POSITION']]
    s = root.get('scale', [1, 1, 1])[1]
    h = (a['max'][1] - a['min'][1])
    print('  bbox Y %.4f .. %.4f  -> height %.4f m (x%s = %.4f m placed)'
          % (a['min'][1], a['max'][1], h, s, h * s))
    if abs(a['min'][1]) > 0.002:
        note(WARN, 'base is at Y=%.4f, not 0. In AR the model may float above or sink below the '
                   'detected surface. Translate so minY is 0.' % a['min'][1])
    else:
        note(OK, 'base sits on Y=0, so it rests correctly on an AR plane.')
    return {'height': h * s, 'raw_height': h, 'dims': [a['max'][i] - a['min'][i] for i in range(3)]}


def inspect_usdz(path):
    print()
    print('=' * 74)
    print('USDZ %s   %.2f MB' % (os.path.basename(path), os.path.getsize(path) / 1e6))
    print('=' * 74)
    try:
        z = zipfile.ZipFile(path)
    except Exception as e:
        note(BAD, 'not a readable zip: %s' % e)
        return
    names = z.namelist()
    tex = [n for n in names if n.lower().endswith(('.jpg', '.jpeg', '.png', '.exr'))]
    print('  entries: %s' % names)
    print('  embedded textures: %d' % len(tex))
    if not tex:
        note(BAD, 'no embedded texture. Quick Look will render this blank or untextured. '
                  'Re-export with textures embedded.')
    else:
        note(OK, 'texture embedded, so Quick Look should render it')

    if not HAVE_USD:
        note(INFO, 'usd-core not installed, so scale/transform checks were skipped '
                   '(pip install usd-core)')
        return
    stage = Usd.Stage.Open(path)
    dp = stage.GetDefaultPrim()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    print('  metersPerUnit %s | upAxis %s | defaultPrim %s (%s)'
          % (mpu, UsdGeom.GetStageUpAxis(stage), dp.GetPath(), dp.GetTypeName()))
    ops = [(o.GetOpName(), o.Get()) for o in UsdGeom.Xformable(dp).GetOrderedXformOps()]
    print('  default prim xformOps: %s' % (ops or 'none'))
    if ops:
        note(BAD, 'default prim ALREADY has transform ops %s. Adding another scale COMPOUNDS it. '
                  'This file looks already processed: rebuild from the pristine original.' % ops)
    else:
        note(OK, 'no existing xformOps, safe to apply the AR size multiplier')

    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = bc.ComputeWorldBound(dp).ComputeAlignedRange()
    sz = r.GetSize()
    print('  bbox Y %.4f .. %.4f -> height %.4f m' % (r.GetMin()[1], r.GetMax()[1], sz[1] * mpu))
    if abs(r.GetMin()[1]) > 0.002:
        note(WARN, 'USDZ base is at Y=%.4f, not 0; it may float or sink in Quick Look'
             % r.GetMin()[1])
    for p in stage.Traverse():
        if p.GetTypeName() == 'Mesh':
            msh = UsdGeom.Mesh(p)
            nrm = msh.GetNormalsAttr().Get()
            pts = msh.GetPointsAttr().Get()
            print('  mesh %s: points %d, authored normals %d, subdivisionScheme %s, doubleSided %s'
                  % (p.GetName(), len(pts) if pts else 0, len(nrm) if nrm else 0,
                     msh.GetSubdivisionSchemeAttr().Get(), msh.GetDoubleSidedAttr().Get()))
            break
    return {'height': sz[1] * mpu, 'dims': [sz[i] * mpu for i in range(3)]}


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    gi = inspect_glb(sys.argv[1])
    ui = inspect_usdz(sys.argv[2]) if len(sys.argv) > 2 else None

    # Are the two files even the same artwork? Compare proportions, which survive scaling.
    if gi and ui:
        print()
        print('=' * 74)
        print('PAIR CHECK')
        print('=' * 74)
        gd, ud = gi['dims'], ui['dims']
        gr = [gd[0] / gd[1], gd[2] / gd[1]]
        ur = [ud[0] / ud[1], ud[2] / ud[1]]
        diff = max(abs(gr[0] - ur[0]), abs(gr[1] - ur[1]))
        print('  GLB  proportions w/h %.4f  d/h %.4f   (height %.4f m)' % (gr[0], gr[1], gi['height']))
        print('  USDZ proportions w/h %.4f  d/h %.4f   (height %.4f m)' % (ur[0], ur[1], ui['height']))
        if diff > 0.05:
            note(BAD, 'the GLB and USDZ have DIFFERENT proportions (%.3f apart). These are '
                      'probably two different artworks, so iPhone and Android visitors would see '
                      'different objects from the same QR code.' % diff)
        else:
            note(OK, 'proportions match, so both files are the same artwork')
            if abs(gi['height'] - ui['height']) > 0.005:
                note(WARN, 'same artwork but different placed heights (GLB %.3f m vs USDZ %.3f m). '
                           'AR size will differ by platform; apply the scale to both.'
                     % (gi['height'], ui['height']))

    print()
    print('=' * 74)
    print('VERDICT')
    print('=' * 74)
    order = {BAD: 0, WARN: 1, OK: 2, INFO: 3}
    for lvl, txt in sorted(notes, key=lambda n: order[n[0]]):
        print('  [%-9s] %s' % (lvl, txt))
    if any(l == BAD for l, _ in notes):
        print('\n  >> At least one UNSAFE item. Do not run the pipeline until it is resolved.')
