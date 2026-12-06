# NOT IN USE: tested on iPhone Dec 2026, tipped the sculpture on its side and stopped the animation.
"""Make a sculpture USDZ turn to face the viewer when AR Quick Look places it (iPhone / iPad).

Quick Look keeps the model lined up with the direction the phone pointed when the camera opened, so if
the visitor turns while it looks for the floor, the sculpture lands side-on. This wraps everything in the
scene (sculpture + floating leaves/flowers/rings) in one "Content" group and adds a Quick Look behaviour:
when the scene starts, Content turns about the vertical axis only so its front (+Z) faces the camera,
then stops, so the visitor can still walk around it.

usage: python3 face_viewer.py in.usdz out.usdz [turn_seconds]
Run AFTER add_extent.py. Changes nothing else; idempotent (skips files already done)."""
import sys, re, zipfile, struct

SCENE = '/Root/Scenes/Scene'

def patch(usda, secs):
    if 'def Preliminary_Behavior "FaceViewer"' in usda:
        return usda
    L = usda.split('\n')
    s = next(i for i, l in enumerate(L) if l.strip().startswith('def Xform "Scene"'))
    # first content prim after the anchoring tokens
    a = next(i for i in range(s, len(L)) if 'preliminary:planeAnchoring:alignment' in L[i] or 'preliminary:anchoring:type' in L[i])
    while 'preliminary:' in L[a + 1]: a += 1
    c0 = a + 1
    # the Scene's closing brace: brace-match from the Scene's own opening brace (after its metadata)
    o = max(i for i in range(s, a) if L[i].strip() == '{')
    depth, e = 0, None
    for i in range(o, len(L)):
        depth += L[i].count('{') - L[i].count('}')
        if depth == 0:
            e = i; break
    body = '\n'.join(L[c0:e]).replace(f'<{SCENE}/', f'<{SCENE}/Content/')
    head = '\n'.join(L[:c0]).replace(f'<{SCENE}/', f'<{SCENE}/Content/')
    tail = '\n'.join(L[e:])
    beh = f'''
    def Xform "Content"
    {{
{body}
    }}

    def Preliminary_Behavior "FaceViewer"
    {{
        rel triggers = [ <{SCENE}/FaceViewer/Start> ]
        rel actions = [ <{SCENE}/FaceViewer/Turn> ]
        uniform bool exclusive = 0

        def Preliminary_Trigger "Start"
        {{
            uniform token info:id = "SceneTransition"
            uniform token type = "enter"
        }}

        def Preliminary_Action "Turn"
        {{
            uniform token info:id = "LookAtCamera"
            rel affectedObjects = [ <{SCENE}/Content> ]
            uniform double duration = {secs}
            uniform vector3d front = (0, 0, 1)
            uniform vector3d upVector = (0, 1, 0)
            uniform token multiplePerformOperation = "ignore"
        }}
    }}
'''
    out = head + beh + tail
    assert out.count('{') == out.count('}'), 'unbalanced braces'
    return out

def rewrite(src, dst, secs):
    z = zipfile.ZipFile(src); files = [(n, z.read(n)) for n in z.namelist()]
    files[0] = (files[0][0], patch(files[0][1].decode(), secs).encode())
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED) as w:
        for name, data in files:
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_STORED
            off = w.fp.tell() + 30 + len(name.encode()); padn = (64 - (off + 4) % 64) % 64
            zi.extra = struct.pack('<HH', 0x1986, padn) + b'\0' * padn
            w.writestr(zi, data)

if __name__ == '__main__':
    rewrite(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.6)
