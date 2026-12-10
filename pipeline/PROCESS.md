# Sculpture AR: how each piece is made

Tara (the first piece) set the standard. Repeat these steps for every new sculpture.

## Inputs per sculpture
- The 3D scan as a `.glb` (metres, base at y = 0)
- A clean photo of the real piece on white (for leaf/texture reference and the postcard)
- The piece's name and real size (H × W × D cm)
- What should move (leaves, petals, beads…) and anything unique about its animation

## Build (what `build_sculpture.py` does for Tara)
1. **Keep the scan untouched**: geometry and texture copied byte for byte; only smooth normals are added.
2. **Breathing details on the sculpture**: green glazed leaves are found on the scan texture
   (`tools/seg.py`), each rigged to a joint hinged at its stem end, tips lifting outward
   up to ~1 cm (real size) on their own rhythm. 25 leaves on Tara.
3. **Floating elements**: 5 solid sculpted leaves (`tools/leaf3d.py`: real thickness, carved veins,
   rounded rim, wavy edge) built from a photo of a real glazed leaf. They drift in wavy, uneven
   paths that hug the sculpture's outline about 2.5–3.5 cm away, never touching it or each other.
4. **Loop**: 12 s at 30 fps, seamless.
5. **AR size**: everything scaled ×4 (`S = 4.0`), so the piece opens at about 4× life size; pinch to resize.
6. **Grounding**: the iPhone file anchors to horizontal surfaces (floor or table).
7. **Outputs**: `<name>.glb` (Android/web, skinned + animated) and `<name>.usdz`
   (iPhone, UsdSkel + time-sampled leaves). Both must be rebuilt together after any change.
8. Preview stills/video with `tools/render2.py` before publishing.

For a new piece, copy `build_sculpture.py`, point `SRC` at the new scan, rename outputs,
and retune what is detected (hue range in `seg.py`) and what floats (leaf textures, count,
heights, gaps, speed). Then check the clearance printout: no floating element may touch the piece.

## Publish
- Page: `/<name>/index.html` (copy `/tara/index.html`; change title, h1, alt text, size, file names).
- Models: `/models/<name>.glb`, `/models/<name>.usdz`; poster: `/posters/<name>.webp`.
- Bump the `?v=` number on the model and poster links on every update so phones fetch the new files.
- Add a card to the gallery (`/index.html`).
- Push to `main`; Vercel deploys automatically.

## Domain naming
- Each sculpture gets its own Vercel domain on this project: **`<name>-sculpture.vercel.app`**,
  added in Vercel → project → Domains → Add Existing (Connect to Production).
- Its QR code points to **`https://<name>-sculpture.vercel.app/<name>`**.
- Tara: `https://tara-sculpture.vercel.app/tara` (old `/lady-tara` redirects to `/tara`).

## Postcard (A5 landscape, white, single-sided)
Made on the "Tara AR Postcard" design canvas. Layout set by the artist:
- Large QR code on the left (the biggest element).
- Right column centred: sculpture photo cut out from white, then the name in capitals
  (Manrope 600, ~43 px), then the headline in Inter italic 600 (~23 px):
  "Scan & place in space to activate the sculpture and for an immersive experience".
- Bottom: hairline divider, a centred mustard (#8A6A10) "CAPTURE" label, one centred line:
  "Take a photo or record your AR experience | Place it on the floor or a table | Pinch to resize | Walk around it",
  then "3D scan of the original work" in small grey.
- Always regenerate the QR for the sculpture's own domain and test that it scans before printing.

## Gooma (2nd piece)
- Scan: Abound, 30 × 22 × 25 cm; 8K texture reduced to 4K JPEG (q90) before building to keep files phone-sized.
- 31 leaves on the sculpture breathe (same rig as Tara).
- Floating leaves: recoloured to Gooma's sage green; motion is its own: **tilted orbits**, like leaves
  caught in an updraft, rising up one side past the crown and drifting down the other.
- Build: `pipeline/gooma/build_gooma.py`. Page `/gooma`, domain `gooma-sculpture.vercel.app`.

## Placement fix (all pieces)
The iPhone file must state its bounding box (`extent` on each mesh and on the SkelRoot, plus `extentsHint`),
or Quick Look guesses the size from the rig and the sculpture starts half sunk into the floor.
Run `python3 pipeline/tools/add_extent.py <in.usdz> <out.usdz> <RootName> 0.06` after every build.

## Biyu (3rd piece)
- Scan 29 × 16 × 12 cm, 4K texture (kept as is).
- Update: the artist chose to keep Biyu's sculpture completely still; only the 5 floating leaves move
  (`build_biyu.py` sets PARTS and leaves_tris empty). The first animated version is described below for reference.
- First version: 4 mustard perforated "flames" around her lower body sway from their base, opening outward and
  settling back with a soft flicker; the side ear hoop and the ring chain on the right swing like earrings;
  23 green leaves breathe; 5 floating leaves (recoloured olive) circle in gentle waves (Tara-style).
- Face rings and the dark zigzag crest stay still on purpose.
- Mustard pieces are found by colour (hue 25-55, saturated) and claimed before the leaves.
- Build: `pipeline/biyu/build_biyu.py`, then `add_extent.py`. Page `/biyu`, domain `biyu-sculpture.vercel.app`.

## Daya (4th piece)
- Scan 32 × 16 × 15 cm, 4K texture kept. Sculpture still (as chosen for Biyu); 5 floating leaves recoloured to
  Daya's pale sage, gentle wavy circling at five heights. Build: `pipeline/daya/build_daya.py` + `add_extent.py`.
  Page `/daya`, domain `daya-sculpture.vercel.app`.
- Daya update: a floating glazed mustard ring (her eye motif: thick disc with a round hole, no lid, 3.4 cm across,
  speckled mustard texture sampled from her glaze) orbits her at mid height while spinning like a slowly turning coin
  and tipping gently. Added in `build_daya.py` (`ring_mesh`, `ring_motion`), kept clear of her and of the leaves.

## Floating rings (Daya and Biyu)
- Three glazed mustard rings (the eye motif) in three sizes, made by `pipeline/tools/rings.py`:
  large 4.4 cm circles low and slow (1 spin per loop) in the opposite direction to the leaves; medium 3.4 cm at mid
  height (2 spins); small 2.4 cm rides high on a slightly tilted orbit and spins fastest (3 spins).
- Each sculpture's ring colour and speckle come from its own mustard glaze. `place_rings` keeps them clear of the
  sculpture (1.6 cm+), the leaves and each other, adjusting distance or timing if needed.

## Biyar (5th piece)
- Scan 29 × 14 × 14 cm, 4K texture kept. Sculpture still; 5 floating leaves (recoloured to her sage) and the
  three mustard rings (colour from her glaze), same pattern as Biyu; her bottom ring is a little smaller (3.9 cm). Build: `pipeline/biyar/build_biyar.py` +
  `add_extent.py`. Page `/biyar`, domain `biyar-sculpture.vercel.app`.

## Shida (6th piece)
- Scan 30 × 16 × 15 cm, 4K texture kept. Sculpture still. Her own movement: **a breath of leaves**: small leaves
  (3.6-4.4 cm, her sage) appear at her lips, grow as they drift out, turn aside quickly so her face stays clear,
  rise up around her head and shrink away. 4 leaf nodes x 2 lives per 12 s loop = a new leaf every 1.5 s.
- Uses node scale animation (glTF `scale` channel, USD `xformOp:scale` time samples). No circling leaves or rings.
- Build: `pipeline/shida/build_shida.py` + `add_extent.py`. Page `/shida`, domain `shida-sculpture.vercel.app`.
- Shida option B (for comparison, page `/shida-b`, not in the gallery): the dark branches at her mouth split into
  6 tendrils that slowly curl and uncurl from where they leave her mouth; the twig on her back sways gently;
  5 floating leaves and 3 mustard rings as on Biyar. Build: `pipeline/shida/build_shida_b.py`.
- **Shida final**: the artist chose a completely still sculpture with 5 floating leaves and 3 mustard rings (same
  paths as option B). `/shida` now serves this; the leaf-breath and option B versions are kept only as build scripts
  (`build_shida.py`, `build_shida_b.py`); the `/shida-b` page was removed. Build: `pipeline/shida/build_shida_final.py`.

## Takwas (7th piece)
- Scan 31 × 13 × 12 cm; 8K texture reduced to 4K. Sculpture still; 5 floating leaves (her sage) and 3 mustard rings
  kept small at the artist's request: 3.4 / 2.7 / 2.0 cm across. Build: `pipeline/takwas/build_takwas.py` +
  `add_extent.py`. Page `/takwas`, domain `takwas-sculpture.vercel.app`.
- Takwas update (surface quality): use the scan's full 8K texture untouched; add NO smooth normals to the GLB
  (viewers then shade it crisply, like the original); in the USDZ write flat per-face normals and a fully matte
  finish (roughness 1.0, as the original glTF). Smooth normals, glossier finish and 4K textures made the surface muddy.
  Cost: larger files (GLB ~14 MB, USDZ ~24 MB).
- Takwas brightness: texture darks lifted with a luminance curve (now L^0.64 with a soft highlight roll-off; colour ratios kept),
  highlights almost unchanged; re-encoded as JPEG q93 (7.8 MB).

## Hudu (8th piece), built to the Takwas standard
- Scan 30 × 16 × 12 cm. Full 8K texture with darks lifted (same curve as Takwas: L^0.64 + highlight roll-off,
  brightness 0.26 -> 0.40); no smooth normals in GLB, flat normals + matte finish in USDZ. Floating colours sampled
  from the brightened texture. Still sculpture; 5 floating leaves + 3 small rings (3.4 / 2.7 / 2.0 cm).
  Build: `pipeline/hudu/build_hudu.py` + `add_extent.py`. Page `/hudu`, domain `hudu-sculpture.vercel.app`.
- Hudu update: brightening reverted at the artist's request; she uses her original scan texture untouched
  (crisp shading and matte finish kept); floating colours re-sampled from the original texture.

## Page tip (every sculpture, including future ones)
Directly under the AR button, before the hints: `<p class="ar-tip" id="ar-tip">Lost it? Switch to Object and back
to AR to place it in front of you.</p>` (style `.ar-tip`, muted 12 px, centred). On Android a small script swaps the
text to "Lost it? Close the AR view and tap “View in your space” again to place it in front of you."

## Uku (9th)
- Still sculpture, original brightness, Takwas surface standard (8K, flat normals, matte).
- Rings replaced by three of her own red flowers: the front flower was lifted from the scan
  (`pipeline/uku/flower.npz`, UVs into her own texture), scaled to 4.0 / 3.2 / 2.5 cm and moved with
  the same orbit/spin as the rings. `rings.place_rings` now accepts `base_mesh` for any floating object.
- Build: `pipeline/uku/build_uku.py` + `add_extent.py ... Uku 0.06`. Page `/uku`, domain `uku-sculpture.vercel.app`.
- Flower faces are doubled (reversed) in the USD so the back shows; GLB uses a doubleSided matte material.

## Bakwai (10th)
- Still sculpture, original brightness, Takwas surface standard. Same floating pieces as Uku: Uku's leaves
  (`uleaf_a/b.png`) and Uku's red flower at 4.0 / 3.2 / 2.5 cm.
- The flower's 18 texture patches were cut out of Uku's 8K atlas and packed into `pipeline/bakwai/flower_tex.jpg`
  (2048 px, 0.36 MB, pixel-identical), with UVs remapped in `pipeline/bakwai/flower.npz`. Reuse these two files
  to put the flower on any sculpture without carrying Uku's texture.
- Build: `pipeline/bakwai/build_bakwai.py` + `add_extent.py ... Bakwai 0.06`. Page `/bakwai`, domain `bakwai-sculpture.vercel.app`.

## Facing the visitor at placement (Dec 2026)
- All 10 model files already face +Z (the front for glTF, Scene Viewer and Quick Look); checked with front/side/back renders.
- Pages: every page snaps the 3D view back to face-on (`faceFront`) when the AR button is pressed, so browser AR
  (Android WebXR) places her facing the visitor rather than whichever side was last shown.
- iPhone: tried `tools/face_viewer.py` (Quick Look LookAtCamera behaviour on scene start). Tested on iPhone 17 Pro, Dec 2026:
  it tipped the sculpture onto its side AND stopped all animation (behaviours turn off Quick Look's auto-play).
  Do NOT use. Quick Look has no other setting for the starting angle; the sculpture faces the way the phone
  pointed when the AR camera opened.

## Domain (Dec 2026)
- Main address for print: **https://ar.asabemamza.com/<name>** (CNAME `ar` → Vercel, set in Wix DNS for asabemamza.com).
- Print QR codes (SVG) in `pipeline/qr/`, error correction Q, verified by decoding. Print ≥ 2.5 cm wide.
- The old `<name>-sculpture.vercel.app` addresses still work; new printed material should use ar.asabemamza.com.

## Android "no AR" (Dec 2026)
- GLB = Android (Scene Viewer / WebXR) and the 3D view; USDZ = iPhone only. Both are fine.
- If Scene Viewer can't launch (not Chrome, or Google Play Services for AR missing/outdated), Android returns to
  the page with `#model-viewer-no-ar-fallback` and model-viewer hides the AR button for that visit.
- Pages: on Android, if AR is unavailable and the page is not in Chrome (Samsung Internet, QR-scanner in-app
  browsers), show a one-tap "Open in Chrome" (intent link, no install). In Chrome, show "Try again" (reload without marker).

## Tara viewer (brief: ARTWORK_VIEWER_REPLICATION_PROMPT, Dec 2026)
- Page `/tara-viewer` (light "gallery wall" template). Uses the live animated files /models/tara.glb?v=6 and tara.usdz?v=7, unchanged.
- Preflight (`tools/inspect_assets.py` + manual sculpture checks): animated + skinned + 6 meshes, so the brief's asset pipeline
  is UNSAFE and was not run. Normals present (skip), metallic 0, roughness left absent on purpose (matte; gloss caused Tara's
  whitish cast), already 4x in geometry (1.405 m, minY 0), 10 tiny open edges left (capping unsafe on a skinned mesh).
- Added autoplay + animation-name so the leaves move. `/TARA-VIEWER` redirects to `/tara-viewer` (paths are case-sensitive).

## Android AR launch (Dec 2026)
- On Android every page now intercepts "View in your space" and opens Scene Viewer through the Google app
  (`package=com.google.android.googlequicksearchbox`, mode=ar_preferred, resizable, fallback = the page without hash).
  model-viewer's own Android launch (WebXR / its Scene Viewer handoff) could bounce back to the page so the tap seemed
  to do nothing and the button vanished. Works from Chrome and Samsung Internet; iPhone path unchanged (Quick Look).
- If model-viewer reports no AR on Android, the same Scene Viewer button is shown in the AR button's place.
- Update: a JS redirect from the click handler was still not reliable on Android. Now, on Android, model-viewer's button
  is hidden and replaced at load by a plain <a href="intent://arvr.google.com/scene-viewer/1.0?...googlequicksearchbox...">
  in the same place/style (Google's documented HTML method), so the visitor's tap lands on a real link. iPhone unchanged.
- Root cause of "nothing happens" on the test Samsung: the QR link opened in **Firefox for Android** (UA Gecko/Firefox).
  Firefox has no WebXR, model-viewer excludes it from Scene Viewer, and Firefox can block links that open other apps.
  Pages now detect Android Firefox and show "Open in Chrome" (intent to com.android.chrome) + a copy-link backup.
  Chrome / Samsung Internet: Scene Viewer link via the Google app. iPhone (any browser): Quick Look, unchanged.
- Firefox: the Chrome intent now carries S.browser_fallback_url=page#chrome-blocked; when Firefox blocks app hand-offs
  ('Open links in apps' = Never) the page reloads with that marker and tells the visitor to copy the link into Chrome.
- DECISION (Dec 9, 10:55 pm): Asabe tested the labelled versions on her Android phone; **Version 1 (commit a3fa696)**
  is the one that works. All 10 sculpture pages are now Version 1's behaviour exactly (model-viewer's own AR button;
  if AR is unavailable on Android: "Open in Chrome" outside Chrome, "Try again" in Chrome), plus Version 5's two CSS
  lines (.ar-fallback z-index 3; .copy style). The Scene Viewer interception / Firefox copy-link code is removed.
  /tara-viewer is not affected by this decision (separate page from the brief).
- Dec 9, 11:30 pm: 10 sculpture pages restyled to the brief's STEP 3 gallery-plate colours/buttons/backgrounds
  (tokens, light-only, 28% stage spotlight, ink AR button with #f7f3ec text and warm shadow, mustard secondary button,
  footer hairline). CSS + theme-color/color-scheme meta only; page content and scripts byte-identical (Version 1 behaviour).
- Dec 9, 11:50 pm: rest of the brief applied to the 10 pages: eyebrow + serif title + 46px hairline header; centred museum
  caption footer (title, medium/size, instructions, single #hint line, mustard asabemamza.com button); error banner; auto-rotate
  (900 ms delay, 14deg/s), interaction prompt auto, FOV 18–55deg; 1.8 cube icon; model-viewer inset:0; Vercel analytics.
  faceFront also calls resetTurntableRotation(0) so auto-rotate can't make AR start side-on. "Lost it?" tip kept under the AR button.
- New capitals QR codes (25x25, black on white, error M) in pipeline/qr_v2; /TARA … /BAKWAI redirect to the lowercase pages.
  Old lowercase QR codes still work.
- Dec 10: removed the test pages /versions/* and /ar-test. The 10 sculpture pages, /tara-viewer, models, gallery and redirects untouched.
