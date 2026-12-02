# 2026-12-01 — Each LiDAR scan matched only to its own image (per-view front end)

**Question:** in a multi-view scene (3 RGB images + 3 LiDAR scans), the backend matched *every* scan to the reference
image's masks and ignored the other two images. Asked by the user: keep each scan paired with the image taken with
it, segment each image, have GPT pick the masks per view, and fuse in 3D.

**Setup**
- Backend: `lidar_backend/bay_cube.View` = scan + (camera, masks in that image) or scan alone. Step 1 fits one
  vertical RANSAC plane to the beam points of all views; step 2 estimates every edge per view (that view's scan,
  masks, camera and sensor) and keeps the median over the views that show it; a view whose estimate fails is skipped
  for that edge. Scans without an image (sweep scans, older teleop keyframes) only feed the occupancy grid.
  `check_clearance(views, cargo)`; `one_image_views(scans, K, T, query)` for the single-image callers.
- Front end (`vlm_frontend/main.py`): SAM 3 + GPT per image (`pick_bay`); non-reference views get an extra prompt
  line and a schema that allows null uprights (the bay may not be in that view); all-null → the view only adds its scan.
- Check that nothing else moved: single-image results bit-identical to before on 36 cases (4 scenes, true masks,
  incl. missing-bound variants and error cases); `load_scans` with pose noise + ICP identical; each view's camera pose
  verified (97.6–98.0 % of its visible LiDAR points land on a pixel of their own object in its own image).

**Results**
- End to end, `firecode_rack_views_test/scene_000` bay 40 (run `results/2026-12-01_211552_vlm_frontend_bay40`):
  - SAM 3 ("perforated steel post") found **no uprights in either ±25° side view**; GPT answered null uprights there
    and picked the upper beam + floor. So the side views add beams / floor only; the left / right edges still come
    from the reference view alone.
  - View 3's upper-beam pick (B11) was the neighbouring bay's beam (x +2.03..+3.10 m, opening −1.71..+1.94 m): the
    backend rejected it ("does not span the opening") and used the other two views.
  - Ref only vs all views (same saved picks): beam points for the plane 411 → 785; edge errors (in) L +0.19 / R −0.12 /
    B +0.03 / T −1.11 → T −1.03; the question's verdict (48x42x34 in, fits, slack +4.6) "yes" in both. n = 1 bay.
- Sweep datasets, true masks (`results/2026-12-01_211745_fit_eval_truth_sweep_paired` vs
  `results/2026-12-01_205639_fit_eval_truth_sweep_vis`, 57 questions), `sweep:3d`: the cube now equals the
  single-scan cube (sweep scans have no image). correct / wrong / unsure 28 / 2 / 27 → **22 / 1 / 34**. Left-edge
  error mean +0.38 → −0.27 in, max |.| 0.96 → 1.25 in. 13 verdicts changed, all on questions with 0.5–1.0 in slack:
  10 sure answers became unsure (wider single-scan cube), 1 new wrong "no" (`hard_sweep` scene_004 bay88, fits by
  1.0 in), 2 earlier wrong answers gone.

**Interpretation**
- Pairing removes the hidden-point problem by construction, but image-less sweep scans no longer help the geometry;
  on these sweeps that cost more sure answers than it saved. The sweep's extra viewpoints did carry useful edge
  information (they narrowed a single-scan cube that is too wide on the left), mixed with the hidden-point error
  (`log/2026-12-01_visibility_ablation.md`).
- Multi-view can only improve the upright edges if the side images get upright masks: SAM 3's prompt, tuned on
  frontal views, fails at ±25°.

**Next**
- Full multi-view evaluation on `firecode_rack_views_test` (50 scenes, 323 questions): ~3 GPT calls per bay; needs
  a go-ahead (API cost). Per-view truth masks (`prompt_sweep.scene_truth` / `reliability_sweep.true_bounds` read the
  top-level camera only) would give a free geometry-only comparison first.
- Upright prompt for oblique views (prompt_sweep on the side views).
- Option: capture an image at each sweep stop, so sweep scans become paired views.
