"""LiDAR views for a VLM: a camera-aligned LiDAR depth map and top-down (BEV) views of the shelves in question.

usage (plain python: numpy, PIL, matplotlib; no Isaac):
  python3 make_lidar_views.py ../isaac_sim_scenes/firecode_rack_scenes_tight_oblique55 [--dmin 0.5] [--dmax 10]
      [--bev full|shelf]

Per scene (scene_XXX/ with rgb.png, lidar.npy, scene.json, questions.json from sim_firecode_racks.py) writes:
  lidar_depth.png  LiDAR points in the camera's image plane (pixel-aligned with rgb.png, 1280 x 960), coloured by
                   depth (distance along the optical axis, turbo, clipped to [dmin, dmax] m), each point dilated to
                   3 x 3 px (nearest point wins), black = no return; a metric colorbar (m) on the right border.
  bev.png          (--bev full, the default) the whole LiDAR scan, unprocessed (no height band, no cropping: every
                   return, floor, walls and ceiling included), seen from straight above in the robot frame (origin =
                   camera on the floor, forward up, right to the right), coloured by height z (m) over the scan's full
                   z range, higher points drawn on top; 1 m grid, ticks every 5 m; camera field-of-view wedge.
  bev_bay<NN>.png  (--bev shelf) one per bay asked about in questions.json: the LiDAR points between that bay's support surface
                   (+3 cm, so the deck / floor is left out) and the bottom of the beam above, seen from straight
                   above in the robot frame (origin = camera on the floor, forward up, right to the right), coloured
                   by height z (m); 1 m grid with metre ticks; the camera's 90 deg field of view drawn as a wedge.
  lidar_views.json the files, the frames and the scale notes to put in a prompt.
Nothing in the images marks ground truth (no load outlines, gaps or answers).
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--dmin", type=float, default=0.5)
ap.add_argument("--dmax", type=float, default=10.0)
ap.add_argument("--bev", choices=["full", "shelf"], default="full",
                help="full: one unprocessed top-down view of the whole scan; shelf: one per asked bay, height-banded")
a = ap.parse_args()

CMAP = matplotlib.colormaps["turbo"]
FONT = font_manager.findfont("DejaVu Sans")
BEV_RIGHT, BEV_FWD = (-4.0, 4.0), (-1.0, 7.0)                         # metres, robot frame
Z_FLOOR_SKIP = 0.03                                                  # leave out the support surface itself


def lidar_world(d, s):
    p = np.load(d / "lidar.npy").astype(np.float64)
    T = np.array(s["lidar"]["T_world_lidar"])
    return p @ T[:3, :3].T + T[:3, 3]


def depth_image(pw, s):
    K, Twc = np.array(s["camera"]["K"]), np.array(s["camera"]["T_world_cam"])
    W, H = s["camera"]["width"], s["camera"]["height"]
    pc = (pw - Twc[:3, 3]) @ Twc[:3, :3]                             # world -> camera (OpenCV)
    pc = pc[pc[:, 2] > 0.05]
    u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
    v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
    z = pc[:, 2]
    zbuf = np.full(H * W, np.inf)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    for du in (-1, 0, 1):                                            # 3 x 3 dilation, nearest point wins
        for dv in (-1, 0, 1):
            x, y = ui + du, vi + dv
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            np.minimum.at(zbuf, y[ok] * W + x[ok], z[ok])
    zbuf = zbuf.reshape(H, W)
    hit = np.isfinite(zbuf)
    t = np.clip((zbuf - a.dmin) / (a.dmax - a.dmin), 0, 1)
    img = np.zeros((H, W, 3), np.uint8)
    img[hit] = (CMAP(t[hit])[:, :3] * 255).astype(np.uint8)

    # colorbar on the right border
    BW = 190
    canvas = Image.new("RGB", (W + BW, H), (255, 255, 255))
    canvas.paste(Image.fromarray(img), (0, 0))
    dr = ImageDraw.Draw(canvas)
    f, fs = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 18)
    top, bot, x0 = 70, H - 40, W + 20
    for yy in range(top, bot + 1):                                   # dmax at the top, dmin at the bottom
        c = CMAP(1 - (yy - top) / (bot - top))
        dr.line([(x0, yy), (x0 + 36, yy)], fill=tuple(int(255 * k) for k in c[:3]))
    dr.rectangle([x0, top, x0 + 36, bot], outline=(0, 0, 0))
    ticks = [a.dmin] + [float(k) for k in range(1, int(a.dmax) + 1)]
    for d_ in ticks:
        yy = bot - (d_ - a.dmin) / (a.dmax - a.dmin) * (bot - top)
        dr.line([(x0 + 36, yy), (x0 + 46, yy)], fill=(0, 0, 0), width=2)
        dr.text((x0 + 52, yy - 11), f"{d_:g} m", fill=(0, 0, 0), font=f)
    dr.text((W + 10, 12), "LiDAR depth", fill=(0, 0, 0), font=f)
    dr.text((W + 10, 38), "m, along view axis", fill=(0, 0, 0), font=fs)
    return canvas, int(hit.sum()), pc, u, v, z


def bev(pw, s, lv, out):
    Twc = np.array(s["camera"]["T_world_cam"])
    c = Twc[:3, 3]
    fwd = Twc[:3, 2].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)  # camera heading on the floor
    right = np.array([fwd[1], -fwd[0], 0.0])
    z0, z1 = lv["support_z"] + Z_FLOOR_SKIP, lv["beam_above_bottom_z"]
    sel = (pw[:, 2] >= z0) & (pw[:, 2] <= z1)
    q = pw[sel]
    xr, xf = (q[:, :2] - c[:2]) @ right[:2], (q[:, :2] - c[:2]) @ fwd[:2]
    keep = (xr >= BEV_RIGHT[0]) & (xr <= BEV_RIGHT[1]) & (xf >= BEV_FWD[0]) & (xf <= BEV_FWD[1])
    order = np.argsort(q[keep, 2])                                   # higher points drawn on top
    fig, ax = plt.subplots(figsize=(10, 10), dpi=120)
    sc = ax.scatter(xr[keep][order], xf[keep][order], c=q[keep, 2][order], cmap="turbo", vmin=z0, vmax=z1,
                    s=3, linewidths=0)
    half = np.radians(s["camera"]["hfov_deg"] / 2)
    L = 12.0
    ax.fill([0, L * np.sin(-half), L * np.sin(half)], [0, L * np.cos(half), L * np.cos(half)],
            color="0.5", alpha=0.10, zorder=0)
    for sgn in (-1, 1):
        ax.plot([0, L * np.sin(sgn * half)], [0, L * np.cos(half)], "k--", lw=1)
    ax.plot([0], [0], marker=(3, 0, 0), ms=16, color="k")
    ax.annotate("camera", (0, 0), (0.15, -0.45), fontsize=11)
    ax.set_xlim(*BEV_RIGHT); ax.set_ylim(*BEV_FWD); ax.set_aspect("equal")
    ax.set_xticks(np.arange(BEV_RIGHT[0], BEV_RIGHT[1] + 0.1, 1)); ax.set_yticks(np.arange(BEV_FWD[0], BEV_FWD[1] + 0.1, 1))
    ax.grid(True, color="0.6", lw=0.7)
    ax.set_xlabel("to the robot's right (m)"); ax.set_ylabel("forward from the camera (m)")
    ax.set_title(f"Bay {lv['number']}: LiDAR top-down view, points from {z0:.2f} m to {z1:.2f} m above the floor\n"
                 f"(the bay's support surface to the beam above), coloured by height")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03); cb.set_label("height above the floor (m)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return int(keep.sum()), (round(z0, 3), round(z1, 3))


def bev_full(pw, s, out):
    Twc = np.array(s["camera"]["T_world_cam"])
    c = Twc[:3, 3]
    fwd = Twc[:3, 2].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
    right = np.array([fwd[1], -fwd[0], 0.0])
    xr, xf = (pw[:, :2] - c[:2]) @ right[:2], (pw[:, :2] - c[:2]) @ fwd[:2]
    xlim = (np.floor(xr.min()) - 1, np.ceil(xr.max()) + 1); ylim = (np.floor(xf.min()) - 1, np.ceil(xf.max()) + 1)
    z = pw[:, 2]; order = np.argsort(z)                              # higher points drawn on top (what is seen from above)
    span = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
    fig, ax = plt.subplots(figsize=(16 * (xlim[1] - xlim[0]) / span + 2.2, 16 * (ylim[1] - ylim[0]) / span + 1.2), dpi=125)
    sc = ax.scatter(xr[order], xf[order], c=z[order], cmap="turbo", vmin=float(z.min()), vmax=float(z.max()),
                    s=1.0, linewidths=0)
    half = np.radians(s["camera"]["hfov_deg"] / 2); L = 4 * span
    ax.fill([0, L * np.sin(-half), L * np.sin(half)], [0, L * np.cos(half), L * np.cos(half)], color="0.5", alpha=0.08, zorder=0)
    for sgn in (-1, 1):
        ax.plot([0, L * np.sin(sgn * half)], [0, L * np.cos(half)], "k--", lw=1)
    ax.plot([0], [0], marker=(3, 0, 0), ms=14, color="k")
    ax.annotate("camera", (0, 0), (0.3, -0.9), fontsize=11)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.set_xticks(np.arange(5 * np.ceil(xlim[0] / 5), xlim[1] + 0.1, 5)); ax.set_yticks(np.arange(5 * np.ceil(ylim[0] / 5), ylim[1] + 0.1, 5))
    ax.set_xticks(np.arange(xlim[0], xlim[1] + 0.1, 1), minor=True); ax.set_yticks(np.arange(ylim[0], ylim[1] + 0.1, 1), minor=True)
    ax.grid(True, which="both", color="0.75", lw=0.5); ax.grid(True, which="major", color="0.45", lw=0.8)
    ax.set_xlabel("to the robot's right (m)"); ax.set_ylabel("forward from the camera (m)")
    ax.set_title("Full LiDAR scan, top-down view (all returns), coloured by height above the floor")
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02); cb.set_label("height above the floor (m)")
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    return dict(right_m=[float(xlim[0]), float(xlim[1])], forward_m=[float(ylim[0]), float(ylim[1])],
                z_m=[round(float(z.min()), 2), round(float(z.max()), 2)])


ds = Path(a.dataset)
for d in sorted(ds.glob("scene_*")):
    s = json.loads((d / "scene.json").read_text())
    qs = json.loads((d / "questions.json").read_text())
    pw = lidar_world(d, s)
    img, nhit, pc, u, v, z = depth_image(pw, s)
    img.save(d / "lidar_depth.png")
    # check: projected LiDAR depth vs the rendered depth map at the same pixels (unoccluded points agree)
    dm = np.load(d / "depth.npy")
    W, H = s["camera"]["width"], s["camera"]["height"]
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    err = np.abs(dm[v[ok].astype(int), u[ok].astype(int)] - z[ok])
    hfov = s["camera"]["hfov_deg"]
    K = np.array(s["camera"]["K"])
    vfov = float(np.degrees(2 * np.arctan(H / 2 / K[1, 1])))
    info = {"lidar_depth": {"file": "lidar_depth.png", "pixels_with_return": nhit,
                            "median_abs_diff_to_render_depth_m": round(float(np.median(err)), 4),
                            "note": f"LiDAR depth projected into the camera image (pixel-aligned with rgb.png). "
                                    f"Horizontal FOV = {hfov:.0f} deg, vertical FOV = {vfov:.1f} deg. Depth = distance "
                                    f"along the camera's viewing axis; the colorbar maps {a.dmin:g} m (dark blue) to "
                                    f"{a.dmax:g} m (dark red), turbo colormap; black = no LiDAR return."},
            "bev": []}
    if a.bev == "full":
        ext = bev_full(pw, s, d / "bev.png")
        info["bev_full"] = {"file": "bev.png", "points": int(len(pw)), **ext,
                            "note": f"Top-down view of the full, unprocessed LiDAR scan (every return: floor, racks, "
                                    f"walls, ceiling), coloured by height above the floor from {max(ext['z_m'][0], 0.0):.1f} m to "
                                    f"{ext['z_m'][1]:.1f} m; where points overlap, the highest is shown. Robot frame: the "
                                    f"camera is at (0, 0) looking up the page; x = to the robot's right, y = forward, in "
                                    f"metres; thin grid lines every 1 m, labelled ticks every 5 m; dashed lines = the "
                                    f"camera's {hfov:.0f} deg horizontal field of view."}
        del info["bev"]
        (d / "lidar_views.json").write_text(json.dumps(info, indent=1))
        print(f"{d.name}: depth px {nhit}, median |lidar - render| {np.median(err):.3f} m, full BEV {ext}")
        continue
    bays = {}
    for q in qs:
        bays.setdefault(q["bay_number"], q["level"])
    lv_by_num = {lv["number"]: lv for lv in s["bays"][s["target_bay"]]["levels"]}
    for num in bays:
        lv = lv_by_num[num]
        n, band = bev(pw, s, lv, d / f"bev_bay{num}.png")
        info["bev"].append({"file": f"bev_bay{num}.png", "bay": num, "points": n, "z_band_m": band,
                            "note": f"Top-down view of the LiDAR points between {band[0]:.2f} m and {band[1]:.2f} m "
                                    f"above the floor (bay {num}'s support surface to the beam above), coloured by "
                                    f"height. Robot frame: the camera is at (0, 0) looking up the page; x = to the "
                                    f"robot's right, y = forward, in metres; grid lines every 1 m; dashed lines = the "
                                    f"camera's {hfov:.0f} deg horizontal field of view."})
    (d / "lidar_views.json").write_text(json.dumps(info, indent=1))
    print(f"{d.name}: depth px {nhit}, median |lidar - render| {np.median(err):.3f} m, "
          f"BEV {[(b['bay'], b['points']) for b in info['bev']]}")
