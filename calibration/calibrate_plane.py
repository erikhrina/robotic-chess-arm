# calibrate_plane.py — always recalibrate corners + plane, save to ../calibration, apply camera JSON, overlay == RGB size
import os, json
import numpy as np
import cv2
import pyrealsense2 as rs

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "calibration"))
CONFIG_JSON = os.path.normpath(os.path.join(BASE_DIR, "..", "config", "camera_settings.json"))
CORNERS_OUT = os.path.join(CALIB_DIR, "board_corners.json")
PLANE_OUT   = os.path.join(CALIB_DIR, "board_plane.json")
os.makedirs(CALIB_DIR, exist_ok=True)

# ---------- Streams (same size so overlay matches RGB) ----------
W, H, FPS = 1280, 720, 30          # RGB & Depth same res → depth aligned to RGB has identical size

# ---------- Warped preview size (for confirmation only) ----------
BOARD_PX = 800
DST = np.array([
    [0,           BOARD_PX-1],   # a1 (bottom-left)
    [BOARD_PX-1,  BOARD_PX-1],   # h1 (bottom-right)
    [BOARD_PX-1,  0],            # h8 (top-right)
    [0,           0],            # a8 (top-left)
], dtype=np.float32)

def apply_device_json(device, path):
    if os.path.exists(path):
        with open(path, "r") as f:
            js = f.read()
        try:
            rs.serializable_device(device).load_json(js)
            print(f"[info] Loaded camera settings from {path}")
        except Exception as e:
            print(f"[warn] Could not load {path}: {e}")
    else:
        print(f"[warn] Settings file not found: {path}")

def draw_valid_overlay_rgb(rgb, depth_m):
    """
    Paint valid depth in green, invalid in red, at EXACTLY the RGB size.
    """
    assert depth_m.shape[:2] == rgb.shape[:2], "Depth/RGB size mismatch; alignment failed."
    valid = (np.isfinite(depth_m) & (depth_m > 0)).astype(np.uint8) * 255
    # green for valid, red for invalid
    green = cv2.applyColorMap(valid, cv2.COLORMAP_SUMMER)
    red   = cv2.applyColorMap(255 - valid, cv2.COLORMAP_AUTUMN)
    mix = cv2.addWeighted(rgb, 0.6, green, 0.25, 0)
    mix = cv2.addWeighted(mix, 1.0, red,   0.25, 0)
    pct = 100.0 * valid.mean() / 255.0
    cv2.putText(mix, f"Valid depth: {pct:.1f}%", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    return mix

def sample_depth_robust(zm, x, y, grow_to=20):
    """
    Robust depth sampler at (x,y) in *warped* depth (meters).
    1) Growing-window median.
    2) If empty, nearest-valid via distance transform.
    """
    h, w = zm.shape
    for r in range(2, grow_to+1, 2):
        x0, x1 = max(0, x-r), min(w-1, x+r)
        y0, y1 = max(0, y-r), min(h-1, y+r)
        patch = zm[y0:y1+1, x0:x1+1]
        vals = patch[np.isfinite(patch) & (patch > 0)]
        if vals.size >= 10:
            return float(np.median(vals))
    valid = (np.isfinite(zm) & (zm > 0)).astype(np.uint8)
    if valid.sum() == 0:
        return float("nan")
    inv = 1 - valid
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    xi, yi = int(np.clip(x, 0, w-1)), int(np.clip(y, 0, h-1))
    lbl = labels[yi, xi]
    ys, xs = np.where(labels == lbl)
    if xs.size:
        z = zm[ys[0], xs[0]]
        return float(z) if np.isfinite(z) and z > 0 else float("nan")
    return float("nan")

def plane_from_3pts(p1, p2, p3):
    """
    p* = (x, y, z) in warped coords; z in meters. Return a,b,c so z = a*x + b*y + c.
    """
    P = np.array([[p1[0], p1[1], 1.0],
                  [p2[0], p2[1], 1.0],
                  [p3[0], p3[1], 1.0]], dtype=np.float64)
    z = np.array([p1[2], p2[2], p3[2]], dtype=np.float64)
    a, b, c = np.linalg.solve(P, z)
    return float(a), float(b), float(c)

def main():
    # ---- Start pipeline once, after pushing device JSON ----
    pipe = rs.pipeline()
    cfg  = rs.config()
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    profile = pipe.start(cfg)

    # Apply advanced settings and restart so they take effect cleanly
    apply_device_json(profile.get_device(), CONFIG_JSON)
    pipe.stop()
    profile = pipe.start(cfg)

    align = rs.align(rs.stream.color)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    print(f"[info] depth_scale = {depth_scale:.8f} m/unit")

    # Filters that DO NOT change size (keep aligned depth == RGB size)
    spat  = rs.spatial_filter();  spat.set_option(rs.option.filter_magnitude, 2)
    spat.set_option(rs.option.filter_smooth_alpha, 0.5)
    spat.set_option(rs.option.filter_smooth_delta, 20)
    temp  = rs.temporal_filter(); temp.set_option(rs.option.filter_smooth_alpha, 0.6)
    temp.set_option(rs.option.filter_smooth_delta, 40)
    # (No decimation, no hole-filling; we want true validity)

    # ========== STEP 1: ALWAYS re-calibrate 4 corners ==========
    clicks4 = []

    def on_mouse4(event, x, y, flags, param):
        nonlocal clicks4
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks4.append([float(x), float(y)])
            print(f"Corner clicked: {x},{y}")

    print("\n=== Corner calibration ===")
    print("Click the 4 corners in order: a1  →  h1  →  h8  →  a8")
    cv2.namedWindow("Corner Calibration")
    cv2.setMouseCallback("Corner Calibration", on_mouse4)

    Hwarp = None
    while True:
        frames = pipe.wait_for_frames()
        frames = align.process(frames)
        d = frames.get_depth_frame()
        c = frames.get_color_frame()
        if not d or not c:
            if cv2.waitKey(1) == 27: break
            continue

        # filter without changing size
        d = spat.process(d); d = temp.process(d)

        color = np.asanyarray(c.get_data())
        depth = np.asanyarray(d.get_data()).astype(np.float32) * depth_scale

        disp = draw_valid_overlay_rgb(color.copy(), depth)
        cv2.putText(disp, "Click: a1, h1, h8, a8   |   ENTER: preview   |   R: reset",
                    (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        for p in clicks4:
            cv2.circle(disp, tuple(map(int, p)), 6, (0,0,255), -1)
        cv2.imshow("Corner Calibration", disp)

        k = cv2.waitKey(10) & 0xFF
        if k == ord('r'):
            clicks4 = []
        elif k in (13, 10):  # ENTER: preview warp if 4 clicks present
            if len(clicks4) == 4:
                corners = np.array(clicks4, dtype=np.float32)
                Hwarp = cv2.getPerspectiveTransform(corners, DST)
                preview_rgb  = cv2.warpPerspective(color, Hwarp, (BOARD_PX, BOARD_PX))
                preview_depth = cv2.warpPerspective(depth, Hwarp, (BOARD_PX, BOARD_PX), flags=cv2.INTER_NEAREST)
                prev = draw_valid_overlay_rgb(preview_rgb.copy(), preview_depth)
                cv2.imshow("Warp Preview", prev)
                cv2.putText(prev, "Looks right? Y=save, N=retry", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                k2 = cv2.waitKey(0) & 0xFF
                cv2.destroyWindow("Warp Preview")
                if k2 in (ord('y'), ord('Y')):
                    with open(CORNERS_OUT, "w") as f:
                        json.dump(corners.tolist(), f, indent=2)
                    print(f"[ok] Corners saved to {CORNERS_OUT}")
                    break
                else:
                    clicks4 = []
                    Hwarp = None

    cv2.destroyWindow("Corner Calibration")
    if Hwarp is None:
        print("[err] Corner calibration aborted.")
        pipe.stop(); cv2.destroyAllWindows(); return

    # ========== STEP 2: ALWAYS re-calibrate plane (3 empty clicks) ==========
    # print("\n=== Plane calibration ===")
    # print("Click 3 EMPTY squares (green areas) on the warped board to define the plane.")
    # clicks3 = []

    # def on_mouse3(event, x, y, flags, param):
    #     nonlocal clicks3
    #     if event == cv2.EVENT_LBUTTONDOWN:
    #         clicks3.append((int(x), int(y)))
    #         print(f"Plane point: {x},{y}")

    # cv2.namedWindow("Plane Calibration (Warped)")
    # cv2.setMouseCallback("Plane Calibration (Warped)", on_mouse3)

    # while True:
    #     frames = pipe.wait_for_frames()
    #     frames = align.process(frames)
    #     d = frames.get_depth_frame()
    #     c = frames.get_color_frame()
    #     if not d or not c:
    #         if cv2.waitKey(1) == 27: break
    #         continue

    #     d = spat.process(d); d = temp.process(d)

    #     color = np.asanyarray(c.get_data())
    #     depth = np.asanyarray(d.get_data()).astype(np.float32) * depth_scale

    #     board_rgb   = cv2.warpPerspective(color, Hwarp, (BOARD_PX, BOARD_PX))
    #     board_depth = cv2.warpPerspective(depth, Hwarp, (BOARD_PX, BOARD_PX), flags=cv2.INTER_NEAREST)

    #     disp = draw_valid_overlay_rgb(board_rgb.copy(), board_depth)
    #     cv2.putText(disp, "Click 3 EMPTY (green) spots | R: reset", (10, 28),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    #     for p in clicks3:
    #         cv2.circle(disp, p, 6, (0,0,255), -1)
    #     cv2.imshow("Plane Calibration (Warped)", disp)

    #     k = cv2.waitKey(10) & 0xFF
    #     if k == ord('r'):
    #         clicks3 = []
    #     if len(clicks3) >= 3:
    #         # sample robust depths at the 3 points
    #         zvals = []
    #         for (cx, cy) in clicks3[:3]:
    #             z = sample_depth_robust(board_depth, cx, cy, grow_to=24)
    #             zvals.append(z)
    #         print("Sampled depths (m):", zvals)
    #         if np.all(np.isfinite(zvals)) and np.all(np.array(zvals) > 0):
    #             a, b, c0 = plane_from_3pts(
    #                 (clicks3[0][0], clicks3[0][1], zvals[0]),
    #                 (clicks3[1][0], clicks3[1][1], zvals[1]),
    #                 (clicks3[2][0], clicks3[2][1], zvals[2]),
    #             )
    #             with open(PLANE_OUT, "w") as f:
    #                 json.dump({"a": float(a), "b": float(b), "c": float(c0)}, f, indent=2)
    #             print(f"[ok] Plane saved to {PLANE_OUT}: a={a:.6e}, b={b:.6e}, c={c0:.6f}")

    #             # Quick visual: median |height|
    #             yy, xx = np.mgrid[0:BOARD_PX, 0:BOARD_PX]
    #             plane = a*xx + b*yy + c0
    #             height_mm = 1000.0 * (plane - board_depth)
    #             ok = np.isfinite(height_mm)
    #             txt = f"Median |height| on empty ≈ {np.median(np.abs(height_mm[ok])):.1f} mm"
    #             out = board_rgb.copy()
    #             cv2.putText(out, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    #             cv2.imshow("Plane Calibration (Warped)", out)
    #             cv2.waitKey(1200)
    #             break
    #         else:
    #             print("[warn] One or more clicks had invalid depth. Click greener areas.")
    #             clicks3 = []

    cv2.destroyAllWindows()
    pipe.stop()
    print("\n[done] Calibration complete.")

if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "windows")  # quiet some Qt noise on Win
    main()
