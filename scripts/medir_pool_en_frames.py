#!/usr/bin/env python3

from pathlib import Path
import re
import csv
import argparse
import math

import cv2
import numpy as np

# =========================
# CONFIG
# =========================
FRAMES_ROOT = Path("output")
ANNOTATED_ROOT = Path("output_annotated")
DEBUG_ROOT = Path("output_debug_masks")


USE_ROI = True
ROI = (230, 430, 360, 280)  

BLUR = 5
THRESH_FIXED = 205

MORPH_KERNEL = 7
CLOSE_ITERS = 2
OPEN_ITERS = 1

MIN_AREA_PX = 600


STEP = 1.0
MAX_STEPS = 2000
LINE_HALF_SPAN = 800


MM_PER_PX = None  # ej: 0.05


def parse_time_from_filename(name: str):
    m = re.search(r"_t_([0-9]+(?:\.[0-9]+)?)s", name)
    return float(m.group(1)) if m else None

def clamp_roi(roi, img_w, img_h):
    x, y, w, h = roi
    x = max(0, min(int(x), img_w - 1))
    y = max(0, min(int(y), img_h - 1))
    w = max(1, min(int(w), img_w - x))
    h = max(1, min(int(h), img_h - y))
    return (x, y, w, h)

def get_roi(img_bgr: np.ndarray, roi=None):
    H, W = img_bgr.shape[:2]
    if not USE_ROI:
        return img_bgr, (0, 0), (H, W), (0, 0, W, H)

    r = roi if roi is not None else ROI
    x, y, w, h = clamp_roi(r, W, H)
    return img_bgr[y:y+h, x:x+w].copy(), (x, y), (h, w), (x, y, w, h)

def build_mask_from_roi(roi_bgr: np.ndarray, blur, thresh_fixed, morph_k, close_iters, open_iters):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]

    blur = int(blur)
    if blur > 0:
        if blur % 2 == 0:
            blur += 1
        v = cv2.GaussianBlur(v, (blur, blur), 0)

    _, mask = cv2.threshold(v, int(thresh_fixed), 255, cv2.THRESH_BINARY)

    morph_k = int(morph_k)
    if morph_k < 3:
        morph_k = 3
    if morph_k % 2 == 0:
        morph_k += 1

    mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    if int(close_iters) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, mk, iterations=int(close_iters))
    if int(open_iters) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, mk, iterations=int(open_iters))

    return mask

def pca_axis_from_mask(mask_roi: np.ndarray):
    ys, xs = np.where(mask_roi > 0)
    if len(xs) < 10:
        return None

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    mean = pts.mean(axis=0)
    pts0 = pts - mean

    cov = np.cov(pts0.T)
    eigvals, eigvecs = np.linalg.eigh(cov)

    u = eigvecs[:, np.argmax(eigvals)]
    u = u / (np.linalg.norm(u) + 1e-9)
    v = np.array([-u[1], u[0]], dtype=np.float32)

    return mean, u.astype(np.float32), v.astype(np.float32)

def arc_center_from_brightness(roi_bgr: np.ndarray, mask_roi: np.ndarray):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    vv = hsv[:, :, 2].astype(np.uint8)

    vv2 = vv.copy()
    vv2[mask_roi == 0] = 0

    y, x = np.unravel_index(np.argmax(vv2), vv2.shape)
    if vv2[y, x] == 0:
        return None
    return (int(x), int(y))

def sample_until_exit(mask_roi: np.ndarray, start_xy, direction_uv, step=1.0, max_steps=2000):
    h, w = mask_roi.shape[:2]
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    dx, dy = float(direction_uv[0]), float(direction_uv[1])

    last_inside = (x0, y0)
    for i in range(max_steps):
        x = x0 + dx * step * i
        y = y0 + dy * step * i
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= w or yi >= h:
            break
        if mask_roi[yi, xi] == 0:
            break
        last_inside = (x, y)

    return last_inside

def width_on_perp_line(mask_roi: np.ndarray, center_xy, v, step=1.0, half_span=800, max_steps=2000):
    lim = min(max_steps, half_span)
    p_plus = sample_until_exit(mask_roi, center_xy, v, step=step, max_steps=lim)
    p_minus = sample_until_exit(mask_roi, center_xy, -v, step=step, max_steps=lim)
    w = math.hypot(p_plus[0] - p_minus[0], p_plus[1] - p_minus[1])
    return w, p_minus, p_plus

def length_forward(mask_roi: np.ndarray, center_xy, u, step=1.0, max_steps=2000):
    p1 = sample_until_exit(mask_roi, center_xy, u, step=step, max_steps=max_steps)
    p2 = sample_until_exit(mask_roi, center_xy, -u, step=step, max_steps=max_steps)

    L1 = math.hypot(p1[0] - center_xy[0], p1[1] - center_xy[1])
    L2 = math.hypot(p2[0] - center_xy[0], p2[1] - center_xy[1])

    if L2 > L1:
        return L2, p2, -u
    return L1, p1, u

# =========================
# MEASURE
# =========================
def measure_LW(img_bgr: np.ndarray, roi=None, blur=BLUR, thresh=THRESH_FIXED, morph=MORPH_KERNEL):
    H, W = img_bgr.shape[:2]
    roi_bgr, (ox, oy), (rh, rw), used_roi = get_roi(img_bgr, roi)
    if roi_bgr.size == 0:
        return None

    mask_roi = build_mask_from_roi(roi_bgr, blur, thresh, morph, CLOSE_ITERS, OPEN_ITERS)

    if cv2.countNonZero(mask_roi) < MIN_AREA_PX:
        return None

    pca = pca_axis_from_mask(mask_roi)
    if pca is None:
        return None
    _mean, u, v = pca

    arc_c = arc_center_from_brightness(roi_bgr, mask_roi)
    if arc_c is None:
        return None

    L_px, tip_xy, _u_used = length_forward(mask_roi, arc_c, u, step=STEP, max_steps=MAX_STEPS)
    W_px, w_p1, w_p2 = width_on_perp_line(mask_roi, arc_c, v, step=STEP, half_span=LINE_HALF_SPAN, max_steps=MAX_STEPS)

    arc_full = (arc_c[0] + ox, arc_c[1] + oy)
    tip_full = (int(round(tip_xy[0] + ox)), int(round(tip_xy[1] + oy)))
    w1_full = (int(round(w_p1[0] + ox)), int(round(w_p1[1] + oy)))
    w2_full = (int(round(w_p2[0] + ox)), int(round(w_p2[1] + oy)))

    mask_full = np.zeros((H, W), dtype=np.uint8)
    x, y, w, h = used_roi
    mask_full[y:y+h, x:x+w] = mask_roi

    return {
        "L_px": float(L_px),
        "W_px": float(W_px),
        "arc": arc_full,
        "tip": tip_full,
        "w1": w1_full,
        "w2": w2_full,
        "mask_full": mask_full,
        "roi": used_roi,
    }

# =========================
# ANNOTATE
# =========================
def annotate(img_bgr, t, meas):
    H, W = img_bgr.shape[:2]

    if t is not None:
        cv2.putText(img_bgr, f"t={t:.3f}s", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if meas is None:
        cv2.putText(img_bgr, "POOL NOT FOUND", (15, H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return img_bgr, None

    arc = meas["arc"]
    tip = meas["tip"]
    w1 = meas["w1"]
    w2 = meas["w2"]
    L_px = meas["L_px"]
    W_px = meas["W_px"]

    cv2.circle(img_bgr, arc, 5, (0, 0, 255), -1)
    cv2.putText(img_bgr, "arc", (arc[0] + 8, arc[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.arrowedLine(img_bgr, arc, tip, (255, 255, 255), 2, tipLength=0.03)
    midL = ((arc[0] + tip[0]) // 2, (arc[1] + tip[1]) // 2)
    cv2.putText(img_bgr, "L", (midL[0] + 8, midL[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.arrowedLine(img_bgr, w1, w2, (255, 255, 255), 2, tipLength=0.03)
    cv2.arrowedLine(img_bgr, w2, w1, (255, 255, 255), 2, tipLength=0.03)
    midW = ((w1[0] + w2[0]) // 2, (w1[1] + w2[1]) // 2)
    cv2.putText(img_bgr, "W", (midW[0] + 8, midW[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if MM_PER_PX is not None:
        L = L_px * MM_PER_PX
        Wv = W_px * MM_PER_PX
        text = f"L={L:.2f} mm   W={Wv:.2f} mm"
        vals = ("mm", L, Wv)
    else:
        text = f"L={L_px:.1f} px   W={W_px:.1f} px"
        vals = ("px", L_px, W_px)

    cv2.putText(img_bgr, text, (15, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    return img_bgr, vals

# =========================
# CALIBRATION
# =========================
def calibrate_on_image(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print(f"No pude leer la imagen: {image_path}")
        return
    H, W = img.shape[:2]

    cv2.namedWindow("frame", cv2.WINDOW_NORMAL)
    cv2.namedWindow("mask", cv2.WINDOW_NORMAL)

    def nothing(_): pass

    cv2.createTrackbar("ROI_x", "frame", ROI[0], W-1, nothing)
    cv2.createTrackbar("ROI_y", "frame", ROI[1], H-1, nothing)
    cv2.createTrackbar("ROI_w", "frame", ROI[2], W,   nothing)
    cv2.createTrackbar("ROI_h", "frame", ROI[3], H,   nothing)

    cv2.createTrackbar("THRESH", "mask", THRESH_FIXED, 255, nothing)
    cv2.createTrackbar("BLUR(odd)", "mask", BLUR, 15, nothing)
    cv2.createTrackbar("MORPH(odd)", "mask", MORPH_KERNEL, 31, nothing)

    print("\nTeclas: [q] salir, [p] imprimir parámetros actuales\n")

    while True:
        rx = cv2.getTrackbarPos("ROI_x", "frame")
        ry = cv2.getTrackbarPos("ROI_y", "frame")
        rw_ = cv2.getTrackbarPos("ROI_w", "frame")
        rh_ = cv2.getTrackbarPos("ROI_h", "frame")
        roi = clamp_roi((rx, ry, rw_, rh_), W, H)

        thr = cv2.getTrackbarPos("THRESH", "mask")
        blur = cv2.getTrackbarPos("BLUR(odd)", "mask")
        morph = cv2.getTrackbarPos("MORPH(odd)", "mask")

        if blur % 2 == 0:
            blur = max(0, blur - 1)
        if blur < 3:
            blur = 0
        if morph % 2 == 0:
            morph = max(3, morph - 1)
        morph = max(3, morph)

        meas = measure_LW(img, roi=roi, blur=blur, thresh=thr, morph=morph)

        frame_show = img.copy()
        t = parse_time_from_filename(Path(image_path).name)
        frame_show, _ = annotate(frame_show, t, meas)

        x, y, w0, h0 = roi
        cv2.rectangle(frame_show, (x, y), (x+w0, y+h0), (255, 255, 0), 2)

        roi_bgr, (_ox, _oy), (_rh, _rw), _used = get_roi(img, roi)
        mask_roi = build_mask_from_roi(roi_bgr, blur, thr, morph, CLOSE_ITERS, OPEN_ITERS)
        mask_show = np.zeros((H, W), dtype=np.uint8)
        mask_show[y:y+h0, x:x+w0] = mask_roi

        cv2.imshow("frame", frame_show)
        cv2.imshow("mask", mask_show)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            print("\n=== Parámetros (pega en CONFIG) ===")
            print("USE_ROI = True")
            print(f"ROI = ({roi[0]}, {roi[1]}, {roi[2]}, {roi[3]})")
            print(f"THRESH_FIXED = {thr}")
            print(f"BLUR = {blur}")
            print(f"MORPH_KERNEL = {morph}")
            print("==================================\n")

    cv2.destroyAllWindows()

# =========================
# BATCH
# =========================
def run_batch():
    if not FRAMES_ROOT.exists():
        print(f"No existe {FRAMES_ROOT}/")
        return

    ANNOTATED_ROOT.mkdir(exist_ok=True)
    DEBUG_ROOT.mkdir(exist_ok=True)

    exp_folders = [p for p in FRAMES_ROOT.iterdir() if p.is_dir()]
    if not exp_folders:
        print(f"No encontré subcarpetas dentro de {FRAMES_ROOT}/")
        return

    for exp_dir in sorted(exp_folders):
        exp_name = exp_dir.name
        frames = sorted(exp_dir.glob("*.png"))
        if not frames:
            print(f"{exp_name}: no PNGs")
            continue

        out_dir = ANNOTATED_ROOT / exp_name
        dbg_dir = DEBUG_ROOT / exp_name
        out_dir.mkdir(exist_ok=True)
        dbg_dir.mkdir(exist_ok=True)

        csv_path = out_dir / "medidas_pool.csv"

        if MM_PER_PX is not None:
            header = ["frame", "time_s", "L_mm", "W_mm", "found"]
        else:
            header = ["frame", "time_s", "L_px", "W_px", "found"]

        print(f"\n=== {exp_name}: {len(frames)} frames ===")

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for fp in frames:
                img = cv2.imread(str(fp))
                if img is None:
                    continue

                t = parse_time_from_filename(fp.name)
                meas = measure_LW(img)

                if meas is not None:
                    cv2.imwrite(str(dbg_dir / fp.name), meas["mask_full"])

                annotated = img.copy()
                annotated, vals = annotate(annotated, t, meas)
                cv2.imwrite(str(out_dir / fp.name), annotated)

                if vals is None:
                    writer.writerow([fp.name, t, "", "", 0])
                else:
                    unit, Lv, Wv = vals
                    writer.writerow([fp.name, t, f"{Lv:.6f}", f"{Wv:.6f}", 1])

        print(f"Anotadas: {out_dir}/")
        print(f"CSV: {csv_path}")
        print(f" Debug masks: {dbg_dir}/")

    print("\nTerminé batch.")

# =========================
# ENTRY
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", type=str, default=None,
                        help="Ruta a un frame PNG para calibrar ROI/THRESH")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_on_image(args.calibrate)
    else:
        run_batch()

if __name__ == "__main__":
    main()
