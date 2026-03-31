#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import cv2

# =========================
# CONFIG
# =========================
FRAMES_ROOT = Path("output")    
OUT_ROOT = Path("weld_zoom")    



CENTER_X = 480
CENTER_Y = 560

CROP_W = 420
CROP_H = 320

PAD_IF_NEEDED = True  


def parse_time_from_filename(name: str):
    m = re.search(r"_t_([0-9]+(?:\.[0-9]+)?)s", name)
    return float(m.group(1)) if m else None


def crop_center(img, cx, cy, cw, ch, pad=True):
    H, W = img.shape[:2]
    cw = int(cw); ch = int(ch)
    cx = int(cx); cy = int(cy)

    x1 = cx - cw // 2
    y1 = cy - ch // 2
    x2 = x1 + cw
    y2 = y1 + ch

    if not pad:
        # clamp simple (pero cambia tamaño si estás en el borde)
        x1c = max(0, x1); y1c = max(0, y1)
        x2c = min(W, x2); y2c = min(H, y2)
        return img[y1c:y2c, x1c:x2c].copy()

    # PAD: siempre retorna (ch, cw)
    out = (img * 0)  # mismo dtype, negro
    out = out[:ch, :cw].copy()

    # región válida dentro de la imagen
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(W, x2)
    src_y2 = min(H, y2)

    # región destino dentro del recorte
    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    out[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]
    return out


def calibrate(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ No pude leer: {image_path}")
        return
    H, W = img.shape[:2]

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)

    def nothing(_): pass

    cv2.createTrackbar("CENTER_X", "calibrate", min(CENTER_X, W-1), W-1, nothing)
    cv2.createTrackbar("CENTER_Y", "calibrate", min(CENTER_Y, H-1), H-1, nothing)
    cv2.createTrackbar("CROP_W", "calibrate", min(CROP_W, W), W, nothing)
    cv2.createTrackbar("CROP_H", "calibrate", min(CROP_H, H), H, nothing)

    print("\nAjusta CENTER_X/Y para que la soldadura quede en el centro.")
    print("Ajusta CROP_W/H para el nivel de zoom.")
    print("Teclas: [p] imprimir parámetros, [q] salir\n")

    while True:
        cx = cv2.getTrackbarPos("CENTER_X", "calibrate")
        cy = cv2.getTrackbarPos("CENTER_Y", "calibrate")
        cw = cv2.getTrackbarPos("CROP_W", "calibrate")
        ch = cv2.getTrackbarPos("CROP_H", "calibrate")

        # evitar 0
        cw = max(50, cw)
        ch = max(50, ch)

        crop = crop_center(img, cx, cy, cw, ch, pad=PAD_IF_NEEDED)

        # guía visual: cruz en centro del crop
        hc, wc = crop.shape[:2]
        cv2.line(crop, (wc//2, 0), (wc//2, hc-1), (255, 255, 255), 1)
        cv2.line(crop, (0, hc//2), (wc-1, hc//2), (255, 255, 255), 1)

        cv2.putText(crop, f"cx={cx} cy={cy}  cw={cw} ch={ch}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("calibrate", crop)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            print("\n=== Pega esto en CONFIG ===")
            print(f"CENTER_X = {cx}")
            print(f"CENTER_Y = {cy}")
            print(f"CROP_W = {cw}")
            print(f"CROP_H = {ch}")
            print("===========================\n")

    cv2.destroyAllWindows()


def run_batch():
    if not FRAMES_ROOT.exists():
        print(f"No existe {FRAMES_ROOT}/")
        return

    OUT_ROOT.mkdir(exist_ok=True)

    exp_folders = [p for p in FRAMES_ROOT.iterdir() if p.is_dir()]
    if not exp_folders:
        print(f"No encontré subcarpetas dentro de {FRAMES_ROOT}/")
        return

    for exp_dir in sorted(exp_folders):
        exp = exp_dir.name
        frames = sorted(exp_dir.glob("*.png"))
        if not frames:
            print(f"{exp}: no PNGs")
            continue

        out_exp = OUT_ROOT / exp
        out_exp.mkdir(parents=True, exist_ok=True)

        print(f"\n=== {exp}: {len(frames)} frames ===")

        for fp in frames:
            img = cv2.imread(str(fp))
            if img is None:
                continue

            crop = crop_center(img, CENTER_X, CENTER_Y, CROP_W, CROP_H, pad=PAD_IF_NEEDED)
            cv2.imwrite(str(out_exp / fp.name), crop)

        print(f"Guardado en: {out_exp}/")

    print("\nTerminé zoom.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", type=str, default=None,
                        help="Ruta a un frame PNG para ajustar center/crop con sliders")
    args = parser.parse_args()

    if args.calibrate:
        calibrate(args.calibrate)
    else:
        run_batch()


if __name__ == "__main__":
    main()
