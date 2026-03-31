#!/usr/bin/env python3
from pathlib import Path
import re
import numpy as np
import cv2

ZOOM = Path("weld_zoom")
TABLAS = Path("tablas")
OUT = Path("weld_zoom_labeled")


IDX_T, IDX_A, IDX_V, IDX_W = 0, 1, 2, 3

def t_from_name(name):
    m = re.search(r"_t_([0-9]+(?:\.[0-9]+)?)s", name)
    return float(m.group(1)) if m else None

def find_table(exp):
    expL = exp.lower()
    for p in TABLAS.glob("*"):
        if p.is_file() and p.suffix.lower() in (".txt", ".csv"):
            if p.stem.lower() == expL or expL in p.stem.lower():
                return p
    return None

def read_numeric_table(path: Path):
    """
    Lee SOLO números por fila usando regex.
    Ignora headers aunque estén raros.
    """
    T, A, V, W = [], [], [], []
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        nums = num_re.findall(ln)

        if len(nums) < 4:
            continue

        try:
            tt = float(nums[IDX_T])
            aa = float(nums[IDX_A])
            vv = float(nums[IDX_V])
            ww = float(nums[IDX_W])
        except:
            continue

        T.append(tt); A.append(aa); V.append(vv); W.append(ww)

    if not T:
        return None

    T = np.array(T, dtype=np.float64)
    order = np.argsort(T)
    return T[order], np.array(A)[order], np.array(V)[order], np.array(W)[order]

def draw_panel(img, exp, t, A, V, WFS):
    h, w = img.shape[:2]
    lines = [
        f"{exp}  t={t:.3f}s",
        f"Voltage:  {V:.2f} V",
        f"Amperage: {A:.2f} A",
        f"Wire feed: {WFS:.2f} m/min",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th = 0.65, 2
    pad, sp = 12, 26

    maxw = max(cv2.getTextSize(s, font, fs, th)[0][0] for s in lines)
    ph = pad + len(lines)*sp + pad
    pw = maxw + 2*pad

    x0, y0 = pad, h - ph
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0+pw, h-pad), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    y = y0 + pad + sp - 6
    for s in lines:
        cv2.putText(img, s, (x0+pad, y), font, fs, (255,255,255), th)
        y += sp

def main():
    OUT.mkdir(exist_ok=True)

    for exp_dir in sorted([p for p in ZOOM.iterdir() if p.is_dir()]):
        exp = exp_dir.name
        frames = sorted(exp_dir.glob("*.png"))
        if not frames:
            continue

        tab = find_table(exp)
        if tab is None:
            print(f"{exp}: no tabla encontrada en {TABLAS}/")
            continue

        parsed = read_numeric_table(tab)
        if parsed is None:
            print(f"{exp}: no pude leer números (¿archivo raro?) -> {tab.name}")
            continue

        T, A, V, W = parsed
        out_exp = OUT / exp
        out_exp.mkdir(parents=True, exist_ok=True)

        print(f"{exp}: frames={len(frames)} | rows={len(T)} | tabla={tab.name}")

        for fp in frames:
            t = t_from_name(fp.name)
            if t is None:
                continue

            img = cv2.imread(str(fp))
            if img is None:
                continue

            i = int(np.argmin(np.abs(T - t)))
            draw_panel(img, exp, t, float(A[i]), float(V[i]), float(W[i]))
            cv2.imwrite(str(out_exp / fp.name), img)

    print("\n Listo → weld_zoom_labeled/<exp>/")

if __name__ == "__main__":
    main()
