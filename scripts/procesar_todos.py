#!/usr/bin/env python3
import re
import subprocess
from pathlib import Path

VIDEOS_DIR = Path("videos")
TABLAS_DIR = Path("tablas")
OUTPUT_DIR = Path("output")

OFFSET_SECONDS = 0.0

def read_arc_times(txt_file: Path):
    times = []
    with txt_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # Saltar encabezados con letras
            if re.search(r"[A-Za-z]", line):
                continue

            parts = re.split(r"\s+", line)

            try:
                t = float(parts[0])
                times.append(t)
            except ValueError:
                continue

    return times

def extract_frame(video: Path, t: float, out_png: Path):
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t:.6f}",
        "-i", str(video),
        "-frames:v", "1",
        str(out_png)
    ]
    subprocess.run(cmd, check=True)

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    videos = sorted(VIDEOS_DIR.glob("*.mp4"))

    if not videos:
        print("No encontré videos en la carpeta /videos")
        return

    for video in videos:
        base = video.stem  # exp6
        tabla = TABLAS_DIR / f"{base}.txt"

        if not tabla.exists():
            print(f"No existe tabla para {video.name} -> esperaba {tabla.name}")
            continue

        tiempos = read_arc_times(tabla)

        if not tiempos:
            print(f"No pude leer tiempos en {tabla.name}")
            continue

        out_folder = OUTPUT_DIR / base
        out_folder.mkdir(exist_ok=True)

        print(f"\n=== Procesando {video.name} con {tabla.name} ===")
        print(f"Total tiempos: {len(tiempos)}")

        for i, t in enumerate(tiempos, start=1):
            t_video = t + OFFSET_SECONDS

            out_png = out_folder / f"frame_{i:05d}_t_{t_video:.3f}s.png"
            extract_frame(video, t_video, out_png)

        print(f"Frames guardados en: {out_folder}")

    print("\n Terminé todo.")

if __name__ == "__main__":
    main()
