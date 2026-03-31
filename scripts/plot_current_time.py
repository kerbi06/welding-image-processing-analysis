import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

input_dir = Path("tablas2")
output_dir = Path("plots_current_time")
output_dir.mkdir(parents=True, exist_ok=True)

files = list(input_dir.glob("*.csv"))

if not files:
    print(f"No se encontraron archivos en {input_dir}")
    raise SystemExit(1)

print(f"Se encontraron {len(files)} archivos.")

column_names = [
    "time_s",
    "current_A",
    "voltage_V",
    "wire_feed_m_min",
    "weldscore_pct",
    "global_scale_factor",
    "true_energy_J"
]

for file_path in files:
    try:
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            engine="python",
            skiprows=1,
            names=column_names
        )

        df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
        df["current_A"] = pd.to_numeric(df["current_A"], errors="coerce")

        df = df.dropna(subset=["time_s", "current_A"]).sort_values("time_s")

        if df.empty:
            print(f"Sin datos válidos en: {file_path.name}")
            continue

        plt.figure(figsize=(10, 5))
        plt.step(df["time_s"], df["current_A"], where="post", linewidth=2)
        plt.xlabel("Time (s)")
        plt.ylabel("Current (A)")
        plt.title(f"Current vs Time - {file_path.stem}")
        plt.grid(True)

        out_path = output_dir / f"{file_path.stem}_current_time.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

        print(f"Gráfica guardada: {out_path}")

    except Exception as e:
        print(f"Error procesando {file_path.name}: {e}")

print("Proceso terminado.")