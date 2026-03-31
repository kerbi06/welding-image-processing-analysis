import cv2
import os
from pathlib import Path

# Carpeta de entrada y salida
input_dir = Path("output/Exp3")
output_dir = Path("intensity_filtering")

# Crear carpeta de salida si no existe
output_dir.mkdir(parents=True, exist_ok=True)

# Extensiones válidas
valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Buscar imágenes
image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts]

if not image_files:
    print(f"No se encontraron imágenes en: {input_dir}")
    exit()

print(f"Se encontraron {len(image_files)} imágenes")

for img_path in sorted(image_files):
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"No se pudo leer: {img_path.name}")
        continue

    # Procesamiento
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blur, 220, 255, cv2.THRESH_BINARY)

    # Nombre de salida
    out_path = output_dir / f"{img_path.stem}_intensity.png"

    # Guardar resultado
    cv2.imwrite(str(out_path), thresh)
    print(f"Guardado: {out_path}")

print("Proceso terminado.")