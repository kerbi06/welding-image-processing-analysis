import cv2
from pathlib import Path

input_dir = Path("output/Exp3")
output_dir = Path("negative_blur")

output_dir.mkdir(parents=True, exist_ok=True)

valid_exts = {".png", ".jpg", ".jpeg"}

image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts]

print(f"Procesando {len(image_files)} imágenes (GRAY → BLUR → NEGATIVE)...")

for img_path in sorted(image_files):
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"No se pudo leer: {img_path.name}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


    blur = cv2.GaussianBlur(gray, (15, 15), 0)

    negative = 255 - blur

  
    out_path = output_dir / f"{img_path.stem}_neg_blur.png"
    cv2.imwrite(str(out_path), negative)

    print(f"Guardado: {out_path}")

print("Proceso terminado.")