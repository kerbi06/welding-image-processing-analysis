import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Carpeta de entrada
input_dir = Path("output/Exp3")

# Carpeta de salida
output_dir = Path("histograms")
output_dir.mkdir(exist_ok=True)

valid_exts = {".png", ".jpg", ".jpeg"}

image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts]

print(f"Procesando {len(image_files)} imágenes...")

for img_path in image_files:
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"No se pudo leer: {img_path.name}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (15, 15), 0)

    plt.figure()
    plt.hist(gray.ravel(), bins=256)
    plt.title("Histogram - Grayscale")
    plt.xlabel("Intensidad")
    plt.ylabel("Frecuencia")

    gray_path = output_dir / f"{img_path.stem}_gray_hist.png"
    plt.savefig(gray_path)
    plt.close()

    plt.figure()
    plt.hist(blur.ravel(), bins=256)
    plt.title("Histogram - Blur")
    plt.xlabel("Intensidad")
    plt.ylabel("Frecuencia")

    blur_path = output_dir / f"{img_path.stem}_blur_hist.png"
    plt.savefig(blur_path)
    plt.close()

    print(f"Hist guardados: {img_path.name}")

print("Proceso terminado.")