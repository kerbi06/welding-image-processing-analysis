import cv2
import numpy as np
from pathlib import Path

# Ruta de entrada y salida
input_image = Path("contrast_after_blur/frame_00059_t_16.703s_final.png")
output_dir = Path("cleaned_single")
output_dir.mkdir(parents=True, exist_ok=True)

# Leer imagen
img = cv2.imread(str(input_image), cv2.IMREAD_GRAYSCALE)

if img is None:
    print(f"No se pudo leer la imagen: {input_image}")
    raise SystemExit(1)


denoised = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)


clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
contrast = clahe.apply(denoised)


smooth = cv2.GaussianBlur(contrast, (5, 5), 0)

upscaled = cv2.resize(smooth, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


sharpen_kernel = np.array([
    [0, -1,  0],
    [-1,  5, -1],
    [0, -1,  0]
], dtype=np.float32)

sharpened = cv2.filter2D(upscaled, -1, sharpen_kernel)

cv2.imwrite(str(output_dir / "01_original_gray.png"), img)
cv2.imwrite(str(output_dir / "02_denoised.png"), denoised)
cv2.imwrite(str(output_dir / "03_contrast_clahe.png"), contrast)
cv2.imwrite(str(output_dir / "04_smooth.png"), smooth)
cv2.imwrite(str(output_dir / "05_upscaled.png"), upscaled)
cv2.imwrite(str(output_dir / "06_sharpened_final.png"), sharpened)

print("Proceso terminado.")
print(f"Resultados guardados en: {output_dir}")