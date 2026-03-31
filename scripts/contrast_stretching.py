import cv2
import numpy as np
from pathlib import Path

input_dir = Path("output/Exp3")
output_dir = Path("contrast_after_blur")

output_dir.mkdir(exist_ok=True)

for img_path in input_dir.iterdir():
    img = cv2.imread(str(img_path))

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (15,15), 0)

  
    min_val = np.min(blur)
    max_val = np.max(blur)

    if max_val - min_val == 0:
        continue

    stretched = ((blur - min_val) / (max_val - min_val) * 255).astype('uint8')

    negative = 255 - stretched

    out_path = output_dir / f"{img_path.stem}_final.png"
    cv2.imwrite(str(out_path), negative)

print("Proceso terminado.")