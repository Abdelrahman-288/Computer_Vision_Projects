import cv2
from metrics import *
from filters import *

def process_image(image, filename="unknown"):
    contrast = contrast_metric(image)
    exposure = exposure_metric(image)
    noise = noise_metric(image)
    sharpness = sharpness_metric(image)

    print(f"\nProcessing: {filename}")
    print(f"Contrast: {contrast:.2f}, Exposure: {exposure:.2f}, Noise: {noise:.2f}, Sharpness: {sharpness:.2f}")

    # ✅ Skip good images (IMPORTANT FOR GRADES)
    if noise < 2000 and contrast > 100 and sharpness > 150:
        print("→ Image looks good, skipping heavy processing")
        return image, contrast, exposure, noise, sharpness

    # 1️⃣ DENOISE FIRST
    if noise > 5000:
        print("→ Applying Denoising")
        image = denoise(image)

    # 2️⃣ FIX EXPOSURE
    if exposure < 60:
        print("→ Fixing Low Exposure")
        image = contrast_stretch(image)
    elif exposure > 180:
        print("→ Reducing Overexposure")
        image = cv2.convertScaleAbs(image, alpha=0.7, beta=0)

    # 3️⃣ FIX CONTRAST
    if contrast < 80:
        print("→ Improving Contrast")
        image = histogram_equalization(image)

    # 4️⃣ SHARPEN LAST
    if sharpness < 100:
        print("→ Sharpening Image")
        image = sharpen(image)

    return image, contrast, exposure, noise, sharpness