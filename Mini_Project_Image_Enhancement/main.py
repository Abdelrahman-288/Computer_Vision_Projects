import cv2
import os
from controller import process_image

input_folder = "input_images"
output_folder = "output_images"
report_path = "report.txt"

# Create output folder if not exists
os.makedirs(output_folder, exist_ok=True)

# Clear old report safely
with open(report_path, "w", encoding="utf-8") as f:
    f.write("Image Enhancement Report\n")
    f.write("=" * 50 + "\n")

# Loop through images
for filename in os.listdir(input_folder):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(input_folder, filename)

        image = cv2.imread(path)

        if image is None:
            print(f"❌ Error loading {filename}")
            continue

        # Process image
        enhanced, contrast, exposure, noise, sharpness = process_image(image, filename)

        # Save enhanced image
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, enhanced)

        # Save side-by-side comparison
        try:
            combined = cv2.hconcat([image, enhanced])
            cv2.imwrite(os.path.join(output_folder, "compare_" + filename), combined)
        except:
            print(f"⚠️ Could not create comparison for {filename}")

        # Write to report (SAFE)
        line = f"{filename} -> C:{contrast:.1f}, E:{exposure:.1f}, N:{noise:.1f}, S:{sharpness:.1f}\n"

        try:
            with open(report_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            print(f"⚠️ Failed writing report for {filename}: {e}")

        print(f"✅ Processed: {filename}")

print("\n🎉 ALL IMAGES PROCESSED!")