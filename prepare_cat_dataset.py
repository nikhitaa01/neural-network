
from PIL import Image
from pathlib import Path

# Folder containing cat images
image_folder = Path("dataset/cats")

# Separate output file for 24x24 images
output_file = "cat_dataset_24.txt"

IMAGE_SIZE = 24
TOTAL_PIXELS = IMAGE_SIZE * IMAGE_SIZE

# Find images recursively, including nested folders
supported_formats = {".jpg", ".jpeg", ".png"}

image_files = sorted(
    path for path in image_folder.rglob("*")
    if path.is_file() and path.suffix.lower() in supported_formats
)

print("========================================")
print("    CAT DATASET PREPROCESSING - 24x24")
print("========================================")

print("Total cat images found:", len(image_files))

processed_count = 0
skipped_count = 0

with open(output_file, "w") as file:

    for image_path in image_files:

        try:
            # Open image and convert to grayscale
            with Image.open(image_path) as original_image:
                image = original_image.convert("L")

                # Resize to 24 x 24
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

                # Extract pixel values
                pixels = list(image.getdata())

            # Normalize pixel values between 0 and 1
            normalized_pixels = [
                pixel / 255.0 for pixel in pixels
            ]

            # Store label 1 followed by 576 pixel values
            row = [1] + normalized_pixels

            # Write one image per line
            file.write(",".join(map(str, row)) + "\n")

            processed_count += 1

        except Exception as error:
            skipped_count += 1
            print("Skipped:", image_path, "|", error)

        if processed_count % 100 == 0 and processed_count > 0:
            print("Processed:", processed_count)

print("\n========================================")
print("       PREPROCESSING COMPLETED")
print("========================================")

print("Images processed:", processed_count)
print("Images skipped:", skipped_count)
print("Image resolution:", IMAGE_SIZE, "x", IMAGE_SIZE)
print("Pixel values per image:", TOTAL_PIXELS)
print("Values including label:", TOTAL_PIXELS + 1)
print("Output file:", output_file)
