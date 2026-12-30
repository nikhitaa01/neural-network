
from PIL import Image

# Step 1: Select one cat image
image_path = "dataset/cats/cat_0001.jpg"

# Step 2: Open the image
image = Image.open(image_path)

print("Original image size:", image.size)

# Step 3: Convert the image to grayscale
image = image.convert("L")

# Step 4: Resize the image to 16 x 16
image = image.resize((16, 16))

print("Resized image size:", image.size)

# Step 5: Extract pixel values
pixel_values = list(image.getdata())

# Step 6: Normalize pixel values between 0 and 1
normalized_pixels = [
    pixel / 255.0 for pixel in pixel_values
]

# Step 7: Display results
print("\nTotal pixel values:", len(normalized_pixels))

print("\nFirst 10 pixel values:")
print(normalized_pixels[:10])

print("\nMinimum pixel value:", min(normalized_pixels))
print("Maximum pixel value:", max(normalized_pixels))
