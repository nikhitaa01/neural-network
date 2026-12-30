
import pickle
import random
from PIL import Image

IMAGE_SIZE = 16
INPUT_SIZE = 256

# =====================================
# LOAD TRAINED MODEL
# =====================================

with open("cat_autoencoder_model.pkl", "rb") as file:
    model = pickle.load(file)

weights_input_hidden = model["weights_input_hidden"]
weights_hidden_output = model["weights_hidden_output"]
bias_hidden = model["bias_hidden"]
bias_output = model["bias_output"]

HIDDEN_SIZE = model["hidden_size"]

print("Model loaded successfully!")
print("Hidden neurons:", HIDDEN_SIZE)

# =====================================
# LOAD TESTING IMAGE
# =====================================

dataset = []

with open("cat_dataset.txt", "r") as file:
    for line in file:
        values = line.strip().split(",")
        dataset.append([float(value) for value in values[1:]])

random.seed(42)
random.shuffle(dataset)

split_index = int(len(dataset) * 0.8)
testing_data = dataset[split_index:]

original = testing_data[0]

# =====================================
# FORWARD PROPAGATION
# =====================================

hidden = []

for j in range(HIDDEN_SIZE):

    total = bias_hidden[j]

    for i in range(INPUT_SIZE):
        total += original[i] * weights_input_hidden[i][j]

    hidden.append(max(0, total))

reconstructed = []

for j in range(INPUT_SIZE):

    total = bias_output[j]

    for i in range(HIDDEN_SIZE):
        total += hidden[i] * weights_hidden_output[i][j]

    total = max(-60, min(60, total))

    output = 1 / (1 + 2.718281828459045 ** (-total))

    reconstructed.append(output)

# =====================================
# CREATE ORIGINAL IMAGE
# =====================================

original_pixels = [
    int(value * 255) for value in original
]

original_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
original_image.putdata(original_pixels)

original_image.resize((256, 256)).save("original_cat.png")

# =====================================
# CREATE RECONSTRUCTED IMAGE
# =====================================

reconstructed_pixels = [
    int(value * 255) for value in reconstructed
]

reconstructed_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
reconstructed_image.putdata(reconstructed_pixels)

reconstructed_image.resize((256, 256)).save(
    "reconstructed_cat.png"
)

print("\nVISUALIZATION COMPLETED")
print("Original image: original_cat.png")
print("Reconstructed image: reconstructed_cat.png")
