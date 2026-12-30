
import random
import math
import pickle

# ============================================
# CAT IMAGE AUTOENCODER
# ============================================

DATASET_FILE = "cat_dataset.txt"

IMAGE_SIZE = 16
INPUT_SIZE = IMAGE_SIZE * IMAGE_SIZE
HIDDEN_SIZE = 128
OUTPUT_SIZE = INPUT_SIZE

LEARNING_RATE = 0.1
EPOCHS = 200

random.seed(42)

print("========================================")
print("       CAT IMAGE AUTOENCODER")
print("========================================")

print("Architecture:", INPUT_SIZE, "->", HIDDEN_SIZE, "->", OUTPUT_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Epochs:", EPOCHS)


# ============================================
# 1. LOAD DATASET
# ============================================

def load_dataset():

    dataset = []

    with open(DATASET_FILE, "r") as file:

        for line in file:

            values = line.strip().split(",")

            # Ignore the first value (label)
            pixels = [float(value) for value in values[1:]]

            if len(pixels) == INPUT_SIZE:
                dataset.append(pixels)

    return dataset


dataset = load_dataset()

print("\nDATASET LOADED")
print("Total images:", len(dataset))


# ============================================
# 2. TRAINING AND TESTING SPLIT
# ============================================

random.shuffle(dataset)

split_index = int(len(dataset) * 0.8)

training_data = dataset[:split_index]
testing_data = dataset[split_index:]

print("\nDATASET SPLIT")
print("Training images:", len(training_data))
print("Testing images:", len(testing_data))


# ============================================
# 3. INITIALIZE WEIGHTS AND BIASES
# ============================================

weights_input_hidden = [
    [random.uniform(-0.1, 0.1) for _ in range(HIDDEN_SIZE)]
    for _ in range(INPUT_SIZE)
]

weights_hidden_output = [
    [random.uniform(-0.1, 0.1) for _ in range(OUTPUT_SIZE)]
    for _ in range(HIDDEN_SIZE)
]

bias_hidden = [0.0 for _ in range(HIDDEN_SIZE)]
bias_output = [0.0 for _ in range(OUTPUT_SIZE)]

total_parameters = (
    INPUT_SIZE * HIDDEN_SIZE
    + HIDDEN_SIZE * OUTPUT_SIZE
    + HIDDEN_SIZE
    + OUTPUT_SIZE
)

print("\nNETWORK INITIALIZED")
print("Trainable parameters:", total_parameters)


# ============================================
# 4. ACTIVATION FUNCTIONS
# ============================================

def relu(value):

    return max(0, value)


def relu_derivative(value):

    return 1 if value > 0 else 0


def sigmoid(value):

    # Avoid numerical overflow
    value = max(-60, min(60, value))

    return 1 / (1 + math.exp(-value))


def sigmoid_derivative(output):

    return output * (1 - output)


# ============================================
# 5. FORWARD PROPAGATION
# ============================================

def forward_propagation(inputs):

    hidden_outputs = []
    hidden_raw = []

    # Input to hidden layer
    for j in range(HIDDEN_SIZE):

        total = bias_hidden[j]

        for i in range(INPUT_SIZE):

            total += inputs[i] * weights_input_hidden[i][j]

        hidden_raw.append(total)
        hidden_outputs.append(relu(total))

    reconstructed = []

    # Hidden to output layer
    for j in range(OUTPUT_SIZE):

        total = bias_output[j]

        for i in range(HIDDEN_SIZE):

            total += hidden_outputs[i] * weights_hidden_output[i][j]

        reconstructed.append(sigmoid(total))

    return hidden_raw, hidden_outputs, reconstructed


# ============================================
# 6. LOSS FUNCTION
# ============================================

def calculate_loss(original, reconstructed):

    total_error = 0

    for i in range(OUTPUT_SIZE):

        difference = reconstructed[i] - original[i]

        total_error += difference * difference

    return total_error / OUTPUT_SIZE


# ============================================
# 7. BACKPROPAGATION AND WEIGHT UPDATES
# ============================================

def train_one_image(inputs):

    global weights_input_hidden
    global weights_hidden_output
    global bias_hidden
    global bias_output

    # Forward propagation
    hidden_raw, hidden_outputs, reconstructed = forward_propagation(inputs)

    loss = calculate_loss(inputs, reconstructed)

    # Output layer gradients
    output_deltas = []

    for j in range(OUTPUT_SIZE):

        error = reconstructed[j] - inputs[j]

        delta = (
            (2 / OUTPUT_SIZE)
            * error
            * sigmoid_derivative(reconstructed[j])
        )

        output_deltas.append(delta)

    # Hidden layer gradients
    hidden_deltas = []

    for i in range(HIDDEN_SIZE):

        error = 0

        for j in range(OUTPUT_SIZE):

            error += output_deltas[j] * weights_hidden_output[i][j]

        delta = error * relu_derivative(hidden_raw[i])

        hidden_deltas.append(delta)

    # Update hidden-to-output weights
    for i in range(HIDDEN_SIZE):

        for j in range(OUTPUT_SIZE):

            gradient = hidden_outputs[i] * output_deltas[j]

            weights_hidden_output[i][j] -= LEARNING_RATE * gradient

    # Update output biases
    for j in range(OUTPUT_SIZE):

        bias_output[j] -= LEARNING_RATE * output_deltas[j]

    # Update input-to-hidden weights
    for i in range(INPUT_SIZE):

        for j in range(HIDDEN_SIZE):

            gradient = inputs[i] * hidden_deltas[j]

            weights_input_hidden[i][j] -= LEARNING_RATE * gradient

    # Update hidden biases
    for j in range(HIDDEN_SIZE):

        bias_hidden[j] -= LEARNING_RATE * hidden_deltas[j]

    return loss


# ============================================
# 8. TRAINING
# ============================================

print("\n========================================")
print("             TRAINING")
print("========================================")

for epoch in range(EPOCHS):

    random.shuffle(training_data)

    total_loss = 0

    for image in training_data:

        loss = train_one_image(image)

        total_loss += loss

    average_loss = total_loss / len(training_data)

    print(
        "Epoch:",
        epoch + 1,
        "/",
        EPOCHS,
        "| Average Loss:",
        round(average_loss, 6)
    )


# ============================================
# 9. TESTING
# ============================================

print("\n========================================")
print("              TESTING")
print("========================================")

testing_loss = 0

for image in testing_data:

    _, _, reconstructed = forward_propagation(image)

    loss = calculate_loss(image, reconstructed)

    testing_loss += loss

average_testing_loss = testing_loss / len(testing_data)

print("Testing images:", len(testing_data))
print("Average testing loss:", round(average_testing_loss, 6))


# ============================================
# 10. SAMPLE RECONSTRUCTION
# ============================================

sample = testing_data[0]

_, hidden, reconstructed = forward_propagation(sample)

print("\n========================================")
print("        SAMPLE RECONSTRUCTION")
print("========================================")

print("Original pixel values:")
print([round(x, 3) for x in sample[:10]])

print("\nReconstructed pixel values:")
print([round(x, 3) for x in reconstructed[:10]])


# ============================================
# 11. SAVE TRAINED MODEL
# ============================================

model = {
    "weights_input_hidden": weights_input_hidden,
    "weights_hidden_output": weights_hidden_output,
    "bias_hidden": bias_hidden,
    "bias_output": bias_output,
    "image_size": IMAGE_SIZE,
    "hidden_size": HIDDEN_SIZE
}

with open("cat_autoencoder_model.pkl", "wb") as file:

    pickle.dump(model, file)

print("\nMODEL SAVED")
print("File: cat_autoencoder_model.pkl")


# ============================================
# 12. FINAL SUMMARY
# ============================================

print("\n========================================")
print("          TRAINING COMPLETED")
print("========================================")

print("Total cat images:", len(dataset))
print("Training images:", len(training_data))
print("Testing images:", len(testing_data))
print("Trainable parameters:", total_parameters)
print("Final testing loss:", round(average_testing_loss, 6))

print("\nCat image autoencoder completed successfully!")
