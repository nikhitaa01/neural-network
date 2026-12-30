
# ==========================================
# 4-LAYER NEURAL NETWORK
# PREDICTION USING SAVED PARAMETERS
# ==========================================


# STEP 1: ACTIVATION FUNCTIONS

def relu(x):
    return max(0, x)


def sigmoid(x):
    return 1 / (1 + 2.718281828459045 ** (-x))


# STEP 2: LOAD TRAINED PARAMETERS

def load_parameters():

    with open("trained_parameters.txt", "r") as file:
        lines = file.readlines()

    weight_values = []
    bias_values = []
    section = ""

    for line in lines:

        line = line.strip()

        if line == "WEIGHTS":
            section = "WEIGHTS"
            continue

        elif line == "BIASES":
            section = "BIASES"
            continue

        values = [float(value) for value in line.split()]

        if section == "WEIGHTS":
            weight_values.append(values)

        elif section == "BIASES":
            bias_values.append(values)

    weights = [
        weight_values[0:3],
        weight_values[3:6],
        weight_values[6:7]
    ]

    biases = [
        bias_values[0],
        bias_values[1],
        bias_values[2]
    ]

    return weights, biases


# STEP 3: FORWARD PROPAGATION

def predict(inputs, weights, biases):

    # Hidden Layer 1

    hidden1 = []

    for i in range(3):

        total = biases[0][i]

        for j in range(2):
            total += weights[0][i][j] * inputs[j]

        hidden1.append(relu(total))


    # Hidden Layer 2

    hidden2 = []

    for i in range(3):

        total = biases[1][i]

        for j in range(3):
            total += weights[1][i][j] * hidden1[j]

        hidden2.append(relu(total))


    # Output Layer

    total = biases[2][0]

    for j in range(3):
        total += weights[2][0][j] * hidden2[j]

    output = sigmoid(total)

    return output


# STEP 4: LOAD MODEL

weights, biases = load_parameters()

print("================================")
print("SAVED NEURAL NETWORK")
print("================================")

print("Model loaded successfully!")
print("Architecture: 2 -> 3 -> 3 -> 1")
print("No training performed.")


# STEP 5: AUTOMATIC MODEL EVALUATION

test_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0)
]

correct = 0

print("\n================================")
print("MODEL EVALUATION")
print("================================")

for inputs, expected in test_data:

    result = predict(inputs, weights, biases)

    predicted = 1 if result >= 0.5 else 0

    if predicted == expected:
        correct += 1
        status = "PASS"
    else:
        status = "FAIL"

    print("\nInput:", inputs)
    print("Expected:", expected)
    print("Predicted:", predicted)
    print("Raw Output:", round(result, 6))
    print("Status:", status)


# STEP 6: CALCULATE ACCURACY

accuracy = (correct / len(test_data)) * 100

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print("Correct predictions:", correct, "/", len(test_data))
print("Accuracy:", accuracy, "%")


# STEP 7: INTERACTIVE PREDICTION

print("\n================================")
print("INTERACTIVE NEURAL NETWORK")
print("================================")

print("Enter two binary inputs (0 or 1).")
print("Type 'exit' to stop.")

while True:

    first = input("\nEnter first input: ")

    if first.lower() == "exit":
        break

    second = input("Enter second input: ")

    if second.lower() == "exit":
        break

    if first not in ["0", "1"] or second not in ["0", "1"]:

        print("Invalid input! Enter only 0 or 1.")
        continue

    inputs = [int(first), int(second)]

    result = predict(inputs, weights, biases)

    prediction = 1 if result >= 0.5 else 0

    print("\nInput:", inputs)
    print("Raw prediction:", round(result, 6))
    print("Final prediction:", prediction)


print("\nPrediction program terminated.")
