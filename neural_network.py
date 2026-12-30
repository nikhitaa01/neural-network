
# ============================================
# 4-LAYER NEURAL NETWORK FROM SCRATCH
# Architecture: 2 -> 3 -> 3 -> 1
# No external libraries
# ============================================


# ============================================
# 1. NETWORK ARCHITECTURE
# ============================================

INPUT_SIZE = 2
HIDDEN1_SIZE = 3
HIDDEN2_SIZE = 3
OUTPUT_SIZE = 1

LEARNING_RATE = 0.1
EPOCHS = 20000


# ============================================
# 2. INITIALIZE WEIGHTS AND BIASES
# ============================================

weights = [
    [
        [0.2, 0.4],
        [0.3, 0.5],
        [0.6, 0.1]
    ],
    [
        [0.2, 0.3, 0.4],
        [0.5, 0.2, 0.1],
        [0.3, 0.6, 0.2]
    ],
    [
        [0.4, 0.5, 0.3]
    ]
]

biases = [
    [0.1, 0.2, 0.1],
    [0.1, 0.2, 0.3],
    [0.1]
]


# ============================================
# 3. ACTIVATION FUNCTIONS
# ============================================

def relu(x):
    if x > 0:
        return x
    return 0


def sigmoid(x):
    return 1 / (1 + (2.718281828459045 ** (-x)))


def relu_derivative(x):
    if x > 0:
        return 1
    return 0


def sigmoid_derivative(x):
    return x * (1 - x)


# ============================================
# 4. FORWARD PROPAGATION
# ============================================

def calculate_layer(inputs, layer_weights, layer_biases, activation):

    outputs = []

    for neuron_weights, bias in zip(layer_weights, layer_biases):

        total = bias

        for weight, input_value in zip(neuron_weights, inputs):
            total += weight * input_value

        outputs.append(activation(total))

    return outputs


def forward_propagation(inputs, current_weights, current_biases):

    hidden1 = calculate_layer(
        inputs,
        current_weights[0],
        current_biases[0],
        relu
    )

    hidden2 = calculate_layer(
        hidden1,
        current_weights[1],
        current_biases[1],
        relu
    )

    output = calculate_layer(
        hidden2,
        current_weights[2],
        current_biases[2],
        sigmoid
    )

    return hidden1, hidden2, output


# ============================================
# 5. LOSS FUNCTION - MEAN SQUARED ERROR
# ============================================

def calculate_loss(predicted, expected):

    total_loss = 0

    for prediction, target in zip(predicted, expected):
        total_loss += (prediction - target) ** 2

    return total_loss / len(expected)


# ============================================
# 6. BACKPROPAGATION
# ============================================

def backpropagation(inputs, expected, current_weights, current_biases):

    hidden1, hidden2, output = forward_propagation(
        inputs,
        current_weights,
        current_biases
    )

    # Output layer gradients

    output_delta = []

    for prediction, target in zip(output, expected):

        error = prediction - target

        # Correct derivative of Mean Squared Error
        delta = (
            (2 / len(expected))
            * error
            * sigmoid_derivative(prediction)
        )

        output_delta.append(delta)

    # Hidden layer 2 gradients

    hidden2_delta = []

    for i in range(HIDDEN2_SIZE):

        error = 0

        for j in range(OUTPUT_SIZE):
            error += output_delta[j] * current_weights[2][j][i]

        delta = error * relu_derivative(hidden2[i])

        hidden2_delta.append(delta)

    # Hidden layer 1 gradients

    hidden1_delta = []

    for i in range(HIDDEN1_SIZE):

        error = 0

        for j in range(HIDDEN2_SIZE):
            error += hidden2_delta[j] * current_weights[1][j][i]

        delta = error * relu_derivative(hidden1[i])

        hidden1_delta.append(delta)

    # Weight gradients

    weight_gradients = [
        [],
        [],
        []
    ]

    # Hidden layer 1 weights

    for i in range(HIDDEN1_SIZE):

        neuron_gradients = []

        for j in range(INPUT_SIZE):
            neuron_gradients.append(
                hidden1_delta[i] * inputs[j]
            )

        weight_gradients[0].append(neuron_gradients)

    # Hidden layer 2 weights

    for i in range(HIDDEN2_SIZE):

        neuron_gradients = []

        for j in range(HIDDEN1_SIZE):
            neuron_gradients.append(
                hidden2_delta[i] * hidden1[j]
            )

        weight_gradients[1].append(neuron_gradients)

    # Output layer weights

    for i in range(OUTPUT_SIZE):

        neuron_gradients = []

        for j in range(HIDDEN2_SIZE):
            neuron_gradients.append(
                output_delta[i] * hidden2[j]
            )

        weight_gradients[2].append(neuron_gradients)

    # Bias gradients

    bias_gradients = [
        hidden1_delta,
        hidden2_delta,
        output_delta
    ]

    return weight_gradients, bias_gradients


# ============================================
# 7. UPDATE WEIGHTS AND BIASES
# ============================================

def update_parameters(inputs, expected):

    weight_gradients, bias_gradients = backpropagation(
        inputs,
        expected,
        weights,
        biases
    )

    for layer in range(3):

        for neuron in range(len(weights[layer])):

            for weight_index in range(len(weights[layer][neuron])):

                weights[layer][neuron][weight_index] -= (
                    LEARNING_RATE
                    * weight_gradients[layer][neuron][weight_index]
                )

            biases[layer][neuron] -= (
                LEARNING_RATE
                * bias_gradients[layer][neuron]
            )


# ============================================
# 8. TRAINING DATA - XOR
# ============================================

training_data = [
    ([0, 0], [0]),
    ([0, 1], [1]),
    ([1, 0], [1]),
    ([1, 1], [0])
]


# ============================================
# 9. TRAIN THE NETWORK
# ============================================

def train():

    print("\n================================")
    print("TRAINING NEURAL NETWORK")
    print("================================")

    print("Architecture: 2 -> 3 -> 3 -> 1")
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):

        total_loss = 0

        for inputs, expected in training_data:

            _, _, output = forward_propagation(
                inputs,
                weights,
                biases
            )

            total_loss += calculate_loss(output, expected)

            update_parameters(inputs, expected)

        if epoch % 5000 == 0:

            average_loss = total_loss / len(training_data)

            print(
                "Epoch:", epoch,
                "Loss:", round(average_loss, 6)
            )

    print("\nTraining completed!")


# ============================================
# 10. NETWORK EVALUATION
# ============================================

def evaluate():

    print("\n================================")
    print("NETWORK EVALUATION")
    print("================================")

    correct = 0

    for inputs, expected in training_data:

        _, _, output = forward_propagation(
            inputs,
            weights,
            biases
        )

        prediction = 1 if output[0] >= 0.5 else 0

        if prediction == expected[0]:
            correct += 1

        print(
            "Input:", inputs,
            "Expected:", expected[0],
            "Predicted:", prediction,
            "Raw output:", round(output[0], 6),
            "PASS" if prediction == expected[0] else "FAIL"
        )

    accuracy = (correct / len(training_data)) * 100

    print("\nCorrect predictions:", correct, "/", len(training_data))
    print("Final accuracy:", accuracy, "%")


# ============================================
# 11. INTERACTIVE PREDICTION
# ============================================

def interactive_prediction():

    print("\n================================")
    print("INTERACTIVE PREDICTION")
    print("================================")

    print("Enter two binary values (0 or 1).")
    print("Type exit to stop.")

    while True:

        first = input("\nEnter first value: ").strip()

        if first.lower() == "exit":
            break

        second = input("Enter second value: ").strip()

        if second.lower() == "exit":
            break

        if first not in ["0", "1"] or second not in ["0", "1"]:
            print("Invalid input. Enter only 0 or 1.")
            continue

        inputs = [int(first), int(second)]

        _, _, output = forward_propagation(
            inputs,
            weights,
            biases
        )

        prediction = 1 if output[0] >= 0.5 else 0

        print("Input:", inputs)
        print("Raw output:", output[0])
        print("Prediction:", prediction)


# ============================================
# 12. INDIVIDUAL GRADIENT CHECK
# ============================================

def individual_gradient_check():

    print("\n================================")
    print("INDIVIDUAL GRADIENT CHECK")
    print("================================")

    test_input = [0, 1]
    expected = [1]

    analytical_weights, analytical_biases = backpropagation(
        test_input,
        expected,
        weights,
        biases
    )

    analytical_gradient = analytical_weights[2][0][0]

    original_weight = weights[2][0][0]

    epsilon = 0.000001

    weights[2][0][0] = original_weight + epsilon

    _, _, output_plus = forward_propagation(
        test_input,
        weights,
        biases
    )

    loss_plus = calculate_loss(output_plus, expected)

    weights[2][0][0] = original_weight - epsilon

    _, _, output_minus = forward_propagation(
        test_input,
        weights,
        biases
    )

    loss_minus = calculate_loss(output_minus, expected)

    weights[2][0][0] = original_weight

    numerical_gradient = (
        loss_plus - loss_minus
    ) / (2 * epsilon)

    difference = abs(
        analytical_gradient - numerical_gradient
    )

    print("Analytical gradient:", analytical_gradient)
    print("Numerical gradient:", numerical_gradient)
    print("Difference:", difference)

    if difference < 0.0001:
        print("Individual gradient check: PASSED")
    else:
        print("Individual gradient check: FAILED")


# ============================================
# 13. COMPLETE GRADIENT CHECK
# ============================================

def complete_gradient_check():

    print("\n================================")
    print("COMPLETE GRADIENT CHECK")
    print("================================")

    test_input = [0, 1]
    expected = [1]

    analytical_weights, analytical_biases = backpropagation(
        test_input,
        expected,
        weights,
        biases
    )

    analytical_gradients = []

    # Analytical weight gradients

    for layer in range(3):

        for neuron in range(len(analytical_weights[layer])):

            for weight_index in range(
                len(analytical_weights[layer][neuron])
            ):

                analytical_gradients.append(
                    analytical_weights[layer][neuron][weight_index]
                )

    # Analytical bias gradients

    for layer in range(3):

        for neuron in range(len(analytical_biases[layer])):

            analytical_gradients.append(
                analytical_biases[layer][neuron]
            )

    numerical_gradients = []

    epsilon = 0.000001

    # Numerical weight gradients

    for layer in range(3):

        for neuron in range(len(weights[layer])):

            for weight_index in range(len(weights[layer][neuron])):

                original = weights[layer][neuron][weight_index]

                weights[layer][neuron][weight_index] = original + epsilon

                _, _, output_plus = forward_propagation(
                    test_input,
                    weights,
                    biases
                )

                loss_plus = calculate_loss(output_plus, expected)

                weights[layer][neuron][weight_index] = original - epsilon

                _, _, output_minus = forward_propagation(
                    test_input,
                    weights,
                    biases
                )

                loss_minus = calculate_loss(output_minus, expected)

                weights[layer][neuron][weight_index] = original

                numerical_gradient = (
                    loss_plus - loss_minus
                ) / (2 * epsilon)

                numerical_gradients.append(numerical_gradient)

    # Numerical bias gradients

    for layer in range(3):

        for neuron in range(len(biases[layer])):

            original = biases[layer][neuron]

            biases[layer][neuron] = original + epsilon

            _, _, output_plus = forward_propagation(
                test_input,
                weights,
                biases
            )

            loss_plus = calculate_loss(output_plus, expected)

            biases[layer][neuron] = original - epsilon

            _, _, output_minus = forward_propagation(
                test_input,
                weights,
                biases
            )

            loss_minus = calculate_loss(output_minus, expected)

            biases[layer][neuron] = original

            numerical_gradient = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

            numerical_gradients.append(numerical_gradient)

    # Compare analytical and numerical gradients

    maximum_difference = 0

    for i in range(len(analytical_gradients)):

        difference = abs(
            analytical_gradients[i] - numerical_gradients[i]
        )

        if difference > maximum_difference:
            maximum_difference = difference

    print("Total parameters checked:", len(analytical_gradients))
    print("Weights checked:", 18)
    print("Biases checked:", 7)
    print("Maximum difference:", maximum_difference)

    if maximum_difference < 0.0001:
        print("COMPLETE GRADIENT CHECK: PASSED")
    else:
        print("COMPLETE GRADIENT CHECK: FAILED")


# ============================================
# 14. SAVE TRAINED PARAMETERS
# ============================================

def save_parameters():

    with open("trained_parameters.txt", "w") as file:

        file.write("WEIGHTS\n")

        for layer in weights:

            for neuron in layer:

                file.write(
                    " ".join(str(value) for value in neuron) + "\n"
                )

        file.write("BIASES\n")

        for layer in biases:

            file.write(
                " ".join(str(value) for value in layer) + "\n"
            )

    print("\nTrained parameters saved successfully!")


# ============================================
# 15. LOAD TRAINED PARAMETERS
# ============================================

def load_parameters():

    global weights, biases

    with open("trained_parameters.txt", "r") as file:

        lines = file.readlines()

    values = []

    for line in lines:

        line = line.strip()

        if line == "WEIGHTS" or line == "BIASES" or line == "":
            continue

        values.append(
            [float(value) for value in line.split()]
        )

    weights = [
        values[0:3],
        values[3:6],
        values[6:7]
    ]

    biases = [
        values[7],
        values[8],
        values[9]
    ]

    print("Trained parameters loaded successfully!")


# ============================================
# 16. MAIN PROGRAM
# ============================================

if __name__ == "__main__":

    print("================================")
    print("4-LAYER NEURAL NETWORK")
    print("================================")

    print("Architecture: 2 -> 3 -> 3 -> 1")
    print("Total layers: 4")
    print("Total weights: 18")
    print("Total biases: 7")

    train()

    evaluate()

    individual_gradient_check()

    complete_gradient_check()

    save_parameters()

    load_parameters()

    interactive_prediction()

    print("\n================================")
    print("PROGRAM COMPLETED")
    print("================================")
