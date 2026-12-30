# From-Scratch Neural Network for Cat Image Reconstruction

## Project Overview

This project implements a fully connected autoencoder neural network from scratch using Python. It learns to reconstruct grayscale cat images: the input image is converted into normalized pixel values, passed through a hidden layer, and reconstructed at the output.

The main learning objective is to understand the internal steps of a neural network without using pre-built deep-learning frameworks such as TensorFlow, PyTorch, or Keras.

> This is an image-reconstruction project, not a cat-versus-dog classification system.

## Dataset

- 609 cat images
- 80% training split: 487 images
- 20% testing split: 122 images
- Images converted to grayscale and pixel values normalized to the range 0–1
- Two image resolutions were explored: 16 × 16 and 24 × 24

The original image dataset and processed text datasets are not included in this repository. Prepare your own dataset in the folder structure expected by the preprocessing scripts before running the autoencoders.

## Network and Learning Methods

The project uses a fully connected autoencoder with one hidden layer.

| Experiment | Input layer | Hidden layer | Output layer | Trainable parameters |
|---|---:|---:|---:|---:|
| 16 × 16, 64 hidden neurons | 256 | 64 | 256 | 33,088 |
| 16 × 16, 128 hidden neurons | 256 | 128 | 256 | 65,920 |
| 24 × 24, 128 hidden neurons | 576 | 128 | 576 | 148,160 |

Implemented manually in Python:

- Weight and bias initialization
- Forward propagation
- ReLU activation in the hidden layer
- Sigmoid activation in the output layer
- Mean Squared Error (MSE) reconstruction loss
- Backpropagation
- Gradient-descent weight and bias updates
- Training, testing, model saving, and image reconstruction

## Technologies

- **Python** — main programming language and neural-network implementation
- **Pillow (PIL)** — grayscale conversion, resizing, pixel extraction, and image generation
- **random** — weight initialization and dataset shuffling
- **math** — exponential calculation used by the sigmoid function
- **pickle** — saving and loading model parameters
- **pathlib** — working with image and folder paths in preprocessing

No TensorFlow, PyTorch, Keras, or NumPy is used for the neural-network calculations. Pillow is used only for image processing.

## Experimental Results

The following results were obtained from the completed experiments:

| Experiment | Training loss | Testing loss |
|---|---:|---:|
| 16 × 16, 64 hidden neurons | 0.011227 | 0.014268 |
| 16 × 16, 128 hidden neurons | **0.009570** | **0.012309** |
| 24 × 24, 128 hidden neurons | 0.014025 | 0.017886 |

The 16 × 16 model with 128 hidden neurons achieved the lowest testing loss in these experiments. The reconstructed images still lose some fine visual details and appear blurry; increasing image resolution did not automatically improve reconstruction quality with the tested hidden-layer size.

## Project Files

| File | Purpose |
|---|---|
| `image_preprocessing.py` | Demonstrates preprocessing of an image into pixel values |
| `prepare_cat_dataset.py` | Prepares the 16 × 16 processed dataset |
| `cat_autoencoder.py` | Original 16 × 16 training implementation |
| `cat_autoencoder_complete.py` | Combined 16 × 16 training, testing, saving, and visualization program |
| `prepare_cat_dataset_24.py` | Prepares the 24 × 24 processed dataset, if included in the local project |
| `cat_autoencoder_24.py` | 24 × 24 training, testing, saving, and visualization program |
| `visualize_cat.py` | Loads a saved 16 × 16 model and creates reconstruction images |
| `neural_network.py`, `predict_only.py` | Separate small from-scratch neural-network demonstration scripts |

Generated PNG images in the repository show examples of original and reconstructed images. Trained model files (`.pkl`), image datasets, and processed dataset text files are excluded from Git by `.gitignore` and must be generated locally.

## Requirements

- Python 3
- Pillow

Install Pillow:

```bash
pip install Pillow
```

## Running the Experiments

### 16 × 16 experiment

1. Place the source cat images in the folder structure expected by `prepare_cat_dataset.py`.
2. Generate the processed dataset:

   ```bash
   python prepare_cat_dataset.py
   ```

3. Run the combined autoencoder:

   ```bash
   python cat_autoencoder_complete.py
   ```

### 24 × 24 experiment

1. Place the source cat images in the folder structure expected by `prepare_cat_dataset_24.py`.
2. Generate the 24 × 24 processed dataset:

   ```bash
   python prepare_cat_dataset_24.py
   ```

3. Run the 24 × 24 autoencoder:

   ```bash
   python cat_autoencoder_24.py
   ```

The programs save trained model parameters and generate original/reconstructed PNG images in the project folder. The dataset and model files are ignored by Git in this repository configuration.

## Limitations

- Images are reduced to small grayscale resolutions, so fine details are lost during preprocessing.
- The fully connected architecture uses a relatively small hidden representation.
- Reconstructed images are blurry and do not perfectly preserve the original cat features.
- Results are limited to the dataset and configurations tested in this project.

## Project Objective

The project provides a hands-on demonstration of how a neural network can learn an image-reconstruction task through manually implemented forward propagation, loss calculation, backpropagation, and gradient descent using basic Python.
