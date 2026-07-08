# Task 3: Handwritten Character Recognition

## Objective
Identify handwritten digits (0 to 9) from image data using deep learning.

## Dataset Description (`mnist_subset.csv`)
A subset of 10,000 samples was extracted from the classic MNIST dataset (70,000 samples).
- **Features**: 784 numerical features corresponding to flattened 28x28 grayscale pixel intensities normalized between 0 and 1.
- **Target (label)**: Integers 0 to 9 representing the handwritten digits.

## Model Architecture (CNN)
We implemented a Convolutional Neural Network (CNN) in PyTorch with the following layers:
1. **Convolutional Layer 1**: Conv2d(1 -> 16 filters, kernel_size=3), ReLU activation, MaxPool2d(2x2).
2. **Convolutional Layer 2**: Conv2d(16 -> 32 filters, kernel_size=3), ReLU activation, MaxPool2d(2x2).
3. **Fully Connected Layer 1**: Linear(32 * 7 * 7 -> 128 nodes), ReLU activation, Dropout(25% rate).
4. **Fully Connected Layer 2 (Output)**: Linear(128 -> 10 nodes for classification).

## Training & Evaluation
The model was trained for 5 epochs using Adam optimizer and Cross-Entropy Loss:
- **Epoch 1**: Loss: 0.8746, Val Accuracy: 90.60%
- **Epoch 2**: Loss: 0.3158, Val Accuracy: 94.60%
- **Epoch 3**: Loss: 0.1934, Val Accuracy: 95.75%
- **Epoch 4**: Loss: 0.1446, Val Accuracy: 96.00%
- **Epoch 5**: Loss: 0.1079, Val Accuracy: 96.70%

Final accuracy on the test set was **96.7%**!

## Saved Outputs in `artifacts/`
- `digit_recognition_model.pth`: Saved PyTorch model state dict containing trained weights.
- `training_metrics.png`: Plot of training loss and validation accuracy across epochs.
- `confusion_matrix_cnn.png`: Confusion matrix for the digit classification results.
- `sample_predictions.png`: Grid showing 12 sample predictions from the test set.

## How to Run
1. Download and extract dataset subset:
   ```bash
   python prepare_data.py
   ```
2. Train and evaluate the CNN:
   ```bash
   python digit_recognition.py
   ```
