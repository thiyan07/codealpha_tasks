import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Define Custom PyTorch Dataset
class MNISTDataset(Dataset):
    def __init__(self, X, y):
        # Convert to numpy arrays, normalize pixel values to [0, 1]
        self.X = torch.tensor(X.values, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
        self.y = torch.tensor(y.values, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Define Simple Convolutional Neural Network (CNN)
class MNISTConvNet(nn.Module):
    def __init__(self):
        super(MNISTConvNet, self).__init__()
        self.features = nn.Sequential(
            # Input: 1 x 28 x 28
            nn.Conv2d(1, 16, kernel_size=3, padding=1), # Output: 16 x 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 16 x 14 x 14
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # Output: 32 x 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # Output: 32 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.classifier(x)
        return x

def main():
    # Setup directories
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    
    csv_path = "mnist_subset.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found! Run prepare_data.py first.")
        
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    
    X = df.drop(columns=['label'])
    y = df['label']
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    train_dataset = MNISTDataset(X_train, y_train)
    test_dataset = MNISTDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Initialize network, optimizer, and loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = MNISTConvNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 5
    train_losses = []
    val_accuracies = []
    
    print("\n--- Starting Training ---")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        # Validation evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        epoch_acc = correct / total
        val_accuracies.append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Val Accuracy: {epoch_acc*100:.2f}%")
        
    # Evaluate final model on test set
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))
    
    # 1. Plot and save Loss and Accuracy curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_losses, 'b-o', label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), [acc * 100 for acc in val_accuracies], 'g-s', label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Validation Accuracy')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(artifacts_dir / "training_metrics.png")
    plt.close()
    
    # 2. Plot and save Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - CNN Digit Recognition')
    plt.tight_layout()
    plt.savefig(artifacts_dir / "confusion_matrix_cnn.png")
    plt.close()
    
    # 3. Plot sample predictions grid
    plt.figure(figsize=(10, 6))
    test_images, test_labels = next(iter(test_loader))
    with torch.no_grad():
        outputs = model(test_images.to(device))
        _, preds = torch.max(outputs, 1)
        
    for i in range(12):
        plt.subplot(3, 4, i + 1)
        img = test_images[i].squeeze().numpy()
        pred_label = preds[i].item()
        true_label = test_labels[i].item()
        
        plt.imshow(img, cmap='gray')
        color = 'green' if pred_label == true_label else 'red'
        plt.title(f"Pred: {pred_label} (True: {true_label})", color=color, fontsize=10)
        plt.axis('off')
        
    plt.suptitle("Sample CNN Predictions (MNIST Test Set)", fontsize=14)
    plt.tight_layout()
    plt.savefig(artifacts_dir / "sample_predictions.png")
    plt.close()
    
    # Save the PyTorch Model weights and setup
    print("\nSaving trained model weights...")
    model_save_path = artifacts_dir / "digit_recognition_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"Saved PyTorch weights to {model_save_path}")

if __name__ == "__main__":
    main()
