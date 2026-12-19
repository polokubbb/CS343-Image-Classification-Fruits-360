# CS343-Image-Classification-Fruits-360
Comparing four models for image classification on the Fruits-360 dataset: Logistic Regression, a feedforward network (FNN), a small CNN, and a transfer-learning ResNet-18 (PyTorch). Course project for CS343, Thammasat University.
## Data
Fruits-360 (Kaggle: `moltean/fruits`), 100x100 images
135,071 images, 257 classes (fruit and vegetable varieties), roughly balanced
Images resized to 224x224; stratification not applied
Random split of the Training folder: 70% train / 15% validation / 15% test
The dataset is not included in this repo. Download it from Kaggle.
## Approach
1. Preprocessing: resize to 224x224, convert to tensors, batch size 32
2. EDA: sample image grid, class distribution (top 30 classes)
3. Models (10 epochs each, Adam, lr 0.001, cross-entropy loss):
   - Logistic Regression (single linear layer on flattened pixels)
   - FNN (512-128 hidden layers)
   - CNN (3 conv blocks + 2 dense layers)
   - ResNet-18 pretrained on ImageNet, backbone frozen, new final layer trained
4. Evaluation: accuracy and macro precision/recall/F1 on the held-out test split, confusion matrices
5. Explainability: Grad-CAM heatmaps on the ResNet-18's last convolutional layer
