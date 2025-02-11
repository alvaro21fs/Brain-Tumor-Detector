<header>
</header>

# Brain tumor detector
## Introduction
A brain tumor is an abnormal growth of cells within the brain or central spinal canal. These tumors can be classified as either benign (non-cancerous) or malignant (cancerous). Benign tumors typically grow slowly and are less likely to spread, while malignant tumors are aggressive, can spread to other parts of the brain, and pose a greater risk to health. Symptoms of a brain tumor can vary depending on its size, type, and location, often leading to headaches, seizures, cognitive changes, or neurological deficits. Early detection and treatment are crucial for managing brain tumors effectively.

# Dataset
The Kaggle dataset called "Brain Tumor MRI Dataset" has been used. It is important to mention that this dataset is divided into four categories: one for no tumor and three others for different types of tumors (class_names = ['notumor', 'meningioma', 'glioma', 'pituitary']).

Using the mentioned images, several neural network models have been trained, yielding different results that will be discussed below. Additionally, Transfer Learning via ResNet50 has been used to compare it with the proposed neural network.

## First Proposed Neural Network  
A first neural network based on convolutional and fully connected layers has been proposed. This can be found in the Jupyter notebook called "Proyecto_Convolusional_Tumor_Cerebral."  
With this neural network, the following results were obtained after training it for a total of 10 epochs (these results can be improved with further training, but for proof of concept, what has been covered in this work is sufficient).  

Let's import PyTorch.



```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
```

Transforming the Images  
The images are transformed to ensure they are in the proper format for training the neural network. This transformation typically includes resizing and normalization to improve model performance and generalization.



```python
transform = transforms.Compose([
    transforms.Resize((512, 512)),  # Redimensiona todas las imágenes a 512x512
    transforms.ToTensor(),  # Convertimos imágenes a Tensores
    transforms.Normalize((0.5,), (0.5,))  # Normalizamos con media 0.5 y desviación estándar 0.5
])
```

We obtain brain tumor data (there are three tumor categories and one category for no tumor). The images are 512x512 pixels.


```python
# Cargamos el dataset
path_train = r"C:\Users\34620\Desktop\ULPGC\Master\Primer semestre\Computacion Inteligente\TumorCerebralDatabase\Training" 
path_test = r"C:\Users\34620\Desktop\ULPGC\Master\Primer semestre\Computacion Inteligente\TumorCerebralDatabase\Testing"
train_data = datasets.ImageFolder(root=path_train, transform=transform)
test_data = datasets.ImageFolder(root=path_test, transform=transform)

# DataLoader para los conjuntos de entrenamiento y prueba
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
```

Neural networks

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        # Input image size: 3x512x512

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2)   # Input: 3 channels, Output: 32 channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)        # Max pooling with a 2x2 kernel
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)  # Input: 32 channels, Output: 64 channels
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1) # Input: 64 channels, Output: 128 channels
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1) # Input: 128 channels, Output: 256 channels
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 32 * 32, 512) # Flatten to 32x32 for the first fully connected layer
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 4) # 4 output classes         

    def forward(self, x): 
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        
        # Flatten for the linear layer
        x = x.view(-1, 256 * 32 * 32)  
        x = F.relu(self.fc1(x)) 
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)  # Output layer
        
        return x
```


```python
import torch.optim as optim

model = ConvNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```


```python

# Training
epochs = 5
for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()  # Limpiamos los gradientes
        outputs = model(images)  # Pasamos las imágenes por la red
        loss = criterion(outputs, labels)  # Calculamos la pérdida
        loss.backward()  # Backpropagation
        optimizer.step()  # Actualizamos los pesos
        
        running_loss += loss.item()
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}')
```

    Epoch 1, Loss: 0.717665958073404
    Epoch 2, Loss: 0.3360781949427393
    Epoch 3, Loss: 0.15339633321596516
    Epoch 4, Loss: 0.1013386271842238
    Epoch 5, Loss: 0.054086835586672856

Save the model trained

```python
torch.save(model.state_dict(), 'modelo_entrenado.pth')
```

Model saved


```python
# New instance for the model
model = ConvNet()  # Usa la misma clase y arquitectura que la original

#To load the trained model parameters, we use the `torch.load()` function to load the saved model and then apply `model.load_state_dict()` to restore the model's weights. This allows us to reuse the trained 
model for further predictions or evaluation without needing to retrain it.
import torch.optim as optim
model.load_state_dict(torch.load('modelo_entrenado.pth'))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

    C:\Users\34620\AppData\Local\Temp\ipykernel_11660\3172320796.py:6: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
      model.load_state_dict(torch.load('modelo_entrenado.pth'))



```python
correct = 0
total = 0
with torch.no_grad():  # With no grad for the testing
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the model on the 1000 test images: {100 * correct / total}%')
```

    Accuracy of the model on the 10000 test images: 91.38062547673532%


Second training


```python
# Training
epochs = 5
for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()  # Limpiamos los gradientes
        outputs = model(images)  # Pasamos las imágenes por la red
        loss = criterion(outputs, labels)  # Calculamos la pérdida
        loss.backward()  # Backpropagation
        optimizer.step()  # Actualizamos los pesos
        
        running_loss += loss.item()
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}')
```

    Epoch 1, Loss: 0.07131760312735827
    Epoch 2, Loss: 0.024409494996588264
    Epoch 3, Loss: 0.03871911710270474
    Epoch 4, Loss: 0.033330853973651146
    Epoch 5, Loss: 0.0191059767058808


Save the model


```python
torch.save(model.state_dict(), 'modelo_entrenado_2.pth')
```

```python
from collections import defaultdict

# Variable Initialization
correct = 0
total = 0
counter = 0

class_names = ['notumor', 'meningioma', 'glioma', 'pituitary']
true_positives = defaultdict(int)  # TP for each class
false_positives = defaultdict(int)  # FP for each class
false_negatives = defaultdict(int)  # FN for each class

# Change the model mode to model evaluation (testing)
model.eval()

with torch.no_grad():  #
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Iterate over each item in the batch for detailed analysis
        for label, prediction in zip(labels, predicted):
            if label == prediction:
                true_positives[class_names[label.item()]] += 1
            else:
                # False negative: the true class is `label` but it was classified as something else
                false_negatives[class_names[label.item()]] += 1
                # False positive: predicted `prediction` incorrectly
                false_positives[class_names[prediction.item()]] += 1

        counter += 1

# Results
accuracy = 100 * correct / total
print(f'Accuracy of the model on the {counter} test batches: {accuracy:.2f}%')

# Detailed report
print("\nDetailed Analysis:")
for class_name in class_names:
    tp = true_positives[class_name]
    fp = false_positives[class_name]
    fn = false_negatives[class_name]
    print(f"Class: {class_name}")
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    if tp + fn > 0:
        print(f"  Sensitivity (Recall): {tp / (tp + fn):.2f}")
    if tp + fp > 0:
        print(f"  Precision: {tp / (tp + fp):.2f}")
    print()


    Accuracy of the model on the 21 test batches: 95.73%
    
    Detailed Analysis:
    Class: notumor
      True Positives: 270
      False Positives: 10
      False Negatives: 30
      Sensitivity (Recall): 0.90
      Precision: 0.96
    
    Class: meningioma
      True Positives: 285
      False Positives: 30
      False Negatives: 21
      Sensitivity (Recall): 0.93
      Precision: 0.90
    
    Class: glioma
      True Positives: 404
      False Positives: 11
      False Negatives: 1
      Sensitivity (Recall): 1.00
      Precision: 0.97
    
    Class: pituitary
      True Positives: 296
      False Positives: 5
      False Negatives: 4
      Sensitivity (Recall): 0.99
      Precision: 0.98
```
Below is the confusion matrix:
![image](https://github.com/user-attachments/assets/190b8431-d21c-4414-abbf-e90971a03fb6)


## Second Neural Network proposed
## Transfer Learning with ResNet50

For this network, Transfer Learning has been used with the ResNet50 residual network. We froze all the layers of the pre-trained ResNet50 and added several fully connected layers at the end so that the output is a classification between the four mentioned classes.  
The following results were obtained with this neural network after training it for a total of 20 epochs (these results can be improved with further training, but for proof of concept, the results presented in this work are sufficient). It is worth mentioning that we performed double the epochs, yet it took less time than the first neural network. However, as will be seen below, the results did not improve immediately. This may be because, as it is a very specific problem, ResNet50 has not been trained for this task or anything similar.

```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision import models
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Transformations for resizing and normalizing
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to 224x224 since ResNet was trained with images of this size
    transforms.ToTensor(),         # Convert to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize like ImageNet (used in ResNet50)
])

# Load the dataset
path_train = r"C:\Users\34620\Desktop\ULPGC\Master\First semester\Computational Intelligence\BrainTumorDatabase\Training" 
path_test = r"C:\Users\34620\Desktop\ULPGC\Master\First semester\Computational Intelligence\BrainTumorDatabase\Testing"
train_data = datasets.ImageFolder(root=path_train, transform=transform)
test_data = datasets.ImageFolder(root=path_test, transform=transform)

# DataLoader for training and testing sets
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# Load the pre-trained ResNet50
resnet50 = models.resnet50(pretrained=True)

# Freeze the base layers so they are not trained
for param in resnet50.parameters():
    param.requires_grad = False


    c:\Users\34620\AppData\Local\Programs\Python\Python312\Lib\site-packages\torchvision\models\_utils.py:208: UserWarning: The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.
      warnings.warn(
    c:\Users\34620\AppData\Local\Programs\Python\Python312\Lib\site-packages\torchvision\models\_utils.py:223: UserWarning: Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future. The current behavior is equivalent to passing `weights=ResNet50_Weights.IMAGENET1K_V1`. You can also use `weights=ResNet50_Weights.DEFAULT` to get the most up-to-date weights.
      warnings.warn(msg)
```


```python
# Number of classes in your case
num_classes = 4

# Redefine the network head
resnet50.fc = nn.Sequential(
    nn.Linear(2048, 512),  # First fully connected layer
    nn.ReLU(),
    nn.Dropout(0.3),       # Regularization
    nn.Linear(512, 128),   # Second fully connected layer
    nn.ReLU(),
    nn.Dropout(0.3),       # Regularization
    nn.Linear(128, num_classes)  # Last fully connected layer (output)
)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()  # For multi-class classification
optimizer = torch.optim.Adam(resnet50.fc.parameters(), lr=0.001)  # Train only the new head

# Use GPU if possible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet50 = resnet50.to(device)
num_epochs = 10
# Training loop (simplified)
for epoch in range(num_epochs):
    resnet50.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = resnet50(inputs)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader)}")


```

    Epoch 1/10, Loss: 0.2463457537346712
    Epoch 2/10, Loss: 0.2433420174115197
    Epoch 3/10, Loss: 0.2212900943513023
    Epoch 4/10, Loss: 0.24149440888669238
    Epoch 5/10, Loss: 0.21729355053611973
    Epoch 6/10, Loss: 0.24481187840954885
    Epoch 7/10, Loss: 0.20715328888686677
    Epoch 8/10, Loss: 0.2256240935153302
    Epoch 9/10, Loss: 0.20894938662606577
    Epoch 10/10, Loss: 0.21736109321260585


## Model Evaluation

```python
from collections import defaultdict

# Variable Initialization
correct = 0
total = 0
counter = 0

# Class definitions
class_names = ['notumor', 'meningioma', 'glioma', 'pituitary']

# Initialization of class-specific counters
true_positives = defaultdict(int)  # TP for each class
false_positives = defaultdict(int)  # FP for each class
false_negatives = defaultdict(int)  # FN for each class

# Change the model to evaluation mode
resnet50.eval()

# Device setup (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet50.to(device)

with torch.no_grad():  # No need to compute gradients during evaluation
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)  # Move to device

        outputs = resnet50(images)
        _, predicted = torch.max(outputs.data, 1)  # Predictions

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Iterate over each element in the batch for detailed analysis
        for label, prediction in zip(labels, predicted):
            if label == prediction:
                true_positives[label.item()] += 1
            else:
                # False negative: the true class is `label` but it was classified as something else
                false_negatives[label.item()] += 1
                # False positive: predicted `prediction` incorrectly
                false_positives[prediction.item()] += 1

        counter += 1

# Results
accuracy = 100 * correct / total
print(f'Accuracy of the model on the {counter} test batches: {accuracy:.2f}%')

# Detailed report
print("\nDetailed Analysis:")
for idx, class_name in enumerate(class_names):
    tp = true_positives[idx]
    fp = false_positives[idx]
    fn = false_negatives[idx]

    print(f"Class: {class_name}")
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")

    # Calculating metrics with zero division handling
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"  Sensitivity (Recall): {sensitivity:.2f}")
    print(f"  Precision: {precision:.2f}")
    print()

Accuracy of the model on the 41 test batches: 91.38%

Detailed Analysis:
Class: notumor
  True Positives: 255
  False Positives: 21
  False Negatives: 45
  Sensitivity (Recall): 0.85
  Precision: 0.92

Class: meningioma
  True Positives: 246
  False Positives: 49
  False Negatives: 60
  Sensitivity (Recall): 0.80
  Precision: 0.83

Class: glioma
  True Positives: 405
  False Positives: 31
  False Negatives: 0
  Sensitivity (Recall): 1.00
  Precision: 0.93

Class: pituitary
  True Positives: 292
  False Positives: 12
  False Negatives: 8
  Sensitivity (Recall): 0.97
  Precision: 0.96
torch.save(resnet50.state_dict(), 'resnet50_brain_tumor_1.pth')  # Save the model
# Load the model
torch.load('resnet50_brain_tumor_1.pth')

```
It can be observed that the results with this network, after performing more epochs of training, do not surpass the proposed one. However, the execution time per epoch of this network is much lower than the first one, as previously mentioned. Below is the confusion matrix:
![image](https://github.com/user-attachments/assets/248593ba-78d1-4186-916b-e51119366c12)


