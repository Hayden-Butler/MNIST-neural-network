import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
import time
import copy
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':
    TRANSFORMS = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomRotation(15),  # slight aug
        transforms.Normalize((0.5,), (0.5,))
    ])

    batch_size = 16

    train = datasets.MNIST(root="data",
                           train=True,
                           transform=TRANSFORMS,
                           download=True)

    train_dl = DataLoader(train,
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=0)

    test = datasets.MNIST(root="data",
                          train=False,
                          transform=TRANSFORMS,
                          download=True)

    test_dl = DataLoader(test,
                         batch_size=batch_size,
                         shuffle=False,
                         num_workers=0)

    dataloaders = {'train': train_dl, 'test': test_dl}

    class CustomCNN(nn.Module):
        def __init__(self):
            super(CustomCNN, self).__init__()
            self.layer1 = self.ConvModule(in_features=1, out_features=32)
            self.layer2 = self.ConvModule(in_features=32, out_features=64)

            # MNIST image size = 28x28 → after 2 MaxPools → 7x7
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(7 * 7 * 64, 128),
                nn.ReLU(),
                nn.Linear(128, 10)  # 10 output classes (digits 0–9)
            )

        def ConvModule(self, in_features, out_features):
            return nn.Sequential(
                nn.Conv2d(in_channels=in_features, out_channels=out_features, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_features),
                nn.ReLU(),
                nn.MaxPool2d(2, 2)
            )

        def forward(self, x):
            x = self.layer1(x)
            x = self.layer2(x)
            return self.classifier(x)

    model = CustomCNN().to(device)

    learning_rate = 0.5
    num_epochs = 5
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    def train_model(model, dataloaders, criterion, optimizer, num_epochs):
        since = time.time()

        test_acc_history = []
        test_loss_history = []
        train_acc_history = []
        train_loss_history = []

        best_model_wts = copy.deepcopy(model.state_dict())
        best_acc = 0.0

        for epoch in range(num_epochs):
            print(f'Epoch {epoch+1}/{num_epochs}')

            for phase in ['train', 'test']:
                model.train() if phase == 'train' else model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
                    inputs, labels = inputs.to(device), labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / len(dataloaders[phase].dataset)
                epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                if phase == 'test' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

                if phase == 'test':
                    test_acc_history.append(epoch_acc.cpu().numpy())
                    test_loss_history.append(epoch_loss)
                else:
                    train_acc_history.append(epoch_acc.cpu().numpy())
                    train_loss_history.append(epoch_loss)

            print()

        time_elapsed = time.time() - since
        print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
        print(f'Best test Acc: {best_acc:.4f}')

        model.load_state_dict(best_model_wts)
        return model, {
            'train_loss': train_loss_history,
            'train_accuracy': train_acc_history,
            'test_loss': test_loss_history,
            'test_accuracy': test_acc_history
        }

    print("Number of classes:", len(train.classes))
    model, history = train_model(model, dataloaders, criterion, optimizer, num_epochs)

    # Get a single image & label from the test set
    sample_idx = random.randint(0, len(test) - 1)
    image, label = test[sample_idx]

    # Unsqueeze to add batch dimension: [1, 1, 28, 28]
    image_tensor = image.unsqueeze(0).to(device)

    # Make prediction
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output, 1)

    print(f"Actual label: {label}")
    print(f"Predicted label: {predicted.item()}")

    plt.imshow(image.squeeze(), cmap='gray')
    plt.title(f"Actual: {label} | Predicted: {predicted.item()}")
    plt.axis('off')
    plt.show()

    # Plot loss
    plt.figure(figsize=(8, 5))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['test_loss'], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()
