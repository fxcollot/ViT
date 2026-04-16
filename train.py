from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from VisionTransformer import VisionTransformer
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
])

train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=2)

def train_model(model, epochs=5):
    # 1. Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    
    # 2. Learning Rate Scheduler (The "Cool Down" strategy)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # tqdm creates the progress bar you see in Colab
        loop = tqdm(enumerate(train_loader), total=len(train_loader), leave=True)
        for batch_idx, (inputs, labels) in loop:
            inputs, labels = inputs.to(device), labels.to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass & Optimize
            loss.backward()
            optimizer.step()

            # Stats
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Update the progress bar text
            loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
            loop.set_postfix(loss=running_loss/(batch_idx+1), acc=100.*correct/total)

        scheduler.step()
        torch.save(model.state_dict(), 'vit_model.pth')
        print(f"Final Epoch Acc: {100.*correct/total:.2f}%")

# Initialize and Run
model = VisionTransformer(n_classes=10).to(device)
train_model(model, epochs=10)