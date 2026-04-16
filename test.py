import torch
from VisionTransformer import VisionTransformer

print(f"Is CUDA available? {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")


# Create a dummy image (Batch size 1, 3 channels, 224x224)
img = torch.randn(1, 3, 224, 224)

# Initialize your model
model = VisionTransformer(n_classes=10) # 10 classes (like CIFAR-10)

# Pass image through
output = model(img)

print(f"Input Shape: {img.shape}")
print(f"Output Shape: {output.shape}") 
# Expected Output Shape: torch.Size([1, 10])