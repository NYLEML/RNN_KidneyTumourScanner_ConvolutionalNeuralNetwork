# 1) DATA PREPROCESSING

# All the imports
import os
import nibabel as nib
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn.functional as F


# Defined a custom dataset class for my KiTS19 directory
class KiTS19Dataset(Dataset):
    def __init__(self, base_path, cases, transform=None, target_size=(128, 128)):
        self.base_path = base_path
        self.cases = cases
        self.transform = transform
        self.target_size = target_size

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]
        image_path = os.path.join(self.base_path, case, 'imaging.nii.gz')
        segmentation_path = os.path.join(self.base_path, case, 'segmentation.nii.gz')

        # Load the image and segmentation data
        img = nib.load(image_path).get_fdata()
        seg = nib.load(segmentation_path).get_fdata()

        # Selecting a 2D slice
        slice_index = img.shape[2] // 2
        image_slice = img[:, :, slice_index]
        seg_slice = seg[:, :, slice_index]

        # Resize all the 2D slices to the target size
        resize_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.target_size),
            transforms.ToTensor()
        ])

        image_slice = resize_transform(image_slice)
        seg_slice = resize_transform(seg_slice)

        if self.transform:
            image_slice = self.transform(image_slice)

        return image_slice, seg_slice


base_path = 'kits19/data'

# List all kidney images or "cases" in the dataset
cases = [f'case_{i:05d}' for i in range(210)]  # KiTS19 has 210 cases

# Defined transformations
transform = transforms.Compose([
    transforms.Normalize((0.5,), (0.5,))
])

# Create the dataset and store it in a variable
kits19_dataset = KiTS19Dataset(base_path=base_path, cases=cases, transform=transform,
                               target_size=(128, 128))

# extract the first image and its corresponding label, storing it into variables respectively
image, label = kits19_dataset[0]

# configure an extra dimension for the image to help with convolution:
# before unsqueeze, the shape of the image would be [1, 128, 128]
# this represents the following: first entry = number of channels (grayscale image = 1)
# second and third entries that are both 128 represent height and width of the image respectively
# first entry after unsqueeze(0) is the new dimension added
image_tensor = image.unsqueeze(0)  # Shape: [1, 1, 128, 128]

# All 2D filters
gaussian_filter = torch.tensor([[1, 2, 1],
                                [2, 4, 2],
                                [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 16

sobel_filter_x = torch.tensor([[-1, 0, 1],
                               [-2, 0, 2],
                               [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)

sobel_filter_y = torch.tensor([[-1, -2, -1],
                               [0, 0, 0],
                               [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

sharpen_filter = torch.tensor([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)

# Apply filters using convolution
gaussian_filtered = F.conv2d(image_tensor, gaussian_filter, padding=1)
sobel_filtered_x = F.conv2d(image_tensor, sobel_filter_x, padding=1)
sobel_filtered_y = F.conv2d(image_tensor, sobel_filter_y, padding=1)
sharpened = F.conv2d(image_tensor, sharpen_filter, padding=1)


# Convert tensors to images for the purpose of visualization
def tensor_to_image(tensor):
    """returns the tensor after reomving the barch and channel dimensions"""
    tensor = tensor.squeeze(0)  # Remove the batch dimension
    tensor = tensor.squeeze(0)  # Remove the channel dimension
    tensor = tensor.numpy()
    return tensor


# Display original and filtered images:
plt.figure(figsize=(12, 10))

plt.subplot(2, 3, 1)
plt.title('Original Image')
plt.imshow(image.squeeze(), cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.title('Gaussian Filtered')
plt.imshow(tensor_to_image(gaussian_filtered), cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.title('Sobel Filter X')
plt.imshow(tensor_to_image(sobel_filtered_x), cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.title('Sobel Filter Y')
plt.imshow(tensor_to_image(sobel_filtered_y), cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.title('Sharpened Image')
plt.imshow(tensor_to_image(sharpened), cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()

# Define transformations for the dataset
transform = transforms.Compose([
    transforms.Normalize((0.5,), (0.5,))  # Normalize images; adjust mean and std as necessary
])

# Load the dataset
base_path = 'kits19/data'  # Path to your KiTS19 data directory

# List all kidneys or "cases" in the dataset
cases = [f'case_{i:05d}' for i in range(210)]  # KiTS19 has 210 cases

# Split into training and testing sets
# total cases = 210, I split this up accordingly:
train_cases = cases[:168]  # First 168 cases for training
test_cases = cases[168:]  # Remaining 42 cases for testing

# Create the dataset variables
trainset = KiTS19Dataset(base_path=base_path, cases=train_cases, transform=transform,
                         target_size=(128, 128))
testset = KiTS19Dataset(base_path=base_path, cases=test_cases, transform=transform,
                        target_size=(128, 128))

# Create data loaders
trainloader = DataLoader(trainset, batch_size=4, shuffle=True)
testloader = DataLoader(testset, batch_size=4, shuffle=False)


# 2) MODEL ARCHITECTURE:
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # First convolutional layer with padding
        self.conv1 = nn.Conv2d(1, 5, 5, padding=2)  # 5x5 kernel, padding=2 to keep the size 128x128
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)  # 2x2 kernel size, 2x2 stride
        # Second convolutional layer with padding
        self.conv2 = nn.Conv2d(5, 1, 5, padding=2)  # 5x5 kernel, padding=2 to keep the size 64x64
        # layer that restores image size after pooling
        self.upsample = nn.ConvTranspose2d(1, 1, kernel_size=2,
                                           stride=2)  # output should be 128x128

    def forward(self, x):
        x = self.pool(torch.sigmoid(self.conv1(x)))
        conv1_feature_maps = x  # Store the feature maps from the first conv layer into a variable
        x = torch.sigmoid(self.conv2(x))
        x = self.upsample(x)
        return x, conv1_feature_maps


sample_image, _ = next(iter(testloader))
sample_image = sample_image[0].unsqueeze(
    0)  # Use the first image from the batch and add a batch dimension

net = CNN()

# Used Binary Cross Entropy with Logits Loss for binary segmentation
# a loss function designed for binary classificaton tasks, making the output either 0 or 1
criterion = nn.BCEWithLogitsLoss()

# Use optimizer for the learning rate
# found that a learning rate of 0.01 gave better results
optimizer = optim.Adam(net.parameters(), lr=0.01)

# Training model on multiple epochs to improve results
for epoch in range(2):
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        optimizer.zero_grad()

        outputs, _ = net(inputs)

        # This ensures the labels are in the correct format for the loss function
        labels = labels.float()

        # Calculates the loss
        loss = criterion(outputs, labels)

        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        # Prints loss statistics for every 10 batches
        running_loss += loss.item()
        if i % 10 == 9:
            print(f'Epoch [{epoch + 1}], Batch [{i + 1}], Loss: {running_loss / 10:.4f}')
            running_loss = 0.0

print('Finished Training')

# Evaluate the model on the test set and print the accuracy of the network on the test images:
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in testloader:
        outputs, _ = net(inputs)
        predicted = torch.sigmoid(outputs) > 0.5
        total += labels.numel()
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the test images: {100 * correct / total:.2f} %')


# Visualize the intermediate images at each layer:
def visualize_feature_maps(model, input_image):
    model.eval() 
    with torch.no_grad():
        output, conv1_feature_maps = model(input_image)

    conv1_feature_maps = conv1_feature_maps.cpu().numpy()

    # Plot the feature maps
    fig, axes = plt.subplots(nrows=1, ncols=5, figsize=(15, 15))
    fig.suptitle('Feature Maps after conv1')
    for i in range(5):
        axes[i].imshow(conv1_feature_maps[0, i, :, :], cmap='gray')
        axes[i].axis('off')
    plt.show()


# Get a single sample image from the test set
sample_image, _ = next(iter(testloader))
sample_image = sample_image[1].unsqueeze(0)  # Add batch dimension
# Visualize the feature maps for the sample image
visualize_feature_maps(net, sample_image)
