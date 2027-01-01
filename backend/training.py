import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from time import perf_counter, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

DS_PATH = 'data/hedgehogs'
PATH = f'{time():.0f}_hedgehog_cnn.pt'
EPOCHS = 30
DROPOUT = 0.3
LR = 0.001
DECAY = 0.0005
PATIENCE = 7
BATCH_SIZE = 64
SIZE = 4


print(f"Loading dataset: {DS_PATH}")


transform = transforms.Compose([
    transforms.ToTensor()
])

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        64,
        scale=(0.75, 1.0),
        ratio=(0.9, 1.1)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.05
    ),

    transforms.RandomGrayscale(p=0.05),

    transforms.ToTensor(),

    transforms.RandomErasing(
        p=0.2,
        scale=(0.02, 0.15)
    )
])


###########################################
##### INITIALIZING DATASETS & LOADERS #####
###########################################
print(f"INITIALIZING DATASETS & LOADERS")
start_init = perf_counter()

trainset = datasets.ImageFolder(
    root=f"{DS_PATH}/train",
    transform=train_transform
)
valset = datasets.ImageFolder(
    root=f"{DS_PATH}/val",
    transform=transform
)
testset = datasets.ImageFolder(
    root=f"{DS_PATH}/test",
    transform=transform
)

class_counts = torch.bincount(
    torch.tensor(trainset.targets)
)

class_weights = 1.0 / class_counts.float()
sample_weights = [
    class_weights[label].item()
    for label in trainset.targets
]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)


trainloader = DataLoader(
    trainset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True,
    sampler=sampler
)
valloader = DataLoader(
    valset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True
)
testloader = DataLoader(
    testset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True
)

from collections import Counter

print("Training distribution:")
print(Counter(trainset.targets))

print("Validation distribution:")
print(Counter(valset.targets))

print("Test distribution:")
print(Counter(testset.targets))

print("Class mapping:")
print(trainset.class_to_idx)

from collections import Counter

def print_distribution(dataset, name):
    counts = Counter(dataset.targets)

    print(f"\n{name}:")
    for class_name, class_idx in dataset.class_to_idx.items():
        print(f"  {class_name}: {counts[class_idx]} images")

    print(f"  Total: {len(dataset)} images")


print_distribution(trainset, "Training")
print_distribution(valset, "Validation")
print_distribution(testset, "Test")

###########################
##### MODEL STRUCTURE #####
###########################

class HedgehogCNN(nn.Module):
    def __init__(self):
        super().__init__()                              # 32x3x64x64
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )                                               # 32x16x64x64

        self.bn1 = nn.BatchNorm2d(16)

        self.relu1 = nn.ReLU()
                                     
        self.pool1 = nn.MaxPool2d(kernel_size=2)        # 32x16x32x32

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )                                               # 32x32x32x32

        self.bn2 = nn.BatchNorm2d(32)

        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )                                               # 32x64x64x64

        self.bn3 = nn.BatchNorm2d(16)

        self.relu3= nn.ReLU()
                                        
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.avgpool = nn.AdaptiveAvgPool2d((SIZE, SIZE)) 

        self.flatten = nn.Flatten()                     # 32x(32*4*4=512)

        self.linear1 = nn.Linear(32*SIZE*SIZE, 64)          # 32x64

        self.dropout = nn.Dropout(p=DROPOUT)

        self.relu4 = nn.ReLU()

        self.linear2 = nn.Linear(64, 2)                 # 32x2

    def forward(self,x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.dropout(x)
        x = self.relu3(x)
        x = self.linear2(x)
        return x



print("Initializing and testing model...")
net = HedgehogCNN().to(device)

print(f"Model device: {next(net.parameters()).device}")

dummy_input = torch.randn(32, 3, 64, 64).to(device)

output = net(dummy_input)

optimizer = torch.optim.Adam(
    net.parameters(),
    lr=LR,
    weight_decay=DECAY
)

criterion = nn.CrossEntropyLoss()

print(f"Initialization done in {(perf_counter() - start_init):.5f}s")
input("Press enter to start training...")

####################
##### TRAINING #####
####################

print("TRAINING START")
start_train = perf_counter()

best_val_acc = 0.0
patience = PATIENCE
epochs_without_improvement = 0

for epoch in range(EPOCHS):
    start_epoch = perf_counter()

    train_correct = 0
    train_total = 0

    # training

    net.train()

    for images, labels in trainloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = net(images)
        loss = criterion(outputs, labels)
        predicted = torch.argmax(outputs, dim=1)
        train_correct += (predicted == labels).sum().item()
        train_total += labels.size(0)
        train_accuracy = 100 * train_correct / train_total
        loss.backward()
        optimizer.step()


    # validation

    val_correct = 0
    val_total = 0
    net.eval()
    with torch.no_grad():
        for images, labels in valloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = net(images)

            predicted = outputs.argmax(dim=1)                
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)
    val_accuracy = 100 * val_correct / val_total

    if val_accuracy > best_val_acc:
        epochs_without_improvement = 0

        torch.save(
            net.state_dict(),
            f"best_{PATH}"
        )
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print(f"No improvement in last {patience} epochs. Stopping early.")
        break


    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Acc: {train_accuracy:.3f}% | Val Acc: {val_accuracy:.3f}% | Time: {(perf_counter() - start_epoch):.2f}s")

print(f"Training done in {(perf_counter() - start_train):.2f}")

print(f"Saving model to {PATH}...")
torch.save(
    net.state_dict(),
    PATH
)
print('Done.')

###################
##### TESTING #####
###################

print("Testing model...")
start_testing = perf_counter()
net.load_state_dict(torch.load(f"best_{PATH}", map_location=device))
net.eval()

test_correct = 0
test_total = 0
with torch.no_grad():
    for images, labels in testloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = net(images)
        predicted = outputs.argmax(dim=1)

        test_correct += (predicted == labels).sum().item()
        test_total += labels.size(0)

test_accuracy = 100 * test_correct / test_total


print(f"Test accuracy: {test_accuracy:.3f}%")
print(f"Testing took {(perf_counter() - start_testing):.2f}s")

print("Export model?")
choice = input("y/n >")

if choice == 'y':
    torch.save(net.state_dict(), "hedgehog.pt")