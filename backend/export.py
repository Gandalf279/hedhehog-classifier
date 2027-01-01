import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from time import perf_counter, time

SIZE = 4
DROPOUT = 0.6

class HedgehogCNN(nn.Module):
    def __init__(self):
        super().__init__()                              # 32x3x64x64
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )                                               # 32x16x64x64
        self.relu1 = nn.ReLU()
                                     
        self.pool1 = nn.MaxPool2d(kernel_size=2)        # 32x16x32x32

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )                                               # 32x32x32x32
        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(2)                    # 32x32x16x16

        self.avgpool = nn.AdaptiveAvgPool2d((SIZE, SIZE)) 

        self.flatten = nn.Flatten()                     # 32x(32*4*4=512)

        self.linear1 = nn.Linear(32*SIZE*SIZE, 64)          # 32x64

        self.dropout = nn.Dropout(p=DROPOUT)

        self.relu3 = nn.ReLU()

        self.linear2 = nn.Linear(64, 2)                 # 32x2

    def forward(self,x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.dropout(x)
        x = self.relu3(x)
        x = self.linear2(x)
        return x


net = HedgehogCNN()

net.load_state_dict(torch.load(f"hedgehog.pt"))

torch.save(net, "hedgehog.pt")