import torch.nn as nn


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
