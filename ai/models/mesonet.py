import torch
import torch.nn as nn
import torch.nn.functional as F

class Meso4(nn.Module):
    """
    MesoNet-4 Architecture by Afchar et al. (2018)
    Designed for DeepFake Detection.
    Input: (B, 3, 256, 256)
    Output: (B, 1) -> Probability of being Real (1) or Fake (0)
    """
    def __init__(self, num_classes=1):
        super(Meso4, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(8, 8, 5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm2d(8)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(8, 16, 5, padding=2, bias=False)
        self.bn3 = nn.BatchNorm2d(16)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(16, 16, 5, padding=2, bias=False)
        self.bn4 = nn.BatchNorm2d(16)
        self.pool4 = nn.MaxPool2d(4, 4)

        # Flatten: 16 * 8 * 8 (for 256x256 input) = 1024
        # Note: If input is 256x256:
        # 256 -> 128 (pool1) -> 64 (pool2) -> 32 (pool3) -> 8 (pool4)
        # 16 channels * 8 * 8 = 1024
        
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(1024, 16)
        self.fc2 = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.pool4(x)

        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return torch.sigmoid(x)
