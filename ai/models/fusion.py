import torch
import torch.nn as nn

class FusionNet(nn.Module):
    def __init__(self, input_size=5):
        """
        Feature Fusion Model.
        Inputs:
        1. Swin Transformer Probability (Video)
        2. MesoNet Probability (Video)
        3. Audio Classifier Probability (Audio)
        4. rPPG Signal Confidence (Physiological)
        5. Heuristic Score (Behavioral)
        """
        super(FusionNet, self).__init__()
        
        self.fc1 = nn.Linear(input_size, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return self.sigmoid(x)
