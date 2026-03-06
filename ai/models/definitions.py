import torch
import torch.nn as nn
import torch.nn.functional as F

class VeritasCNN(nn.Module):
    """
    CNN for detecting spatial artifacts in frames.
    Input: (B, 3, 224, 224)
    Output: (B, 2) -> [Real, Fake]
    """
    def __init__(self):
        super(VeritasCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 28 * 28)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TemporalTransformer(nn.Module):
    """
    Transformer for analyzing sequence coherence (e.g., rPPG, blinking).
    Input: (B, SeqLen, Features)
    Output: (B, SeqLen, 1) -> Probability of being real per frame
    """
    def __init__(self, input_dim=128, nhead=4, num_layers=2):
        super(TemporalTransformer, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(input_dim, 1) # Probability

    def forward(self, src):
        output = self.transformer_encoder(src)
        prob = torch.sigmoid(self.fc(output))
        return prob
