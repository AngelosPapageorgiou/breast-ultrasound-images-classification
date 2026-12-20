import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights,inception_v3, Inception_V3_Weights

class SimpleCNN(nn.Module):
    """A small CNN with three convolution blocks."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size = 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def get_resnet18():
    """Return a pretrained ResNet18 with a new output layer for our classes."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 2),
    )    
    return model

def get_inception_v3():
    """Return a pretrained Inception v3 with a new output layer for our classes."""
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    # remove the extra output that is only used during training
    model.aux_logits = False
    model.AuxLogits = None

    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
