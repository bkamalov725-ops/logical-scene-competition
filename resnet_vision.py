"""ResNet-18 attribute classifier for contour-derived competition object crops.

The network is initialized from scratch. It downloads no weights and keeps the
same RGB/mask, optional geometry channels and attribute heads as PatchCNN.
"""

from torch import nn
from torchvision.models import resnet18

from cnn_vision import CLASSES, GEOMETRY_DIM, PatchCNN


class ResNet18PatchCNN(PatchCNN):
    def __init__(self, width, center, scale, geometry_channels=False):
        # Reuse the exact geometry preprocessing in PatchCNN.forward.
        super().__init__(width, center, scale, geometry_channels)
        encoder = resnet18(weights=None)
        # Preserve contours in 48x48 crops instead of reducing them immediately
        # with the ImageNet 7x7/stride-2 stem and max-pooling.
        encoder.conv1 = nn.Conv2d(
            7 if geometry_channels else 4, 64, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        encoder.maxpool = nn.Identity()
        encoder.fc = nn.Identity()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(512 + GEOMETRY_DIM, 96), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(96, sum(map(len, CLASSES.values()))),
        )
