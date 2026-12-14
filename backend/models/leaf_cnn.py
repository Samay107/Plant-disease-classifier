"""Binary image classifier: one logit for visible leaf presence."""

from torch import nn


class LeafCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in [(3, 16), (16, 32), (32, 64)]:
            layers.extend([
                nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(64, 1)

    def forward(self, images):
        # Keep a batch dimension even for a single image.
        return self.classifier(self.features(images).flatten(1)).squeeze(1)
