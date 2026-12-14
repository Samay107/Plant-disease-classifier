from torch import nn


def conv_block(input_channels, output_channels, pool=False):
    layers = [
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(output_channels),
        nn.ReLU()
    ]

    if pool:
        layers.append(nn.MaxPool2d(2))

    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.layers = nn.Sequential(
            conv_block(channels, channels),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(channels)
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.layers(x) + x)


class ResidualCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = conv_block(3, 32, pool=True)
        self.conv2 = conv_block(32, 64, pool=True)

        self.res1 = ResidualBlock(64)

        self.conv3 = conv_block(64, 128, pool=True)
        self.conv4 = conv_block(128, 256, pool=True)

        self.res2 = ResidualBlock(256)

        self.pool = nn.AdaptiveAvgPool2d((2, 2))

        self.classifier = nn.Linear(256 * 2 * 2, 38)

    def forward(self, images):

        x = self.conv1(images)
        x = self.conv2(x)

        x = self.res1(x)

        x = self.conv3(x)
        x = self.conv4(x)

        x = self.res2(x)

        x = self.pool(x)
        x = x.flatten(start_dim=1)

        return self.classifier(x)