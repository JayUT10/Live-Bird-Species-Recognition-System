"""
TinyML Bird Sound Classification Model
Input  : (1, 128, 216)  — raw dB mel spectrogram
Output : 10 bird species classes
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2D + BatchNorm + ReLU (+ optional MaxPool)."""

    def __init__(self, in_ch, out_ch, kernel=3, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BirdTinyML(nn.Module):
    """
    Architecture:
      Input            (1,  128, 216)
      ConvBlock-32     (32,  64, 108)   Conv+BN+ReLU+Pool
      ConvBlock-64     (64,  32,  54)   Conv+BN+ReLU+Pool
      ConvBlock-128   (128,  16,  27)   Conv+BN+ReLU+Pool
      ConvBlock-256   (256,  16,  27)   Conv+BN+ReLU  (no pool)
      AdaptiveAvgPool (256,   4,   4)
      Flatten          4096
      FC+ReLU+Drop      512
      FC+ReLU+Drop      256
      FC (output)        10
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.conv1 = ConvBlock(1,   32, pool=True)
        self.conv2 = ConvBlock(32,  64, pool=True)
        self.conv3 = ConvBlock(64, 128, pool=True)
        self.conv4 = ConvBlock(128, 256, pool=False)   # no pool

        self.gap = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)   # (B, 32,  64, 108)
        x = self.conv2(x)   # (B, 64,  32,  54)
        x = self.conv3(x)   # (B,128,  16,  27)
        x = self.conv4(x)   # (B,256,  16,  27)
        x = self.gap(x)     # (B,256,   4,   4)
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = BirdTinyML(num_classes=10)
    x     = torch.randn(2, 1, 128, 216)
    out   = model(x)
    print(f"Input  : {tuple(x.shape)}")
    print(f"Output : {tuple(out.shape)}")
    print(f"Params : {model.count_parameters():,}")
