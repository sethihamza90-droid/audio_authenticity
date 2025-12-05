# batch norm stabilises training, dropout prevents overfitting on small dataset
import torch
import torch.nn as nn


class AudioAuthenticityNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = x.unsqueeze(1)      # (batch, 1, 116, 216)
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = AudioAuthenticityNet()
    dummy = torch.randn(8, 116, 216)
    out   = model(dummy)
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")
    print(f"Params : {sum(p.numel() for p in model.parameters()):,}")