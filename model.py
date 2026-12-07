import torch
import torch.nn as nn
import torch.nn.functional as F


class PetEncoderCNN(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

    def forward_spatial(self, x):
        return self.features(x)

    def forward(self, x):
        fmap = self.forward_spatial(x)
        emb = self.proj(self.pool(fmap))
        return F.normalize(emb, p=2, dim=1)


class PetClassifierCosine(nn.Module):
    def __init__(self, encoder, num_classes=37, embedding_dim=128, scale=16.0):
        super().__init__()
        self.encoder = encoder
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, x):
        emb = self.encoder(x)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(emb, w_norm)


class PetClassifierSoftmax(nn.Module):
    def __init__(self, encoder, num_classes=37, embedding_dim=128):
        super().__init__()
        self.encoder = encoder
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        emb = self.encoder(x)
        return self.fc(emb)


class PetDetectorOnEncoder(nn.Module):
    def __init__(self, encoder, num_classes=37):
        super().__init__()
        self.encoder = encoder
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

        self.conv_head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )
        self.box_regressor = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid()
        )
        self.cls_head = nn.Linear(64 * 4 * 4, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            fmap = self.encoder.forward_spatial(x)
        feat = self.conv_head(fmap)
        return self.box_regressor(feat), self.cls_head(feat)
