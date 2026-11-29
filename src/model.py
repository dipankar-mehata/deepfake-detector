import torch
import torch.nn as nn
import torchvision.models as models

class VisualEncoder(nn.Module):
    """Extract per-frame features using a pretrained vision backbone (EfficientNet-B0)."""
    def __init__(self, pretrained=True, embed_dim=2048):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.embed_dim = embed_dim
        in_features = base.classifier[1].in_features
        self.project = nn.Linear(in_features, embed_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.features(x)
        x = self.avgpool(x).squeeze(-1).squeeze(-1)
        x = self.project(x)
        return self.relu(x)

class AudioEncoder(nn.Module):
    """CNN for log-mel spectrogram representations."""
    def __init__(self, in_channels=1, embed_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, embed_dim)

    def forward(self, x):
        # x: (B, 1, n_mels, time_steps)
        x = self.conv(x).flatten(1)
        return self.fc(x)

class DeepFakeDetector(nn.Module):
    """Spatio-temporal model combining visual stream (Bi-LSTM) and audio stream (CNN)."""
    def __init__(self, visual_dim=2048, audio_dim=256, hidden_dim=512, num_layers=2, dropout=0.3, pretrained=True):
        super().__init__()
        self.visual_encoder = VisualEncoder(pretrained=pretrained, embed_dim=visual_dim)
        self.audio_encoder = AudioEncoder(embed_dim=audio_dim)
        self.lstm = nn.LSTM(
            input_size=visual_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + audio_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, frames, audio_spec):
        # frames: (B, N, C, H, W)  N = number of frames
        # audio_spec: (B, 1, n_mels, time_steps)
        B, N, C, H, W = frames.shape
        frames = frames.view(B * N, C, H, W)
        visual_feats = self.visual_encoder(frames)  # (B*N, visual_dim)
        visual_feats = visual_feats.view(B, N, -1)  # (B, N, visual_dim)
        lstm_out, _ = self.lstm(visual_feats)  # (B, N, hidden*2)
        lstm_feat = lstm_out[:, -1, :]  # use last hidden state
        audio_feat = self.audio_encoder(audio_spec)  # (B, audio_dim)
        fused = torch.cat([lstm_feat, audio_feat], dim=1)
        return self.classifier(self.dropout(fused)).squeeze(1)
