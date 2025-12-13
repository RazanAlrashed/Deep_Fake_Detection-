import torch
import torch.nn as nn
import timm

class FrameBackbone(nn.Module):
    def __init__(self, backbone_name="tf_efficientnet_b0", pretrained=True, out_features=512):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        in_features = self.backbone.num_features
        self.project = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
        self.out_features = out_features

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.project(feat)
        return feat

class CNN_GRU_Detector(nn.Module):
    def __init__(self, backbone_name="tf_efficientnet_b0", pretrained=True,
                 hidden_size=512, num_layers=1, bidirectional=True, dropout=0.3):
        super().__init__()
        self.frame_net = FrameBackbone(backbone_name, pretrained, out_features=hidden_size)
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=hidden_size,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True,
                          bidirectional=bidirectional,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size*(2 if bidirectional else 1), 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feats = self.frame_net(x)
        feats = feats.view(B, T, -1)
        out, _ = self.gru(feats)
        pooled = out.mean(dim=1)
        logits = self.classifier(pooled).squeeze(1)
        return logits
