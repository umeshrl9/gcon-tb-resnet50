import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

BACKBONES = ('resnet50',)


def build_backbone(name):
    if name == 'resnet50':
        base = models.resnet50(weights='IMAGENET1K_V1')
        extractor = nn.Sequential(*list(base.children())[:-2])         # drop avgpool + fc
        return extractor, base.fc.in_features                          # 2048 channels
    raise ValueError(f"Unsupported backbone '{name}'. Choose from {BACKBONES}.")


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        x = torch.bmm(adj, x)      
        x = self.linear(x)
        return F.relu(x)


class CoReasoningGraphBlock(nn.Module):
    def __init__(self, dim, num_layers=2):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.gcn_layers = nn.ModuleList([GraphConvLayer(dim, dim) for _ in range(num_layers)])

    def build_adjacency(self, x):
        q = self.query(x)
        k = self.key(x)
        affinity = torch.bmm(q, k.transpose(1, 2)) / (x.size(-1) ** 0.5)
        return F.softmax(affinity, dim=-1)

    def forward(self, x):
        adj = self.build_adjacency(x)
        for layer in self.gcn_layers:
            x = layer(x, adj)
        return x


class GCoN(nn.Module):
    def __init__(self, num_classes=3, backbone='resnet50', node_dim=256, gcn_layers=2):
        super().__init__()
        self.feature_extractor, backbone_out_ch = build_backbone(backbone)

        self.node_proj = nn.Conv2d(backbone_out_ch, node_dim, kernel_size=1)
        self.graph_block = CoReasoningGraphBlock(node_dim, num_layers=gcn_layers)

        self.classifier = nn.Sequential(
            nn.Linear(node_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        feat = self.feature_extractor(x)           
        feat = self.node_proj(feat)                
        nodes = feat.flatten(2).permute(0, 2, 1)   

        reasoned = self.graph_block(nodes)         
        pooled = reasoned.mean(dim=1)              
        return self.classifier(pooled)
