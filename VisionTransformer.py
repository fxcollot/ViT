import torch
import torch.nn as nn

from patchEmbedder import PatchEmbedder
from ViTBlock import ViTBlock

class VisionTransformer(nn.Module):

    def __init__(self, patch_size=16, image_size=224, in_channels=3, embedding_dim=768, num_heads=12, n_layers=12, n_classes=1000):
        super().__init__()

        self.patch_embedder = PatchEmbedder(patch_size, image_size, in_channels, embedding_dim)

        self.blocks = nn.ModuleList([
            ViTBlock(embedding_dim, num_heads) for _ in range(n_layers)
        ])

        self.normalizer = nn.LayerNorm(embedding_dim)
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):

        x = self.patch_embedder(x)

        for block in self.blocks:
            x = block(x)

        cls_token = x[:, 0]
        cls_token = self.normalizer(cls_token)

        return self.classifier(cls_token)