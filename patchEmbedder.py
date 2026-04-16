import torch
import torch.nn as nn

class PatchEmbedder(nn.Module):

    def __init__(self, patch_size, image_size, in_channels, embedding_dim):
        super().__init__()

        self.patch_size = patch_size
        self.image_size = image_size
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=embedding_dim, kernel_size=patch_size, stride=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, embedding_dim))

    def forward(self, x):
        batch_size = x.shape[0]

        # Apply convolution to get patch embeddings
        x = self.conv(x)

        # In order to match NLP Transformer input
        x = x.flatten(2).transpose(1, 2)

        # Final class token embedding
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Position embedding
        x = x + self.pos_embedding

        return x
