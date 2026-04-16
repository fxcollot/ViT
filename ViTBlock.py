import torch
import torch.nn as nn
from MultiHeadSelfAttention import MultiHeadSelfAttention
from MultiLayerPerceptron import MultiLayerPerceptron


class ViTBlock(nn.Module):
    def __init__(self, embed_dim, n_heads):
        super().__init__()

        self.attention = MultiHeadSelfAttention(embed_dim, n_heads)
        self.mlp = MultiLayerPerceptron(embed_dim)

    def forward(self, x):

        x = self.attention(x)

        x = self.mlp(x)
        
        return x