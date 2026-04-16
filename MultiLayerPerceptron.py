import torch
import torch.nn as nn

class MultiLayerPerceptron(nn.Module):

    def __init__(self, embedding_dim, p=0.1):
        super().__init__()

        self.layer1 = nn.Linear(embedding_dim, embedding_dim * 4)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(4*embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(p)
        self.Normalizer = nn.LayerNorm(embedding_dim)
    
    def forward(self, x):
        
        residual = x

        x = self.Normalizer(x)

        x = self.layer1(x)
        x = self.dropout(x)
        x = self.gelu(x)
        x = self.layer2(x)
        x = self.dropout(x)

        return residual + x