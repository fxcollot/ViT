import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    
    def __init__(self, embedding_dim, num_heads):

        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.Normalizer = nn.LayerNorm(embedding_dim)

        self.qkv_space = nn.Linear(embedding_dim, embedding_dim * 3, bias=False)

        self.proj = nn.Linear(embedding_dim, embedding_dim)


    def forward(self, x):

        B, N, C = x.shape

        residual = x

        x = self.Normalizer(x)

        qkv = self.qkv_space(x)

        qkv = qkv.reshape(qkv.shape[0], qkv.shape[1], 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        attention_score = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        score = F.softmax(attention_score, dim=-1)

        x = score @ v

        #x = x.contiguous().view(x.shape[0], x.shape[1], -1)
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        #x = x.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.embedding_dim)

        return self.proj(x) + residual


