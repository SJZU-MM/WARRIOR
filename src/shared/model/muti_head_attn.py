from math import sqrt
import torch
import torch.nn as nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = config.n_head
        self.num_layers = config.n_layer
        self.dim_q = config.hidden_dim
        self.dim_k = config.hidden_dim
        self.dim_v = config.hidden_dim
        self.dim_head = config.hidden_dim // config.n_head

        # 创建多层自注意力层
        self.layers = nn.ModuleList([
            SelfAttentionLayer(self.num_heads, self.dim_q, self.dim_k, self.dim_v, self.dim_head)
            for _ in range(self.num_layers)
        ])

    def forward(self, x):
        attentions = []
        for layer in self.layers:
            x, att = layer(x)
            attentions.append(att)
        return x, attentions

class SelfAttentionLayer(nn.Module):
    def __init__(self, num_heads, dim_q, dim_k, dim_v, dim_head):
        super(SelfAttentionLayer, self).__init__()
        self.num_heads = num_heads
        self.dim_q = dim_q
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.dim_head = dim_head

        self.linear_q = nn.Linear(self.dim_q, self.dim_k, bias=False)
        self.linear_k = nn.Linear(self.dim_q, self.dim_k, bias=False)
        self.linear_v = nn.Linear(self.dim_q, self.dim_v, bias=False)
        self._norm_fact = 1 / sqrt(self.dim_head)

        # 线性变换，将多头注意力结果映射到原始维度
        self.linear_out = nn.Linear(self.num_heads * self.dim_head, self.dim_q, bias=False)

    def forward(self, x):
        batch, n, dim_q = x.shape
        assert dim_q == self.dim_q

        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        # 分割成多个头
        q = q.view(batch, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  # batch, num_heads, n, dim_head
        k = k.view(batch, n, self.num_heads, self.dim_head).permute(0, 2, 3, 1)  # batch, num_heads, dim_head, n
        v = v.view(batch, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  # batch, num_heads, n, dim_head

        # 计算多头注意力
        dist = torch.matmul(q, k) * self._norm_fact


        dist = torch.softmax(dist, dim=-1)
        # print("===================soft dist0=================================",dist)

        att = torch.matmul(dist, v)

        # 合并多个头的结果
        att = att.permute(0, 2, 1, 3).contiguous().view(batch, n, -1)  # batch, n, num_heads * dim_head

        # 线性变换
        att = self.linear_out(att)

        return att, dist

# Example configuration class
# class Config:
#     def __init__(self, hidden_dim, num_heads, num_layers):
#         self.hidden_dim = hidden_dim
#         self.num_heads = num_heads
#         self.num_layers = num_layers
#
# # Usage
# config = Config(hidden_dim=64, num_heads=8, num_layers=3)
# model = MultiHeadSelfAttention(config)
