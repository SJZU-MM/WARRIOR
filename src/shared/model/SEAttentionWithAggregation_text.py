import torch
import torch.nn as nn
import torch.nn.functional as F

class SEAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, t, c = x.size()
        y = self.avg_pool(x.permute(0, 2, 1)).view(b, c)
        y = self.fc(y).view(b, 1, c)
        attention = x * y.expand_as(x)
        return attention

class SEAttentionWithAggregation_text(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEAttentionWithAggregation_text, self).__init__()
        self.se_attention = SEAttention(channel, reduction)

    def forward(self, x):
        attention = self.se_attention(x)
        aggregated = attention.sum(dim=1, keepdim=True)
        return aggregated

