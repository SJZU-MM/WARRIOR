""" Uncertainty modules
Reference code:
    PIENet in
    https://github.com/yalesong/pvse/blob/master/model.py
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from model.pie_model import MultiHeadSelfAttention


class UncertaintyModuleImage(nn.Module):
    #  768,512,512
    def __init__(self, d_in, d_out, d_h):
        super().__init__()

        self.attention = MultiHeadSelfAttention(1, d_in, d_h)

        self.fc = nn.Linear(d_in, d_out)
        # 768--->512
        self.sigmoid = nn.Sigmoid()
        self.init_weights()
        # print("in",d_in)
        # print("d_out",d_out)
        # 768,512

        self.fc2 = nn.Linear(d_in, d_out)
        # 2048--->1024
        self.embed_dim = d_in
        self.bate = nn.Parameter(torch.tensor(0.5))

        # scale = d_out ** -0.5
        # self.proj = nn.Parameter(scale * torch.randn(d_out, d_out))

    def init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, out, x, pad_mask=None):
        bate = torch.clamp(self.bate, min=0.0, max=1.0)

        #  out [10,768] out_7x7[10,12,768]
        residual, attn = self.attention(x, pad_mask)
        # residual [10,768]  attn[10,12,1]
        # print("out",out.shape)
        # out= out.unsqueeze(2)
        # residual=residual.unsqueeze(2)
        # out=torch.cat((out,residual),dim=2)
        # out=out.mean(dim=2)
        out=bate*out+(1-bate)*residual

        """
        原方法
        """
        # fc_out = self.fc2(out)
        #
        # # [10,512]
        # # print("fc_out",fc_out.shape)
        #
        # # [4,512]
        # # 相加的方法，
        #
        # out=fc_out.unsqueeze(2)
        # residual1=self.fc2(residual)
        # residual1=residual1.unsqueeze(2)
        #
        # out=torch.cat((out,residual1),dim=2)
        # out=torch.mean(out,dim=2)
        # out=self.layer_norm(out)

        # out=out @ self.proj


        # out = self.fc(residual) + fc_out
        # out = residual + out
        # fc(residual) [4,512]
        return {
            'logsigma': out,
            'attention': attn,
        }
    # logsigma [10,512]
    # attention [10,49,1]

class UncertaintyModuleText(nn.Module):
    # 512 512 512
    #  d_in=512, d_out=512, d_h=512
    def __init__(self, d_in, d_out, d_h):
        super().__init__()

        self.attention = MultiHeadSelfAttention(1, d_in, d_h)

        self.fc = nn.Linear(d_in, d_out)
        self.sigmoid = nn.Sigmoid()
        self.init_weights()


        self.embed_dim = d_out

    def init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, out, x):
        # out [10,512] wemb_out [10, 77, 512]
        residual, attn = self.attention(x)
        # # text residual:output [10,512]    attn [10,77,1]

        # 句子的表示

        out = self.fc(residual) + out

        return {
            'logsigma': out,
            'attention': attn,
        }
#     out  logsigma [10,512] 句子表示，经过注意力计算的单词级表示
#     attention attn[10,77,1]

