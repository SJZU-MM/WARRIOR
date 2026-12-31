""" Polysemous Instance Embedding (PIE) module
Original code:
    https://github.com/yalesong/pvse/blob/master/model.py
"""
import numpy as np

import torch
import torch.nn as nn
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class MultiHeadSelfAttention(nn.Module):
    """Self-attention module by Lin, Zhouhan, et al. ICLR 2017"""

    # n_embeds =1  d_in=768 d_h=512
    # text 1,512,512
    def __init__(self, n_head, d_in, d_hidden):
        super(MultiHeadSelfAttention, self).__init__()

        self.n_head = n_head
        # 768------->512
        self.w_1 = nn.Linear(d_in, d_hidden, bias=False)
        self.w_2 = nn.Linear(d_hidden, n_head, bias=False)
        #  512-->1
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.w_1.weight)
        nn.init.xavier_uniform_(self.w_2.weight)

    def forward(self, x, mask=None):
        # text[10,77,512]
        #  x_patch_7x7 [10,12,768]
        attn = self.w_2(self.tanh(self.w_1(x)))
        # [10,12,768]-->[10,12,512]-->[10,12,1]
        # text attn  [10,77,1]

        # attn 注意力分数
        if mask is not None:
            mask = mask.repeat(self.n_head, 1, 1).permute(1, 2, 0)
            attn.masked_fill_(mask, -np.inf)
        # 归一化

        attn = self.softmax(attn)
        # [10,12,1]
        # text [10,77,1]
        output = torch.bmm(attn.transpose(1, 2), x)
        # [10,1,768]
        # text [10,1,512]

        if output.shape[1] == 1:
            output = output.squeeze(1)
        # text output [10,512]    attn [10,77,1]

        # output [10,768]  attn[10,12,1]
        return output, attn

class PIENet(nn.Module):
    #  1, cnn_dim=768 ,embed_dim=512 ,cnn_dim=512
    # n_embeds=1, d_in=768, d_out=512, d_h=512
    # text  1, word_dim =512 ,  embed_dim1=512,   embed_dim1 = 512
    def __init__(self, n_embeds, d_in, d_out, d_h, dropout=0.0):
        super(PIENet, self).__init__()
        self.num_embeds = n_embeds
        self.attention = MultiHeadSelfAttention(n_embeds, d_in, d_h)
        self.fc = nn.Linear(d_in, d_out)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_in)
        self.init_weights()
        # self.ln_post = LayerNorm(d_in)
        self.alpha = nn.Parameter(torch.tensor(0.5))
    def init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.0)


    def forward(self, out, x, pad_mask=None):
        # input:  out [10,768]  x_patch_7x7 [10,12,768]
        # input text  out [10,512] wemb_out [10, 77, 512]
        alpha = torch.clamp(self.alpha, min=0.0, max=1.0)

        residual, attn = self.attention(x, pad_mask)
        # residual [10,768]  attn[10,12,1]

        # text residual:output [10,512]    attn [10,77,1]

        # residual = self.dropout(self.sigmoid(self.fc(residual)))
        # residual fc (768-->512) [10,512]
        #  text residual [10,512]
        if self.num_embeds > 1:
            # num_embeds = 1
            out = out.unsqueeze(1).repeat(1, self.num_embeds, 1)
        # out = self.fc(out)
        # [10,512]
        # 粗粒度和细粒度相加方式修改？？？？
        # print("pie out",out.shape)
        # print("pie residual",residual.shape)
        residual = self.dropout(self.sigmoid(residual))

        # out=out.unsqueeze(2)
        # residual1=residual.unsqueeze(2)
        # out=torch.cat((out,residual1),dim=2)
        # out=torch.mean(out,dim=2)

        out = alpha*out+(1-alpha)*residual
        """
        加了layer_norm
        """
        out = self.layer_norm(out)



        # out=self.layer_norm(out)
        # out=out @ self.proj
        # out = self.layer_norm(out + residual)
        # text  out[10,512] attn[10,77,1]  residual [10,512]
        # out [10,512]
        # attn [48,49,1]
        # residual [48,512]
        return out, attn, residual