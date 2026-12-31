import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor
import math
import numpy as np
from model.attention import MultiheadAttention
from einops import rearrange, repeat
import torch.nn.init as torch_init
from model.addition import EM_RBF, BMRW, global_fusion


class CIM(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_queries=30, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False, query_dim=2,
                 keep_query_pos=False, query_scale_type='cond_elewise',
                 num_patterns=0,
                 modulate_t_attn=True,
                 bbox_embed_diff_each_layer=False,
                 v2t_encode=True,
                 use_similarity=True,
                 n_txt_mu=5,
                 n_visual_mu=1,
                 em_iter=5,
                 cross_fusion=False
                 ):
        super().__init__()
        self.conv_local = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.Conv1d(d_model, d_model, kernel_size=1)
        )

        self.d_model = d_model
        self.nhead = nhead
        self.dec_layers = num_decoder_layers
        self.num_queries = num_queries
        self.num_patterns = num_patterns
        self.em_iter = em_iter
        n_txt_mu=n_txt_mu-1

        self.txt_mu = nn.Parameter(torch.randn(n_txt_mu, d_model))
        n_visual_mu=1
        self.vid_mu = nn.Parameter(torch.randn(n_visual_mu, d_model))
        # print("self.vid_mu",self.vid_mu.shape)
        self.cross_fusion = cross_fusion

    # for tvsum, add video_length in argument
    def forward(self, src, src_vid, src_txt, mask, query_embed, pos_embed, video_length=None, epoch=None,
                negative_choose_epoch=100, aud=None):
        """
        Args:
            src: (batch_size, L, d)
            mask: (batch_size, L)
            query_embed: (#queries, d)
            pos_embed: (batch_size, L, d) the same as src
            src_vid: (b,v_l,d)
            src_txt:(b,t_l,d)

        Returns:

        """
        bs, l, d = src.shape
        src = src.permute(1, 0, 2)  # (l,b,d)
        src_for_vid = src
        pos_embed = pos_embed.permute(1, 0, 2)  # (L, batch_size, d)
        src_vid = src_vid.permute(1, 0, 2)
        reallo_src = rearrange(src_vid.clone(), 'l b d -> b l d')
        # print("reallo_src",reallo_src.shape)
        # [10,12,512]
        vid_mask = mask[:, 1: video_length + 1]  # [b v_l]
        src_txt = src_txt.permute(1, 0, 2)
        reallo_txt_src = rearrange(src_txt, "l b d -> b l d")
        txt_aggreated_embed = self.txt_mu.repeat(bs, 1, 1)
        # print("txt_aggreated_embed1",txt_aggreated_embed.shape)
        # txt_aggreated_embed1 torch.Size([10, 5, 512])

        txt_aggreated_embed = EM_RBF(txt_aggreated_embed, reallo_txt_src, self.em_iter)  # [bs, num_l , d]
        # print("高斯 EM txt_aggreated_embed",txt_aggreated_embed.shape)
        # 高斯 EM txt_aggreated_embed torch.Size([10, 5, 512])

        # reallo_src = win_src
        visual_aggregated_embed = self.vid_mu.repeat(bs, 1, 1)
        # print("this is visual_aggregated_embed11",visual_aggregated_embed.shape)
        visual_aggregated_embed = EM_RBF(visual_aggregated_embed, reallo_src, self.em_iter)
        # print("this is visual_aggregated_embed ",visual_aggregated_embed.shape)
        # print("高斯 EM visual_aggregated_embed",visual_aggregated_embed.shape)
        # 高斯 EM visual_aggregated_embed torch.Size([10, 30, 512])

        # <----------------------start sim calculate---------------------->

        sim_for_global_token = (F.normalize(visual_aggregated_embed, p=2, dim=-1) @ (
            F.normalize(txt_aggreated_embed, p=2, dim=-1)).transpose(1, 2)).mean(-1)
        _, mu_idx = torch.sort(sim_for_global_token, descending=True)
        # print("mu_idx",mu_idx.shape)
        # [10, 30]
        top_k = 1
        mu_top_k_idx = mu_idx[:, :top_k]
        # 找到文本与之前K个相似度最高的视频
        mu_new = visual_aggregated_embed[torch.arange(bs).reshape(bs, 1), mu_top_k_idx]  # [bs,top_k,d]


        # 更新mu
        global_vid = torch.mean(mu_new, dim=1, keepdim=True).transpose(0, 1)


        src_for_vid[:1] = global_vid

        rw_src = txt_aggreated_embed



        return global_vid, txt_aggreated_embed, visual_aggregated_embed


def build_CIM(args):
    return CIM(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
        activation='prelu',
        em_iter=args.em_iter,
        n_txt_mu=args.n_txt_mu,
        n_visual_mu=args.n_visual_mu,
        cross_fusion=args.cross_fusion
    )


