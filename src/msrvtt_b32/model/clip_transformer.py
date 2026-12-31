import torch
import torch.nn as nn
from config.base_config import Config
from modules.transformer import Transformer
from modules.metrics import sim_matrix_training
from model.position_encoding import build_position_encoding
from model.CIM import build_CIM
from model.self_attn import SelfAttention
from model.muti_head_attn import MultiHeadSelfAttention
from model.Transformer import Transformer
from model.DynamicThresholdLearning import DynamicThresholdLearning
from model.muti_view import CustomModel
from model.video_muti_view import multi_view_video_features
from model.global_view import VideoTransformer
from model.addition import EM_RBF
# from model.video_muti_view import calculate_brightness
from model.SEAttentionWithAggregation import SEAttentionWithAggregation
from model.SEAttentionWithAggregation_text import SEAttentionWithAggregation_text

class CLIPTransformer(nn.Module):
    def __init__(self, config: Config):
        super(CLIPTransformer, self).__init__()
        self.config = config

        if self.config.huggingface:
            from transformers import CLIPModel
            self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        else:
            from model.clip_model import load_clip
            self.clip = load_clip(config.clip_arch)

        config.pooling_type = 'transformer'
        self.pool_frames = Transformer(config)
        hidden_dim = self.config.hidden_dim
        self.global_rep_token = torch.nn.Parameter(torch.randn(hidden_dim))
        num_queries = self.config.num_query_tokens
        self.query_embed = nn.Embedding(num_queries, 2)
        position_embedding = 'sine'
        max_q_l = 32
        self.position_embed, self.txt_position_embed = build_position_encoding(config)

        use_txt_pos = self.config.use_txt_pos
        self.use_txt_pos = use_txt_pos
        self.global_rep_pos = torch.nn.Parameter(torch.randn(hidden_dim))
        CIM = build_CIM(config)
        self.CIM = CIM
        width=self.config.hidden_dim
        scale = width ** -0.5
        self.class_embedding1 = nn.Parameter(scale * torch.randn(width))
        t_feature_num=self.config.n_txt_mu
        v_feature_num=self.config.n_visual_mu

        self.positional_embedding1 = nn.Parameter(scale * torch.randn(t_feature_num+v_feature_num, width))

        self.attn=SelfAttention(config)
        self.mutiattn=MultiHeadSelfAttention(config)
        self.transformer=Transformer(config)
        n_visual_mu=config.n_visual_mu
        n_txt_mu=config.n_txt_mu
        self.dynamicThresholdLearning=DynamicThresholdLearning(hidden_dim,n_visual_mu,n_txt_mu)

        text_view=self.config.n_txt_mu
        mlp_layer=1
        self.text_muti_view=CustomModel(hidden_dim,hidden_dim,text_view,mlp_layer)
        video_view=self.config.n_visual_mu
        self.video_muti_view=CustomModel(hidden_dim,hidden_dim,video_view,mlp_layer)
        self.video_muti_view_1=multi_view_video_features
        # self.bright=calculate_brightness
        num_heads=2
        num_layers=1
        # self.global_view=VideoTransformer(num_frames=self.config.num_frames,d_model=hidden_dim)
        self.video_global_view=EM_RBF
        self.global_se_view=SEAttentionWithAggregation(channel=512)
        self.global_se_view_text=SEAttentionWithAggregation_text(channel=512)

    def init_models(self, optimizer=True):
        self.config = config
        print("进入 init")
        self.model_optim_params_list = []

        self.freeze_layers_clip(self.clip, 12)
        # self.freeze_layers_clip( 12)

        print("Using", torch.cuda.device_count(), "GPUs.")

        self.visual_model = torch.nn.DataParallel(self.clip.encode_image).cuda()

        self.text_model = torch.nn.DataParallel(self.clip.text_model).cuda()
        # self.text_model = torch.nn.DataParallel(self.clip.encode_text).cuda()

        self.adapter = torch.nn.DataParallel(nn.Linear(512, 512, bias=False)).cuda()

        self.model_optim_params_list.append({'params': self.adapter.parameters(),
                                             'lr': 0.2,
                                             'momentum': 0.9,
                                             'weight_decay': 0.0005})

        self.model_optim_params_list.append({'params': self.visual_model.parameters(),
                                             'lr': 0.00001,
                                             'momentum': 0.9,
                                             'weight_decay': 0.005})

        self.model_optim_params_list.append({'params': self.text_model.parameters(),
                                             'lr': 0.00001,
                                             'momentum': 0.9,
                                             'weight_decay': 0.0005})
        # self.metric = sim_matrix_training()

    #
    def freeze_layers_clip(model, freeze_layer_num):
        assert hasattr(model, 'clip')
        assert freeze_layer_num <= 12 and freeze_layer_num >= -1

        if freeze_layer_num == -1:
            return

        for name, param in model.clip.named_parameters():
            # top layers always need to train
            if 'final_layer_norm' in name or 'text_projection' in name \
                    or 'post_layernorm' in name or 'visual_projection' in name \
                    or 'logit_scale' in name:
                continue  # need to train

            elif 'text_model.encoder.layers' in name or 'vision_model.encoder.layers' in name:
                layer_num = int(name.split('.layers.')[1].split('.')[0])
                if layer_num >= freeze_layer_num:
                    continue  # need to train

            # print(name)
            param.requires_grad = False

    def forward(self, data, return_all_frames=False):
        batch_size = data['video'].shape[0]
        text_data = data['text']
        video_data = data['video']
        video_data = video_data.reshape(-1, 3, self.config.input_res, self.config.input_res)
        frames=video_data
        # bright=self.bright(video_data)

        # print("video_data shape====",video_data.shape)
        # [120,3,224,224]
        # print("text_data shape====",text_data.shape)
        # [10,77]

        if self.config.huggingface:
            text_features = self.clip.get_text_features(**text_data)
            video_features = self.clip.get_image_features(video_data)
        else:
            text_features = self.clip.encode_text(text_data)
            video_features = self.clip.encode_image(video_data)

        video_features_g = video_features['local_global']


        if torch.isnan(video_features_g).any():
            raise ValueError("input111 video_features_g contain NaNs")
        text_features_g = text_features['local_global']
        text_features_l = text_features['local']
        l_text = text_features_l.shape[1]
        ef_cls=video_features['global']
        eg_eos=text_features['global']
        video_feature_patch=video_features['patch']
        video_frame = self.config.num_frames
        d_dim=ef_cls.shape[1]
        ef_cls=ef_cls.reshape(batch_size,video_frame,d_dim)

        video_global_view=ef_cls
        ef_cls=ef_cls.mean(dim=1)
        eg_eos=eg_eos.mean(dim=1)
        v_dim = video_features_g.shape[1]
        video_features_g = video_features_g.reshape(batch_size, video_frame, v_dim)
        # text_features_g_mean=text_features_g.mean(dim=1)
        # video_features_g_mean=video_features_g.mean(dim=1)
        # score_text_features_g,muti_view_text_features=self.text_muti_view(text_features_g_mean)
        # score_video_features_g,muti_view_video_features=self.video_muti_view(video_features_g_mean)
        # print("score_text_features_g",score_text_features_g.shape)
        # print("score_video_features_g",score_video_features_g.shape)
        # print("muti_view_text_features", muti_view_text_features.shape)
        # print("muti_view_video_features", muti_view_video_features.shape)
        # score_text_features_g torch.Size([10, 10, 5])
        # score_video_features_g torch.Size([10, 10, 5])
        # muti_view_text_features torch.Size([10, 5, 512])
        # muti_view_video_features torch.Size([10, 5, 512])

        if torch.isnan(video_features_g).any():
            raise ValueError("input video_features_g contain NaNs")


        """
        emattn  begin
        """
        src_vid = video_features_g
        src_txt = text_features_g
        # print("video_features_g",video_features_g.shape)
        src = torch.cat([src_vid, src_txt], dim=1)  # (bsz, L_vid+L_txt, d)
        # print("src",src.shape)
        # [10, 89, 512]
        src_vid_mask = torch.ones(batch_size, video_frame)
        # print("vid_mask",src_vid_mask.shape)
        # print(vid_mask)
        src_txt_mask = torch.ones(batch_size, l_text)
        # print("vid_mask",src_txt_mask.shape)
        mask = torch.cat([src_vid_mask, src_txt_mask], dim=1).bool()  # (bsz, L_vid+L_txt)
        mask_ = torch.tensor([[True]]).to(mask.device).repeat(mask.shape[0], 1)
        mask = torch.cat([mask_, mask], dim=1)  # (bsz, 1+L_vid+L_txt)
        # print("mask",mask.shape)
        # [10,90]
        hidden_dim = src.shape[2]
        src_ = self.global_rep_token.reshape([1, 1, hidden_dim]).repeat(src.shape[0], 1, 1)  # (bsz, 1, d)
        src = torch.cat([src_, src], dim=1)  # (bsz, 1+L_vid+L_txt, d)
        # print("src device",src.device)
        device = src.device
        pos_vid = self.position_embed(src_vid, src_vid_mask, device)  # (bsz, L_vid, d)
        pos_txt = self.txt_position_embed(src_txt) if self.use_txt_pos else torch.zeros_like(src_txt)  # (bsz, L_txt, d)
        # pad zeros for txt positions
        pos = torch.cat([pos_vid, pos_txt], dim=1)
        pos_ = self.global_rep_pos.reshape([1, 1, hidden_dim]).repeat(pos.shape[0], 1, 1)
        pos = torch.cat([pos_, pos], dim=1)  # (bsz, 1+L_vid+L_txt+1, d)
        # print("pos",pos.shape)
        # [10, 90, 512]
        video_length = src_vid.shape[1]

        if torch.isnan(src_vid).any():
            raise ValueError("input src_vid contain NaNs")


        global_vid,  txt_aggreated_embed, visual_aggregated_embed1 = \
            self.CIM(src, src_vid, src_txt, ~mask, self.query_embed.weight, pos, video_length=video_length)
        """
        emattn  end 
        """
        # print("txt_aggreated_embed111",txt_aggreated_embed.shape)

        """
        按照转场划分
        """
        video_view_feature=self.video_muti_view_1(video_features_g,frames)
        # print("video_view_feature",video_view_feature.shape)
        # if torch.isnan(video_view_feature).any():
        #     raise ValueError("output video features contain NaNs")

        """
        按照转场划分
        """
        # global_vid = global_vid.squeeze(0)
        # visual_aggregated_embed=muti_view_video_features
        # txt_aggreated_embed=muti_view_text_features
        # print("video_view",video_view)
        # video_view_feature=torch.rand(10,3,512)
        # video_view_feature=video_view_feature.to(visual_aggregated_embed.device)
        # gloval_view=self.global_view(video_features_g)
        # print(gloval_view.shape)
        # gloval_view=gloval_view.unsqueeze(1)
        """
          全局视角注意力
        """
        # video_global_view=self.global_view(video_features_g)

        """
        全局视角直接取mean
        """
        # gloval_view=video_features_g.mean(dim=1)
        # gloval_view=gloval_view.unsqueeze(dim=1)
        """
         全局视角直接取mean
        """
        """
        全局视角se_attn  begin
        """
        gloval_view= self.global_se_view(video_features_g)

        gloval_view_text=self.global_se_view_text(text_features_g)

        """
        全局视角se_attn  end
        """

        """
        emattn 全局视角
        """

        visual_aggregated_embed=torch.cat((video_view_feature,gloval_view),dim=1)
        # visual_aggregated_embed=video_view_feature
        video_feature = visual_aggregated_embed
        v_view=video_feature.shape[1]
        # print("video_feature", video_feature.shape)
        # [10,6,512]
        txt_aggreated_embed=torch.cat((txt_aggreated_embed,gloval_view_text),dim=1)
        # print("txt_aggreated_embed",txt_aggreated_embed.shape)

        text_feature=txt_aggreated_embed

        t_view=text_feature.shape[1]
        # print("global_vid",global_vid.shape)

        # print("text_feature", txt_aggreated_embed.shape)
        # [10,5,512]

        cat_featture=torch.cat([video_feature,text_feature],dim=1)
        # print("cat_featture",cat_featture)
        # print("this is  cat feature",cat_featture.shape)
        # [10,11,512]
        batch,sample,dim=cat_featture.shape
        # cat_featture=cat_featture.reshape(batch*sample,dim)
        # cat_featture,dist=self.attn(cat_featture)
        x=cat_featture
        x = x + self.positional_embedding1.to(x.dtype)
        x=x.permute(1,0,2)
        x, weights = self.transformer(x)
        dist1=weights[-1]

        # print("this is self attn",dist.shape)
        # [10,11,11]
        v_v_feature=dist1[:,:v_view,:v_view]
        # print("v_v_feature",v_v_feature.shape)
        v_t_feature=dist1[:,:v_view,-t_view:]
        t_v_feature=dist1[:,-t_view:,:v_view]
        t_t_feature=dist1[:,-t_view:,-t_view:]
        # print("v_t_feature:",v_t_feature.shape)
        # print("t_v_feature:",t_v_feature.shape)
        # print("t_t_feature:",t_t_feature.shape)
        # v_v_feature torch.Size([10, 6, 6])
        # v_t_feature: torch.Size([10, 6, 5])
        # t_v_feature: torch.Size([10, 5, 6])
        # t_t_feature: torch.Size([10, 5, 5])
        """
        加阈值 begin
        """
        fw_hv=v_v_feature
        fw_hs=t_t_feature
        # print("ef_cls",ef_cls.shape)
        # print("eg_eos",eg_eos.shape)

        cw_hv, cw_hs = self.dynamicThresholdLearning(ef_cls, eg_eos, fw_hv, fw_hs)
        """
        加阈值  end 
        """
        v_v_feature=cw_hv
        t_t_feature=cw_hs
        en_visual_aggregated_embed=v_v_feature @ visual_aggregated_embed
        en_txt_aggreated_embed=t_t_feature @ txt_aggreated_embed
        visual_aggregated_embed=en_visual_aggregated_embed+visual_aggregated_embed
        txt_aggreated_embed=en_txt_aggreated_embed+txt_aggreated_embed
        v_t_expanded=v_t_feature.unsqueeze(3)
        v_t_expand_dim=visual_aggregated_embed.shape[2]

        v_t_expanded = v_t_expanded.expand(-1, -1, -1, v_t_expand_dim)
        visual_aggregated_embed_expanded=visual_aggregated_embed.unsqueeze(2)

        visual_aggregated_embed_expanded=visual_aggregated_embed_expanded.expand(-1,-1,t_view,-1)

        en_v_feature=v_t_expanded * visual_aggregated_embed_expanded
        # print("en_v_feature",en_v_feature.shape)
        en_v_feature=en_v_feature.mean(dim=2)

        t_v_expanded=t_v_feature.unsqueeze(3)
        t_v_expand_dim=txt_aggreated_embed.shape[2]
        t_v_expanded=t_v_expanded.expand(-1,-1,-1,t_v_expand_dim)
        txt_aggreated_embed_expand=txt_aggreated_embed.unsqueeze(2)
        txt_aggreated_embed_expand=txt_aggreated_embed_expand.expand(-1,-1,v_view,-1)
        en_t_feature=t_v_expanded * txt_aggreated_embed_expand
        en_t_feature=en_t_feature.mean(dim=2)
        # print("en_t_feature",en_t_feature.shape)
        # print("en_v_feature",en_v_feature.shape)
        # print("en_t_feature",en_t_feature.shape)
        en_v_feature=en_v_feature+visual_aggregated_embed
        # print("en_v_feature",en_v_feature.shape)

        en_t_feature=en_t_feature+txt_aggreated_embed
        # print("en_t_feature",en_t_feature.shape)

        # print("en_v_feature222", en_v_feature.shape)
        # print("en_t_feature2222", en_t_feature.shape)
        # return  en_t_feature, en_v_feature
        return en_t_feature,en_v_feature
        # return loss
