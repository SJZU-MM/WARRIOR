import torch
import torch.nn as nn
import torch.nn.functional as F
class DynamicThresholdLearning(nn.Module):
    def __init__(self, input_dim,n_visual_mu,n_txt_mu):
        super(DynamicThresholdLearning, self).__init__()
        self.visual_threshold_layer = nn.Linear(input_dim, n_visual_mu)
        self.text_threshold_layer = nn.Linear(input_dim, n_txt_mu)

    def forward(self, ef_cls, eg_eos, fw_hv, fw_hs):
        # print("fw_hv:",fw_hv.shape,"fw_hs",fw_hs.shape,"ef_cls:",ef_cls.shape,"eg_eos",eg_eos.shape)

        psi_v = self.visual_threshold_layer(ef_cls)  # Uv (ef [cls]) + bv
        psi_s = self.text_threshold_layer(eg_eos)  # Us(eg[eos]) + bs
        psi_v=psi_v.unsqueeze(2)
        psi_s=psi_s.unsqueeze(2)
        v_length=ef_cls.shape[1]
        t_length=eg_eos.shape[1]
        batch_size, num_video_clusters, _ = fw_hv.shape
        _, num_text_clusters, _ = fw_hs.shape
        psi_v=psi_v.expand(batch_size, num_video_clusters, num_video_clusters)
        psi_s=psi_s.expand(batch_size, num_text_clusters, num_text_clusters)
        cw_hv = F.relu(fw_hv - psi_v)  # Nonlinear(0, fW_hv - ψv)
        cw_hs = F.relu(fw_hs - psi_s)  # Nonlinear(0, fW_hs - ψs)

        return cw_hv, cw_hs