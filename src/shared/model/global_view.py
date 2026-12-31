import torch
import torch.nn as nn
import torch.nn.functional as F

class VideoTransformer(nn.Module):
    def __init__(self, num_frames=12, d_model=512, nhead=1, num_layers=1, dim_feedforward=2048):
        super(VideoTransformer, self).__init__()
        self.position_encoding = nn.Parameter(torch.zeros(1, num_frames, d_model))
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward
            ),
            num_layers=num_layers
        )
        self.fc = nn.Linear(d_model, d_model)
        self.global_fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x shape: [batch_size, num_frames, d_model]
        batch_size, num_frames, d_model = x.shape

        # Add position encoding
        x = x + self.position_encoding[:, :num_frames, :]

        # Permute for transformer encoder input: [num_frames, batch_size, d_model]
        x = x.permute(1, 0, 2)

        # Transformer encoder
        x = self.transformer_encoder(x)

        # Permute back: [batch_size, num_frames, d_model]
        x = x.permute(1, 0, 2)

        # Optional: Apply a fully connected layer or further processing
        x = self.fc(x)

        # Global representation using attention pooling
        attn_weights = F.softmax(self.global_fc(x), dim=1)  # [batch_size, num_frames, 1]
        attn_weights = attn_weights.permute(0, 2, 1)  # [batch_size, 1, num_frames]
        global_rep = torch.bmm(attn_weights, x)  # [batch_size, 1, d_model]

        return global_rep

