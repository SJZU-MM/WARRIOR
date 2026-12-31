import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class CustomModel(nn.Module):
    def __init__(self, input_dim, hidden_dim,view, num_layers):
        super(CustomModel, self).__init__()
        sum_view=hidden_dim*view
        self.view=view
        self.epsilon=1

        self.layers_mlp = nn.ModuleList()
        for _ in range(num_layers):
            self.layers_mlp.append(nn.Sequential(OrderedDict([
                ("linear_1", nn.Linear(input_dim, sum_view)),
                ("relu", QuickGELU()),
                ("linear_2", nn.Linear(sum_view, input_dim))
            ])))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, sum_view),
            nn.ReLU(),
            nn.Linear(sum_view, sum_view)
        )

        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        B,D=x.shape

        for layer in self.layers_mlp:
            x = layer(x)
        x = self.mlp(x)
        # print("x1",x.shape)
        x = x.reshape(B,self.view,D)
        x_view=x
        # print("x2",x.shape)
        x = F.normalize(x,p=2, dim=-1)
        x=x.unsqueeze(0)

        x=x.expand(B,B,self.view,D)

        attention = torch.zeros(B,B,self.view, device=x.device)
        for k in range(self.view):
            x_view_k = x[:, :,k, :]  # [B,B, F, D]

            x_attention_k = F.softmax(x_view_k / self.epsilon, dim=1)  # [B,B, F,D]
            # print("x_attention_k",x_attention_k.shape)
            # [B,B,L,D]
            attention[:, :, k] = x_attention_k.mean(dim=-1)


        return attention,x_view


