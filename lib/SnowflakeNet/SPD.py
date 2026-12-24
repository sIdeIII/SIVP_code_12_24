import torch
import torch.nn as nn
from .utils import MLP_Res, MLP_CONV
from .skip_transformer import SkipTransformer


class SPD(nn.Module):
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=10, bounding=True, global_feat=True, in_rgb=False,
                 rgb_dim=3):
        super(SPD, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.in_rgb = in_rgb
        self.bounding = bounding
        self.radius = radius

        self.global_feat = global_feat
        self.ps_dim = 32 if global_feat else 64

        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2 + dim_feat if self.global_feat else 128, layer_dims=[256, 128])
        self.skip_transformer = SkipTransformer(in_channel=128, dim=64)

        self.mlp_ps = MLP_CONV(in_channel=128, layer_dims=[64, self.ps_dim])
        self.ps = nn.ConvTranspose1d(self.ps_dim, 128, up_factor, up_factor, bias=False)

        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MLP_Res(in_dim=256, hidden_dim=128, out_dim=128)

        self.mlp_delta = MLP_CONV(in_channel=128, layer_dims=[64, 3])
        if self.in_rgb:
            self.mlp_delta_rgb = MLP_CONV(in_channel=128, layer_dims=[64, rgb_dim])

    def forward(self, pcd_prev, feat_global=None, K_prev=None, rgb=None):
        feat_1 = self.mlp_1(pcd_prev)
        feat_1 = torch.cat([feat_1,
                            torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                            feat_global], 1) if self.global_feat else feat_1
        Q = self.mlp_2(feat_1)

        H = self.skip_transformer(pcd_prev, K_prev if K_prev is not None else Q, Q)

        feat_child = self.mlp_ps(H)
        feat_child = self.ps(feat_child)
        H_up = self.up_sampler(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up], 1))
        delta = self.mlp_delta(torch.relu(K_curr))

        if self.bounding:
            delta = torch.tanh(delta) / self.radius ** self.i

        pcd_child = self.up_sampler(pcd_prev)
        pcd_child = pcd_child + delta

        if self.in_rgb:
            delta_rgb = self.mlp_delta_rgb(torch.relu(K_curr))
            rgb_child = self.up_sampler(rgb)
            rgb = rgb_child + torch.tanh(delta_rgb) * 0.1

        return pcd_child, K_curr, rgb
