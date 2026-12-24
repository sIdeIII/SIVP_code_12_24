import torch
import torch.nn as nn


def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight.data)
        if m.bias is not None:
            nn.init.zeros_(m.bias.data)


class MVF(nn.Module):
    def __init__(self,  in_ch=32, hidden_dim=128):
        super(MVF, self).__init__()

        activation_func = nn.ReLU(inplace=False)
        self.in_ch=in_ch

        self.weight_fc = nn.Sequential(nn.Linear(in_ch + 1, hidden_dim),
                                       activation_func,
                                       nn.Linear(hidden_dim, in_ch + 1),
                                       )
        self.weight_fc.apply(weights_init)

    def forward(self, feature, visibility):
        fused_input = torch.cat([feature, visibility], dim=-1)
        hidden_and_logit = self.weight_fc(fused_input)
        hidden, logit = hidden_and_logit[..., :self.in_ch], hidden_and_logit[..., -1:]
        attention = torch.clamp(visibility * logit, 0, 1)
        attention = torch.softmax(attention, dim=1)
        fused = torch.sum(hidden * attention, dim=1)
        return fused, attention
