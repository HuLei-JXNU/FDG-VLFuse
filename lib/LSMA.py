import torch
import torch.nn as nn
import torch.nn.functional as F
# from backbone import SpatialImageTextAttention


class LanguageSteeredGate(nn.Module):
    def __init__(self, inp, lang_dim=768):
        super().__init__()
        # Language projection: convert text semantics into channel weights
        self.lang_proj = nn.Sequential(
            nn.Linear(lang_dim, inp),
            nn.Sigmoid()
        )
        self.local_conv = nn.Conv2d(inp, inp, 1)
        self.global_conv = nn.Conv2d(inp, inp, 1)
        self.bn = nn.BatchNorm2d(inp)

    def forward(self, x_l, x_g, l_global):
        # x_l: local details, x_g: global context
        B, C, H, W = x_l.shape

        # Language weights: decide whether the current scene favors local or global cues
        l_weight = self.lang_proj(l_global).view(B, C, 1, 1)  # [B, C, 1, 1]

        # Dynamic fusion logic:
        # If the language semantics match the current channels, strengthen the global semantic injection
        x_g_resampled = F.interpolate(self.global_conv(x_g), size=(H, W), mode='bilinear')
        out = x_l + x_g_resampled * l_weight
        return self.bn(out)


class SpatialImageTextAttention(nn.Module):
    def __init__(self, v_in_channels, l_in_channels, key_channels, value_channels, out_channels=None, num_heads=1):
        super(SpatialImageTextAttention, self).__init__()
        # x shape: (B, H*W, v_in_channels)
        # l input shape: (B, l_in_channels, N_l)
        # l_mask shape: (B, N_l, 1)
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads
        if out_channels is None:
            self.out_channels = self.value_channels

        # Keys: language features: (B, l_in_channels, #words)
        # avoid any form of spatial normalization because a sentence contains many padding 0s
        self.f_key = nn.Sequential(
            nn.Conv1d(self.l_in_channels, self.key_channels, kernel_size=1, stride=1),
        )

        # Queries: visual features: (B, H*W, v_in_channels)
        self.f_query = nn.Sequential(
            nn.Conv1d(self.v_in_channels, self.key_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.key_channels),
        )

        # Values: language features: (B, l_in_channels, #words)
        self.f_value = nn.Sequential(
            nn.Conv1d(self.l_in_channels, self.value_channels, kernel_size=1, stride=1),
        )

        # Out projection
        self.W = nn.Sequential(
            nn.Conv1d(self.value_channels, self.out_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.out_channels),
        )

    def forward(self, x, l, l_mask):
        # x shape: (B, H*W, v_in_channels)
        # l input shape: (B, l_in_channels, N_l)
        # l_mask shape: (B, N_l, 1)
        B, HW = x.size(0), x.size(1)
        x = x.permute(0, 2, 1)  # (B, key_channels, H*W)
        l_mask = l_mask.permute(0, 2, 1)  # (B, N_l, 1) -> (B, 1, N_l)

        query = self.f_query(x)  # (B, key_channels, H*W) if Conv1D
        query = query.permute(0, 2, 1)  # (B, H*W, key_channels)
        key = self.f_key(l)  # (B, key_channels, N_l)
        value = self.f_value(l)  # (B, self.value_channels, N_l)
        key = key * l_mask  # (B, key_channels, N_l)
        value = value * l_mask  # (B, self.value_channels, N_l)
        n_l = value.size(-1)
        query = query.reshape(B, HW, self.num_heads, self.key_channels//self.num_heads).permute(0, 2, 1, 3)
        # (b, num_heads, H*W, self.key_channels//self.num_heads)
        key = key.reshape(B, self.num_heads, self.key_channels//self.num_heads, n_l)
        # (b, num_heads, self.key_channels//self.num_heads, n_l)
        value = value.reshape(B, self.num_heads, self.value_channels//self.num_heads, n_l)
        # # (b, num_heads, self.value_channels//self.num_heads, n_l)
        l_mask = l_mask.unsqueeze(1)  # (b, 1, 1, n_l)

        sim_map = torch.matmul(query, key)  # (B, self.num_heads, H*W, N_l)
        sim_map = (self.key_channels ** -.5) * sim_map  # scaled dot product

        sim_map = sim_map + (1e4*l_mask - 1e4)  # assign a very small number to padding positions
        sim_map = F.softmax(sim_map, dim=-1)  # (B, num_heads, h*w, N_l)
        out = torch.matmul(sim_map, value.permute(0, 1, 3, 2))  # (B, num_heads, H*W, self.value_channels//num_heads)
        out = out.permute(0, 2, 1, 3).contiguous().reshape(B, HW, self.value_channels)  # (B, H*W, value_channels)
        out = out.permute(0, 2, 1)  # (B, value_channels, HW)
        out = self.W(out)  # (B, value_channels, HW)
        out = out.permute(0, 2, 1)  # (B, HW, value_channels)

        return out



class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class Linear_BN(torch.nn.Sequential):
    def __init__(self, a, b, bn_weight_init=1):
        super().__init__()
        self.add_module('c', torch.nn.Linear(a, b, bias=False))
        bn = torch.nn.BatchNorm1d(b)
        torch.nn.init.constant_(bn.weight, bn_weight_init)
        torch.nn.init.constant_(bn.bias, 0)
        self.add_module('bn', bn)

    @torch.no_grad()
    def fuse(self):
        l, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        w = l.weight * w[:, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps)**0.5
        m = torch.nn.Linear(w.size(1), w.size(0))
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

    def forward(self, x):
        l, bn = self._modules.values()
        x = l(x)
        return bn(x.flatten(0, 1)).reshape_as(x)


class Residual(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)


class ScaleAwareGate(nn.Module):
    def __init__(self, inp, oup):
        super(ScaleAwareGate, self).__init__()

        self.local_embedding = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(oup)

        self.global_embedding = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(oup)

        self.global_act = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(oup)
        self.act = h_sigmoid()

    def forward(self, x_l, x_g):
        B, C, H, W = x_l.shape
        local_feat = self.local_embedding(x_l)
        local_feat = self.bn1(local_feat)

        global_feat = self.global_embedding(x_g)
        global_feat = self.bn2(global_feat)
        global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=False)

        global_act = self.global_act(x_g)
        global_act = self.bn3(global_act)
        sig_act = F.interpolate(self.act(global_act), size=(H, W), mode='bilinear', align_corners=False)

        out = local_feat * sig_act + global_feat
        return out


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class LSMABlock(nn.Module):
    def __init__(self, dim, lang_dim=768):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Keep the original image-text interaction
        self.tma = SpatialImageTextAttention(dim, lang_dim, dim, dim)

        # Added: depthwise separable convolution to enhance visual spatial modeling and compensate for the local-feature weakness of Transformers
        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )

        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, 2 * dim)

    def forward(self, x, l, l_mask):
        B, C, H, W = x.shape
        # 1. Image-text interaction
        identity = x
        x_flat = x.flatten(2).transpose(1, 2)
        out = self.tma(self.norm1(x_flat), l, l_mask)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        out = out + identity

        # 2. [Added] Spatial enhancement: further extract spatial relations between objects from the aggregated features
        out = self.spatial_enhance(out) + out

        # 3. Feed-forward network
        out_flat = out.flatten(2).transpose(1, 2)
        out_flat = self.ff(self.norm2(out_flat)) + out_flat
        out = out_flat.transpose(1, 2).reshape(B, C, H, W)

        return out



class PyramidPoolAgg(nn.Module):
    def __init__(self, stride):
        super().__init__()
        self.stride = stride

    def forward(self, inputs):
        B, C, H, W = inputs[-1].shape
        H = (H - 1) // self.stride + 1
        W = (W - 1) // self.stride + 1
        return torch.cat([nn.functional.adaptive_avg_pool2d(inp, (H, W)) for inp in inputs], dim=1)


class LSMA(nn.Module):
    def __init__(self, dim, num_blocks=1, channels=[128, 256, 512, 1024], downsample=1):
        super().__init__()
        # Here dim is sum(channels)
        self.hidden_dim = dim // 4
        self.channels = channels  # defaults to the four Swin output channel counts

        self.down_channel = nn.Conv2d(dim, self.hidden_dim, 1)
        self.up_channel = nn.Conv2d(self.hidden_dim, dim, 1)

        self.pool = PyramidPoolAgg(stride=downsample)

        # Stack the specified number of blocks with ModuleList
        self.blocks = nn.ModuleList([
            LSMABlock(self.hidden_dim) for _ in range(num_blocks)
        ])

        # The fusion modules here must correspond to the length of channels
        self.fusion = nn.ModuleList([
            LanguageSteeredGate(c) for c in self.channels
        ])

    def forward(self, input_feats, l, l_mask):
        out = self.pool(input_feats)
        out = self.down_channel(out)

        # Multi-round iterative inference
        for block in self.blocks:
            out = block(out, l, l_mask)

        out = self.up_channel(out)

        # Automatically split the features according to the channels list
        refined_splits = out.split(self.channels, dim=1)

        l_global = l.mean(dim=-1)
        results = []
        for i in range(len(self.channels)):
            out_ = self.fusion[i](input_feats[i], refined_splits[i], l_global)
            results.append(out_)
        return results


if __name__ == '__main__':
    model = LSMA(1920)
    # model = CIM(1920)
    l = torch.randn(2, 768, 20)
    l_mask = torch.ones(2, 20, 1)
    x1 = torch.randn(2, 128, 120, 120)
    x2 = torch.randn(2, 256, 60, 60)
    x3 = torch.randn(2, 512, 30, 30)
    x4 = torch.randn(2, 1024, 15, 15)
    x = tuple([x1, x2, x3, x4])
    y = model(x, l, l_mask)
    # y = model(x)
    print(y.shape)
