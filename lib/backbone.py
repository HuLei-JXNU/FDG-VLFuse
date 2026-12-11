import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import numpy as np
from .LSMA import LSMA
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from .mmcv_custom import load_checkpoint
from mmseg.utils import get_root_logger
import math

import torch


class DynamicSemanticCalibration(nn.Module):
    def __init__(self, dim, lang_dim=768, dropout=0.1):
        super().__init__()
        self.lang_proj = nn.Sequential(
            nn.Linear(lang_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )
        self.vis_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )
        self.calibration_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, vis_feat, lang_feat):
        B, C, H, W = vis_feat.shape

        # --- Fix: automatically detect the lang_feat dimension ---
        if lang_feat.dim() == 3:
            # If the shape is [B, 768, 20] or [B, 20, 768]
            if lang_feat.shape[1] == 768:  # assume 768 is the channel dimension
                lang_feat = lang_feat.permute(0, 2, 1)  # to [B, 20, 768]
            # The goal here is to average into a global feature
            lang_feat = lang_feat.mean(dim=1)  # [B, 768]

        # Now lang_feat is uniformly [B, 768]
        # Projection
        lang_feat = self.lang_proj(lang_feat)  # [B, dim]
        # Expand dims to match the visual feature [B, dim, 1, 1]
        lang_feat_spatial = lang_feat.view(B, -1, 1, 1).expand(-1, -1, H, W)

        # Visual feature processing
        vis_feat_proj = self.vis_proj(vis_feat)

        # Concatenate and generate the gating signal
        combined = torch.cat([vis_feat_proj, lang_feat_spatial], dim=1)
        gate = self.calibration_gate(combined)

        return vis_feat * gate + vis_feat


class RotationAwareModule(nn.Module):
    def __init__(self, dim, lang_dim=768):
        super().__init__()
        self.dim = dim

        # ===================== 5-direction rotated convolution (full coverage, no grouped conv)
        # Horizontal
        self.horizontal = nn.Conv2d(dim, dim // 4, (1, 7), padding=(0, 3))
        # Vertical
        self.vertical = nn.Conv2d(dim, dim // 4, (7, 1), padding=(3, 0))
        # Diagonal
        self.diag1 = nn.Conv2d(dim, dim // 8, 3, padding=1)
        self.diag2 = nn.Conv2d(dim, dim // 8, 3, padding=2, dilation=2)
        self.diag45 = nn.Conv2d(dim, dim // 8, 3, padding=1)  # 45-degree direction

        # Total dimension after concatenation
        total_out = (dim // 4) + (dim // 4) + (dim // 8) + (dim // 8) + (dim // 8)
        # Computed as dim * 7/8; map back to dim with a convolution

        # Dimension-adaptation convolution (concatenate the 5 branches into the correct dimension)
        self.channel_adapt = nn.Conv2d(total_out, dim, kernel_size=1)

        # Stable normalization
        self.norm = nn.GroupNorm(8, dim)

        # Text-guided gating
        self.lang_gate = nn.Sequential(
            nn.Linear(lang_dim, dim),
            nn.Sigmoid()
        )

        self.proj = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()

    def forward(self, x, l_global=None):
        res = x

        # Extract all 5 directions
        h = self.horizontal(x)
        v = self.vertical(x)
        d1 = self.diag1(x)
        d2 = self.diag2(x)
        d45 = self.diag45(x)

        # Concatenate all 5 directions
        feat = torch.cat([h, v, d1, d2, d45], dim=1)

        # Dimension alignment (critical: fixes all shape errors)
        feat = self.channel_adapt(feat)

        feat = self.norm(feat)

        # Text rotation attention
        if l_global is not None:
            gate = self.lang_gate(l_global).view(x.shape[0], -1, 1, 1)
            feat = feat * gate

        return self.act(self.proj(feat) + res)


class TextGuidedMultiScaleAgg(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Originally 4; keep only the 2 most effective ones
        self.conv3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.conv5 = nn.Conv2d(dim, dim, 3, padding=2, dilation=2, groups=dim)

        # Weights from 4 -> 2
        self.text_weight = nn.Linear(768, 2)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x, l_global):
        feat3 = self.conv3(x)
        feat5 = self.conv5(x)

        weights = F.softmax(self.text_weight(l_global) / 0.1, dim=-1).view(-1, 2, 1, 1, 1)
        feats = torch.stack([feat3, feat5], dim=1)
        out = (feats * weights).sum(dim=1)
        return self.proj(out) + x


class SpatialSemanticAlignment(nn.Module):
    def __init__(self, dim, lang_dim=768):
        super().__init__()
        self.vis_conv = nn.Conv2d(dim, dim, 1)
        self.lang_proj = nn.Linear(lang_dim, dim)
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x, l, l_mask):
        """
        x: [B, C, H, W]
        l: [B, N_l, 768]
        l_mask: [B, N_l, 1]
        """
        B, C, H, W = x.shape

        # 1. Extract global language features with mask (sequence to vector)
        mask = l_mask.view(B, -1, 1).float()
        l_global = (l * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)  # [B, 768]

        # 2. Map to the visual dimension
        l_feat = self.lang_proj(l_global).view(B, C, 1, 1)  # [B, C, 1, 1]

        # 3. Spatial alignment logic
        v = self.vis_conv(x)
        fused = v * l_feat

        # Generate a spatial attention map to localize the described target
        s_attn = self.spatial_attn(fused)
        return fused * s_attn + x


# ====================== Core: VLSEM-PWAM fusion module ======================
class VLSEM_PWAM_Fusion(nn.Module):
    def __init__(self, dim, lang_dim=768, num_heads=1, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.new_ms_agg = TextGuidedMultiScaleAgg(dim)
        self.new_align = SpatialSemanticAlignment(dim, lang_dim=768)

        self.image_lang_att = SpatialImageTextAttention(
            v_in_channels=dim,
            l_in_channels=lang_dim,
            key_channels=dim,
            value_channels=dim,
            out_channels=dim,
            num_heads=num_heads
        )
        self.fusion_refine = nn.Sequential(
            nn.Conv1d(dim, dim, 1, 1),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        #  Add: language refinement layer (replaces the SMGAM language output)
        self.lang_refine = nn.Sequential(
            nn.Linear(lang_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )

    def forward(self, x, l, l_mask):
        # --- Dimension handling ---
        if x.dim() == 3:
            B, L, C = x.shape
            H = W = int(math.sqrt(L))
            x = x.transpose(1, 2).view(B, C, H, W)
        else:
            B, C, H, W = x.shape

        # --- Global language feature ---
        if l.shape[1] == 768 and l.shape[2] != 768:
            l = l.transpose(1, 2)

        if l_mask.dim() == 3:
            mask_tmp = l_mask.transpose(1, 2).float() if l_mask.shape[1] == 1 else l_mask.float()
        else:
            mask_tmp = l_mask.unsqueeze(-1).float()

        l_global = (l * mask_tmp).sum(dim=1) / (mask_tmp.sum(dim=1) + 1e-6)

        # --- Multi-scale + attention + alignment ---
        x = self.new_ms_agg(x, l_global)
        x_for_att = x.flatten(2).transpose(1, 2)
        l_for_att = l.transpose(1, 2)
        x_att = self.image_lang_att(x_for_att, l_for_att, l_mask)
        x_att = x_att.transpose(1, 2).view(B, C, H, W)
        x = x + x_att
        x = self.new_align(x, l, l_mask)

        # Refinement
        x_flat = x.flatten(2)
        x = self.fusion_refine(x_flat).view(B, C, H, W)

        # ===================== Output refined language features =====================
        lang_refined = self.lang_refine(l_global)
        return x.flatten(2).transpose(1, 2), lang_refined

class Mlp(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """ Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """ Forward function.

        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)  # cat op
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """ Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.H = None
        self.W = None

    def forward(self, x, mask_matrix):
        """ Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
            mask_matrix: Attention mask for cyclic shift.
        """
        B, L, C = x.shape
        H, W = self.H, self.W
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        # FFN feed-forward network
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchMerging(nn.Module):
    """ Patch Merging Layer

    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, H, W):
        """ Forward function.

        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding

    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        _, _, H, W = x.size()
        if W % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))

        x = self.proj(x)  # B C Wh Ww
        if self.norm is not None:
            Wh, Ww = x.size(2), x.size(3)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww)

        return x


class MultiModalSwinTransformer(nn.Module):
    def __init__(self,
                 pretrain_img_size=224,
                 patch_size=4,
                 in_chans=3,
                 embed_dim=96,
                 depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24],
                 window_size=7,
                 mlp_ratio=4.,
                 num_lsma=3,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 out_indices=(0, 1, 2, 3),
                 frozen_stages=-1,
                 use_checkpoint=False,
                 num_heads_fusion=[1, 1, 1, 1],
                 fusion_drop=0.0
                 ):
        super().__init__()

        self.pretrain_img_size = pretrain_img_size
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            pretrain_img_size = to_2tuple(pretrain_img_size)
            patch_size = to_2tuple(patch_size)
            patches_resolution = [pretrain_img_size[0] // patch_size[0], pretrain_img_size[1] // patch_size[1]]

            self.absolute_pos_embed = nn.Parameter(
                torch.zeros(1, embed_dim, patches_resolution[0], patches_resolution[1]))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = MMBasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                num_heads_fusion=num_heads_fusion[i_layer],
                fusion_drop=fusion_drop
            )
            self.layers.append(layer)

        num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
        self.num_features = num_features

        # add a norm layer for each output
        for i_layer in out_indices:
            layer = norm_layer(num_features[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        self.lsma = LSMA(dim=sum(num_features), num_blocks=num_lsma)
        self.dsc_layers = nn.ModuleList([
            DynamicSemanticCalibration(self.num_features[i])
            for i in range(len(self.out_indices))
        ])
        self.raa_layers = nn.ModuleDict()
        for i in self.out_indices:
            # Initialize RAA for each output layer's channel count
            # To add it only on deeper layers, use: if i >= 2:
            self.raa_layers[f'raa{i}'] = RotationAwareModule(self.num_features[i])
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 1 and self.ape:
            self.absolute_pos_embed.requires_grad = False

        if self.frozen_stages >= 2:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages - 1):
                m = self.layers[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        if isinstance(pretrained, str):
            self.apply(_init_weights)
            logger = get_root_logger()
            load_checkpoint(self, pretrained, strict=('upernet' in pretrained), logger=logger)
        elif pretrained is None:
            self.apply(_init_weights)
        else:
            raise TypeError('pretrained must be a str or None')

    def forward(self, x, l, l_mask, t, t_mask, p, p_mask):
        """Forward function."""
        x = self.patch_embed(x)

        Wh, Ww = x.size(2), x.size(3)
        if self.ape:
            # interpolate the position embedding to the corresponding size
            absolute_pos_embed = F.interpolate(self.absolute_pos_embed, size=(Wh, Ww), mode='bicubic')
            x = (x + absolute_pos_embed).flatten(2).transpose(1, 2)  # B Wh*Ww C
        else:
            x = x.flatten(2).transpose(1, 2)
        x = self.pos_drop(x)

        l_global = l.mean(dim=-1)

        outs = []
        curr_idx = 0  # track which output layer is being processed
        lang_refined_list = []
        for i in range(self.num_layers):
            layer = self.layers[i]
            x_out, H, W, x, Wh, Ww, lang_refined = layer(x, Wh, Ww, l, l_mask, t, t_mask, p, p_mask)
            lang_refined_list.append(lang_refined)

            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x_out)
                out = x_out.view(-1, H, W, self.num_features[i]).permute(0, 3, 1, 2).contiguous()

                # A. Apply RAA rotation-aware enhancement
                if f'raa{i}' in self.raa_layers:
                    out = self.raa_layers[f'raa{i}'](out, l_global)

                # B. Apply DSC cross-level semantic calibration (real image-text alignment)
                # l_global can be computed at the start of forward: l_global = l.mean(dim=-1)
                out = self.dsc_layers[curr_idx](out, l_global)

                outs.append(out)
                curr_idx += 1
        final_lang_refined = lang_refined_list[-1]
        # C. Feed into the improved LSMA module
        outs = self.lsma(outs, l, l_mask)
        # last_feat = outs[-1]  # take the last layer feature
        # coarse_mask = last_feat.mean(dim=1, keepdim=True)  # auto-generate mask without extra conv
        # enhanced_offset = self.ugr(last_feat, coarse_mask, l_global)  # apply UGR
        # outs[-1] = last_feat + last_feat * enhanced_offset.sigmoid()  # weighted enhancement
        return tuple(outs), final_lang_refined

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(MultiModalSwinTransformer, self).train(mode)
        self._freeze_stages()


# ==================== Modified MMBasicLayer (integrates the new modules) ====================
class MMBasicLayer(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 num_heads_fusion=1,
                 fusion_drop=0.0
                 ):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.dim = dim

        # build Swin Blocks (unchanged from the original code)
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer)
            for i in range(depth)])

        # ====================== Key change: replace the original PWAM with the new fusion module ======================
        self.cross_modal_fusion = VLSEM_PWAM_Fusion(
            dim=dim,
            lang_dim=768,
            num_heads=num_heads_fusion,
            dropout=fusion_drop
        )
        # ===========================================================================

        # Keep the original channel modulation and DSAB (used on demand)
        num_channels_reduced = dim // 8
        self.fc1 = nn.Linear(dim, num_channels_reduced, bias=True)
        self.fc2 = nn.Linear(num_channels_reduced, dim, bias=True)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        self.object_position_align_blk = DSAB(dim,
                                              dim,
                                              768,
                                              dim,
                                              dim,
                                              num_heads=num_heads_fusion,
                                              dropout=fusion_drop)
        self.context_tanh_gate = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
            nn.Tanh()
        )
        # self.smgam = SMGAM(dim=dim, lang_dim=768)

        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x, H, W, l, l_mask, t, t_mask, p, p_mask):
        # 1. Swin Block feature extraction (unchanged from the original code)
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        for blk in self.blocks:
            blk.H, blk.W = H, W
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, attn_mask)
            else:
                x = blk(x, attn_mask)

        # 2. Channel attention computation (unchanged from the original code)
        z = x.permute(0, 2, 1).mean(dim=2)
        fc_out_1 = self.relu(self.fc1(z))
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))

        x_original, lang_refined = self.cross_modal_fusion(x, l, l_mask)
        x_residual = x_original

        # The remaining pipeline is unchanged
        x_residul_gate = self.context_tanh_gate(x_residual) * x_residual
        op_align = self.object_position_align_blk(x, H, W, t, t_mask, p, p_mask)
        x_add = x_residul_gate + op_align
        x_add = x_add * fc_out_2.unsqueeze(1)
        x = x + x_add

        if self.downsample is not None:
            x_down = self.downsample(x, H, W)
            Wh, Ww = (H + 1) // 2, (W + 1) // 2
            return x_residual, H, W, x_down, Wh, Ww, lang_refined
        else:
            return x_residual, H, W, x, H, W, lang_refined



class DSAB(nn.Module):
    def __init__(self, dim, v_in_channels, l_in_channels, key_channels, value_channels, num_heads=1, dropout=0.0):
        super().__init__()
        self.dim = dim          # visual feature dimension (e.g., 128, 256, 512...)
        self.l_in = l_in_channels # text feature dimension (fixed at 768)

        # 1. Enhanced spatial position branch: dilated convolutions capture long-range dependencies
        self.spatial_pos_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            # dilation=4 enlarges the receptive field, suitable for large remote-sensing targets
            nn.Conv2d(dim, dim, kernel_size=3, padding=4, dilation=4, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )

        # [Core fix]: add a projection layer that maps the varying visual dimension dim to the fixed text dimension 768
        # Solves the mismatch between mat1(128) and mat2(768)
        self.vis_to_lang_proj = nn.Linear(dim, l_in_channels)

        # 2. Visual-guided text enhancement (bi-directional alignment)
        # embed_dim is now fixed to the text dimension 768
        self.vis_to_lang_attn = nn.MultiheadAttention(embed_dim=l_in_channels, num_heads=num_heads)

        # 3. Core cross-attention (unchanged)
        self.cross_attn = SpatialImageTextAttention(
            v_in_channels, l_in_channels, key_channels, value_channels,
            num_heads=num_heads
        )

    def forward(self, x, H, W, t, t_mask, p, p_mask):
        B, HW, C = x.shape

        # --- 1. Spatial context extraction ---
        x_2d = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        spatial_context = self.spatial_pos_conv(x_2d)
        # Generate the spatial weight map [B, HW, C]
        spatial_mask = torch.sigmoid(spatial_context).flatten(2).permute(0, 2, 1)

        # --- 2. Visual-guided text enhancement ---
        # p: [B, 768, seq_len] -> convert to the standard Transformer format [seq_len, B, 768]
        p_in = p.permute(2, 0, 1)

        # Extract the global visual feature and project it to the text dimension
        # x.mean(dim=1) gives [B, dim]; proj maps it to [B, 768]
        vis_global = x.mean(dim=1, keepdim=True)        # [B, 1, dim]
        vis_global = self.vis_to_lang_proj(vis_global) # [B, 1, 768] aligned dimension
        vis_global = vis_global.permute(1, 0, 2)       # [1, B, 768] matches the input format

        # Now query(768), key(768), value(768) have consistent dimensions
        p_enhanced, _ = self.vis_to_lang_attn(
            query=p_in,
            key=vis_global,
            value=vis_global
        )

        # Convert back to [B, 768, seq_len] for later use
        p_out = p_enhanced.permute(1, 2, 0)

        # --- 3. Core cross-modal alignment ---
        # Pixel-level alignment using the enhanced position information p_out
        out = self.cross_attn(x, p_out, p_mask)

        # --- 4. Combine with the spatial weights for the output ---
        return out + out * spatial_mask


class SpatialImageTextAttention(nn.Module):
    def __init__(self, v_in_channels, l_in_channels, key_channels, value_channels, out_channels=None, num_heads=1):
        super().__init__()
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels or value_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads

        self.f_key = nn.Conv1d(l_in_channels, key_channels, 1)
        self.f_query = nn.Sequential(
            nn.Conv1d(v_in_channels, key_channels, 1),
            nn.InstanceNorm1d(key_channels)
        )
        self.f_value = nn.Conv1d(l_in_channels, value_channels, 1)
        self.W = nn.Sequential(
            nn.Conv1d(value_channels, self.out_channels, 1),
            nn.InstanceNorm1d(self.out_channels)
        )

    def forward(self, x, l, l_mask):
        # ===================== Print input dimensions =====================
        # print("x shape:", x.shape)
        # print("l shape:", l.shape)
        # print("l_mask original shape:", l_mask.shape)

        B, HW, C = x.shape
        x = x.permute(0, 2, 1)  # [B, C, HW]
        # Your mask is [B, 20, 1]; squeeze the last dimension directly
        l_mask = l_mask.squeeze(-1)  # [B, 20]
        l_mask = l_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, 20]

        # print("l_mask fixed shape:", l_mask.shape)

        query = self.f_query(x).permute(0, 2, 1)
        key = self.f_key(l)
        value = self.f_value(l)

        h = self.num_heads
        kc = C // h

        q = query.view(B, HW, h, kc).permute(0, 2, 1, 3)
        k = key.view(B, h, kc, -1)
        v = value.view(B, h, kc, -1)

        sim = torch.matmul(q, k) * (kc ** -0.5)

        # print("sim attention matrix shape:", sim.shape)

        # Now it matches 100%
        sim = sim.masked_fill(l_mask == 0, -float('inf'))

        attn = F.softmax(sim, dim=-1)
        out = torch.matmul(attn, v.permute(0, 1, 3, 2))
        out = out.permute(0, 2, 1, 3).reshape(B, HW, C)
        out = self.W(out.permute(0, 2, 1)).permute(0, 2, 1)

        # Bi-directional guidance
        visual_global = x.mean(dim=-1, keepdim=True).permute(0, 2, 1)
        out = out + out * torch.sigmoid(visual_global)

        return out
