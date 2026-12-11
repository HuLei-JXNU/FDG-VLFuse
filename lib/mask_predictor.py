import torch
from torch import nn
from torch.nn import functional as F
import torch.fft


def FDG(patch_features, K_ratio=0.35, cutoff=0.5):
    """Frequency-domain gating (FDG).

    Applies a true Gaussian low-pass filter along the feature-channel spectrum,
    then keeps the most stable (smooth) patches and aggregates them into a
    foreground cls token.

    Args:
        patch_features: [B, N, C] token features.
        K_ratio: fraction of the most stable patches to keep.
        cutoff: normalized cutoff frequency in (0, 1]; smaller keeps fewer
            high-frequency components.
    """
    B, N, C = patch_features.shape
    dtype = patch_features.dtype
    x = patch_features.float()

    x_fft = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(C, device=x.device)
    sigma = max(cutoff * float(freqs.max()), 1e-6)
    gain = torch.exp(-0.5 * (freqs / sigma) ** 2)  # Gaussian low-pass
    x_lp = torch.fft.irfft(x_fft * gain, n=C, dim=-1).to(dtype)

    stability = x_lp / (torch.abs(x_lp - patch_features) + 1e-6)
    patch_score = stability.mean(dim=-1)

    K = max(1, int(N * K_ratio))
    topk_val, topk_idx = torch.topk(patch_score, K, dim=-1)

    cls_tokens = []
    for b in range(B):
        sel = patch_features[b, topk_idx[b]]
        cls = sel.mean(dim=0, keepdim=True)
        cls_tokens.append(cls)
    return torch.cat(cls_tokens, dim=0)


class SimpleDecoding(nn.Module):
    def __init__(self, c4_dims, factor=2, lang_dim=768):
        super().__init__()

        hidden_size = c4_dims // factor
        c4_size = c4_dims
        c3_size = c4_dims // factor
        c2_size = c4_dims // (factor**2)
        c1_size = c4_dims // (factor**3)

        # ==================== Text projection enhancement ====================
        self.lang_in_proj = nn.Linear(1024, lang_dim)
        self.lang_proj = nn.Sequential(
            nn.Linear(lang_dim, c4_size),
            nn.LayerNorm(c4_size),
            nn.GELU()
        )

        # Text-guided attention
        self.text_guided_attn = nn.MultiheadAttention(embed_dim=c4_size, num_heads=2, batch_first=True)

        # ==================== BN -> GN for better stability ====================
        norm_ = lambda dim: nn.GroupNorm(8, dim)

        # Stage 4
        self.conv1_4 = nn.Conv2d(c4_size + c3_size, hidden_size, 3, padding=1, bias=False)
        self.norm1_4 = norm_(hidden_size)
        self.conv2_4 = nn.Conv2d(hidden_size, hidden_size, 3, padding=1, bias=False)
        self.norm2_4 = norm_(hidden_size)

        # Stage 3
        self.conv1_3 = nn.Conv2d(hidden_size + c2_size, hidden_size, 3, padding=1, bias=False)
        self.norm1_3 = norm_(hidden_size)
        self.conv2_3 = nn.Conv2d(hidden_size, hidden_size, 3, padding=1, bias=False)
        self.norm2_3 = norm_(hidden_size)

        # Stage 2
        self.conv1_2 = nn.Conv2d(hidden_size + c1_size, hidden_size, 3, padding=1, bias=False)
        self.norm1_2 = norm_(hidden_size)
        self.conv2_2 = nn.Conv2d(hidden_size, hidden_size, 3, padding=1, bias=False)
        self.norm2_2 = norm_(hidden_size)

        # Final
        self.final_refine = nn.Sequential(
            nn.Conv2d(hidden_size, hidden_size, 3, padding=1, bias=False),
            norm_(hidden_size),
            nn.GELU(),
            nn.Conv2d(hidden_size, 2, 1)
        )

        self.act = nn.GELU()

    def forward(self, x_c4, x_c3, x_c2, x_c1, lang_feat):
        B, C, H, W = x_c4.shape

        # ==================== Text enhancement ====================
        lang_feat = self.lang_in_proj(lang_feat)
        lang = self.lang_proj(lang_feat).unsqueeze(1)

        # ==================== FDG foreground cleaning ====================
        patches = x_c4.flatten(2).transpose(1, 2)
        clean_cls = FDG(patches).view(B, C, 1, 1)
        x_c4 = x_c4 * 0.8 + clean_cls  # soft residual for better stability

        # ==================== Text attention enhancement ====================
        vis = x_c4.flatten(2).transpose(1, 2)
        attn_out, _ = self.text_guided_attn(query=vis, key=lang, value=lang)
        vis_refined = vis + attn_out
        x_c4_refined = vis_refined.transpose(1, 2).view(B, C, H, W)

        # ==================== Unified upsampling (precise alignment) ====================
        x = F.interpolate(x_c4_refined, size=x_c3.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x_c3], dim=1)
        x = self.act(self.norm1_4(self.conv1_4(x)))
        x = self.act(self.norm2_4(self.conv2_4(x)))

        x = F.interpolate(x, size=x_c2.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x_c2], dim=1)
        x = self.act(self.norm1_3(self.conv1_3(x)))
        x = self.act(self.norm2_3(self.conv2_3(x)))

        x = F.interpolate(x, size=x_c1.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, x_c1], dim=1)
        x = self.act(self.norm1_2(self.conv1_2(x)))
        x = self.act(self.norm2_2(self.conv2_2(x)))

        return self.final_refine(x)
