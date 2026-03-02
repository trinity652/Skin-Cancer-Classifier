"""Attention-based feature fusion for dual-stream hybrid models.

Implements adaptive attention mechanisms to fuse features from CNN
(ConvNeXt/EfficientNet) and Transformer (ViT/Swin) branches.

References:
- MedFusionNet (2025): ConvNeXt + ViT fusion -> 98.80% on HAM10000
- SkinEHDLF (2025): ConvNeXt + EfficientNetV2 + Swin -> 98.76% on ISIC 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention.

    Learns to weight feature channels based on their importance,
    suppressing less informative channels and amplifying relevant ones.
    """

    def __init__(self, in_dim: int, reduction: int = 4):
        super().__init__()
        mid_dim = max(in_dim // reduction, 1)
        self.attention = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, in_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.attention(x)
        return x * weights


class CrossAttention(nn.Module):
    """Cross-attention module for inter-branch feature interaction.

    Allows CNN features to attend to transformer features and vice versa,
    enabling information exchange between the two representation spaces.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Compute cross-attention.

        Args:
            x: Query features (B, dim).
            context: Key/value features (B, dim).

        Returns:
            Attended features (B, dim).
        """
        B = x.shape[0]

        # Reshape for multi-head attention: (B, dim) -> (B, 1, dim) for sequence dimension
        q = self.query(x).view(B, self.num_heads, self.head_dim)
        k = self.key(context).view(B, self.num_heads, self.head_dim)
        v = self.value(context).view(B, self.num_heads, self.head_dim)

        # Scaled dot-product attention
        attn = torch.sum(q * k, dim=-1, keepdim=True) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = (attn * v).reshape(B, -1)
        out = self.out_proj(out)
        return self.norm(out + x)


class GatingMechanism(nn.Module):
    """Learnable gating for balancing branch contributions.

    Computes a soft gate (0-1) that controls how much each branch
    contributes to the final fused representation.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute gating weights.

        Args:
            feat_a: Features from branch A (B, dim).
            feat_b: Features from branch B (B, dim).

        Returns:
            Tuple of (alpha, beta) gating weights.
        """
        combined = torch.cat([feat_a, feat_b], dim=-1)
        alpha = self.gate(combined)
        beta = 1.0 - alpha
        return alpha, beta


class AttentionFusion(nn.Module):
    """Adaptive attention-based feature fusion module.

    Fuses features from CNN and Transformer branches using:
    1. Projection to shared dimension
    2. Channel attention on each branch
    3. Cross-attention for inter-branch interaction
    4. Gating mechanism for adaptive weighting
    """

    def __init__(
        self,
        cnn_dim: int,
        transformer_dim: int,
        fusion_dim: int = 512,
        num_heads: int = 4,
    ):
        """Initialize the fusion module.

        Args:
            cnn_dim: Feature dimension from CNN backbone.
            transformer_dim: Feature dimension from transformer backbone.
            fusion_dim: Shared dimension for fusion.
            num_heads: Number of attention heads for cross-attention.
        """
        super().__init__()

        # Project both branches to shared dimension
        self.cnn_proj = nn.Sequential(
            nn.Linear(cnn_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.transformer_proj = nn.Sequential(
            nn.Linear(transformer_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )

        # Channel attention for each branch
        self.cnn_channel_attn = ChannelAttention(fusion_dim)
        self.transformer_channel_attn = ChannelAttention(fusion_dim)

        # Cross-attention
        self.cnn_cross_attn = CrossAttention(fusion_dim, num_heads)
        self.transformer_cross_attn = CrossAttention(fusion_dim, num_heads)

        # Gating
        self.gate = GatingMechanism(fusion_dim)

        # Final fusion layer
        self.fusion_norm = nn.LayerNorm(fusion_dim)

    def forward(
        self, cnn_features: torch.Tensor, transformer_features: torch.Tensor
    ) -> torch.Tensor:
        """Fuse CNN and transformer features.

        Args:
            cnn_features: Features from CNN backbone (B, cnn_dim).
            transformer_features: Features from transformer backbone (B, transformer_dim).

        Returns:
            Fused features (B, fusion_dim).
        """
        # Project to shared dimension
        cnn_feat = self.cnn_proj(cnn_features)
        trans_feat = self.transformer_proj(transformer_features)

        # Channel attention
        cnn_feat = self.cnn_channel_attn(cnn_feat)
        trans_feat = self.transformer_channel_attn(trans_feat)

        # Cross-attention: each branch attends to the other
        cnn_attended = self.cnn_cross_attn(cnn_feat, trans_feat)
        trans_attended = self.transformer_cross_attn(trans_feat, cnn_feat)

        # Gated fusion
        alpha, beta = self.gate(cnn_attended, trans_attended)
        fused = alpha * cnn_attended + beta * trans_attended

        return self.fusion_norm(fused)
