"""Tests for model architecture components."""

import pytest
import torch

from src.models.fusion import AttentionFusion, ChannelAttention, CrossAttention, GatingMechanism
from src.training.losses import CombinedLoss, FocalLoss, LabelSmoothingCrossEntropy


class TestFusionComponents:
    """Test attention-based fusion components."""

    def test_channel_attention_shape(self):
        """Channel attention should preserve input shape."""
        attn = ChannelAttention(in_dim=512)
        x = torch.randn(4, 512)
        out = attn(x)
        assert out.shape == (4, 512)

    def test_cross_attention_shape(self):
        """Cross attention should preserve input shape."""
        attn = CrossAttention(dim=512, num_heads=4)
        x = torch.randn(4, 512)
        context = torch.randn(4, 512)
        out = attn(x, context)
        assert out.shape == (4, 512)

    def test_gating_mechanism(self):
        """Gate outputs should sum to 1."""
        gate = GatingMechanism(dim=512)
        a = torch.randn(4, 512)
        b = torch.randn(4, 512)
        alpha, beta = gate(a, b)
        sums = alpha + beta
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)

    def test_attention_fusion_shape(self):
        """Fusion module should output correct shape."""
        fusion = AttentionFusion(cnn_dim=1280, transformer_dim=768, fusion_dim=512)
        cnn_feat = torch.randn(4, 1280)
        trans_feat = torch.randn(4, 768)
        out = fusion(cnn_feat, trans_feat)
        assert out.shape == (4, 512)

    def test_attention_fusion_different_dims(self):
        """Fusion should handle various input dimensions."""
        for cnn_dim, trans_dim in [(1024, 768), (1792, 1024), (768, 384)]:
            fusion = AttentionFusion(cnn_dim=cnn_dim, transformer_dim=trans_dim, fusion_dim=256)
            cnn_feat = torch.randn(2, cnn_dim)
            trans_feat = torch.randn(2, trans_dim)
            out = fusion(cnn_feat, trans_feat)
            assert out.shape == (2, 256)


class TestLossFunctions:
    """Test custom loss functions."""

    def test_focal_loss_shape(self):
        """Focal loss should return scalar."""
        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 7)
        targets = torch.randint(0, 7, (8,))
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0  # scalar

    def test_focal_loss_with_alpha(self):
        """Focal loss should work with per-class weights."""
        alpha = torch.ones(7) / 7
        loss_fn = FocalLoss(gamma=2.0, alpha=alpha)
        logits = torch.randn(8, 7)
        targets = torch.randint(0, 7, (8,))
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_focal_loss_gamma_zero_matches_ce(self):
        """Focal loss with gamma=0 should be close to cross-entropy."""
        logits = torch.randn(16, 7)
        targets = torch.randint(0, 7, (16,))

        focal = FocalLoss(gamma=0.0)(logits, targets)
        ce = torch.nn.functional.cross_entropy(logits, targets)
        assert torch.allclose(focal, ce, atol=1e-5)

    def test_label_smoothing_loss(self):
        """Label smoothing loss should return scalar and be positive."""
        loss_fn = LabelSmoothingCrossEntropy(smoothing=0.1)
        logits = torch.randn(8, 7)
        targets = torch.randint(0, 7, (8,))
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_combined_loss(self):
        """Combined loss should return scalar."""
        loss_fn = CombinedLoss(focal_gamma=2.0, smoothing=0.1)
        logits = torch.randn(8, 7)
        targets = torch.randint(0, 7, (8,))
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0
        assert loss.item() > 0

    def test_label_smoothing_zero_matches_ce(self):
        """Label smoothing with 0 smoothing should match cross-entropy."""
        logits = torch.randn(16, 7)
        targets = torch.randint(0, 7, (16,))

        smooth = LabelSmoothingCrossEntropy(smoothing=0.0)(logits, targets)
        ce = torch.nn.functional.cross_entropy(logits, targets)
        assert torch.allclose(smooth, ce, atol=1e-5)
