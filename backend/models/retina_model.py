"""
Hybrid CNN-LSTM Attention Network for Automated Diabetic Retinopathy Detection and Severity Grading
Paper Baseline: ijo-19-04-637 (IEEE Capstone Project Architecture)

Architecture Overview:
1. Feature Extractor: Pretrained EfficientNet-B0 preserving 7x7 spatial feature maps (in_features=1280).
2. Positional Embedding: Learnable 2D positional embeddings for 49 spatial tokens (7x7 retinal grid).
3. Sequential Context: Bidirectional LSTM (hidden_dim=256) modeling retinal quadrant sweeping dynamics.
4. Additive Attention: Bahdanau-style self-attention producing context vectors and (B, 49) attention heatmaps.
5. Classification Head: 5 ICDR classes (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative).
6. IEEE Ablation Modes:
   - 'cnn_only' (Baseline)
   - 'cnn_attention' (Ablation 1)
   - 'cnn_bilstm' (Ablation 2)
   - 'cnn_bilstm_attention' (Proposed Full System)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class AdditiveSelfAttention(nn.Module):
    """
    Bahdanau-style Additive Self-Attention Layer.
    Computes importance scores for each spatial token in the sequence:
        energy = tanh(W * h + b)
        score = v^T * energy
        alpha = softmax(score)
        context = sum(alpha * h)
    """
    def __init__(self, in_features: int, hidden_dim: int = 128):
        super(AdditiveSelfAttention, self).__init__()
        self.W = nn.Linear(in_features, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, seq_features: torch.Tensor):
        # seq_features: [B, T=49, in_features]
        energy = torch.tanh(self.W(seq_features))     # [B, 49, hidden_dim]
        scores = self.v(energy).squeeze(-1)           # [B, 49]
        attn_weights = F.softmax(scores, dim=-1)      # [B, 49]
        
        # Weighted context vector: [B, in_features]
        context = torch.bmm(attn_weights.unsqueeze(1), seq_features).squeeze(1)
        return context, attn_weights


class HybridRetinaNet(nn.Module):
    """
    Hybrid CNN-BiLSTM-Attention Network supporting 4 IEEE Ablation Modes.
    """
    SUPPORTED_MODES = ["cnn_only", "cnn_attention", "cnn_bilstm", "cnn_bilstm_attention"]

    def __init__(
        self,
        num_classes: int = 5,
        mode: str = "cnn_bilstm_attention",
        lstm_hidden_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.3,
        backbone: str = "efficientnet_b0",
        **kwargs
    ):
        super(HybridRetinaNet, self).__init__()
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Choose from {self.SUPPORTED_MODES}")
        self.mode = mode
        self.num_classes = num_classes

        # 1. Pretrained EfficientNet-B0 Backbone
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        efficientnet = models.efficientnet_b0(weights=weights)
        self.features = efficientnet.features  # Output: [B, 1280, 7, 7] for 224x224 input
        self.in_features = 1280
        self.num_tokens = 49  # 7 x 7 grid

        # 2. Learnable 2D Positional Embeddings for 49 retinal quadrant tokens
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_tokens, self.in_features) * 0.02)

        # 3. Sequential Context: Bidirectional LSTM
        self.lstm_hidden_dim = lstm_hidden_dim
        self.bilstm = nn.LSTM(
            input_size=self.in_features,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.lstm_out_dim = lstm_hidden_dim * 2  # 512

        # 4. Attention Layers
        self.attention_lstm = AdditiveSelfAttention(in_features=self.lstm_out_dim, hidden_dim=128)
        self.attention_cnn = AdditiveSelfAttention(in_features=self.in_features, hidden_dim=128)

        # 5. Mode-specific Classifier Heads
        if self.mode in ["cnn_only", "cnn_attention"]:
            head_in_dim = self.in_features  # 1280
        else:  # cnn_bilstm, cnn_bilstm_attention
            head_in_dim = self.lstm_out_dim  # 512

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns spatial feature map [B, 1280, 7, 7]."""
        return self.features(x)

    def forward(self, x: torch.Tensor):
        """
        Forward pass according to the active ablation mode:
        Returns:
            logits: [B, num_classes]
            attn_weights: [B, 49] or None
        """
        # Step A: Convolutional Feature Extraction [B, 1280, 7, 7]
        feats = self.features(x)
        B, C, H, W = feats.shape

        if self.mode == "cnn_only":
            # Baseline: Global Average Pooling over 7x7 spatial map
            pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)  # [B, 1280]
            logits = self.classifier(pooled)                          # [B, 5]
            return logits, None

        # Reshape 7x7 grid into sequence of 49 tokens [B, 49, 1280]
        tokens = feats.flatten(2).permute(0, 2, 1)

        # Add learnable 2D positional embeddings
        tokens = tokens + self.pos_embedding

        if self.mode == "cnn_attention":
            # Ablation 1: Spatial Additive Attention directly on CNN tokens
            context, attn_weights = self.attention_cnn(tokens)        # [B, 1280], [B, 49]
            logits = self.classifier(context)                         # [B, 5]
            return logits, attn_weights

        # Pass through BiLSTM for sequential quadrant sweeps
        lstm_out, _ = self.bilstm(tokens)                             # [B, 49, 512]

        if self.mode == "cnn_bilstm":
            # Ablation 2: Mean-pooling over BiLSTM sequence
            pooled = lstm_out.mean(dim=1)                             # [B, 512]
            logits = self.classifier(pooled)                          # [B, 5]
            return logits, None

        if self.mode == "cnn_bilstm_attention":
            # Proposed Full System: BiLSTM representations weighted by Additive Attention
            context, attn_weights = self.attention_lstm(lstm_out)     # [B, 512], [B, 49]
            logits = self.classifier(context)                         # [B, 5]
            return logits, attn_weights

        raise RuntimeError(f"Unhandled mode: {self.mode}")


def verify_architecture():
    """
    Verification check executing a dummy input tensor through all 4 ablation modes.
    """
    print("=" * 70)
    print("IEEE ABLATION SUITE ARCHITECTURE VERIFICATION (Hybrid CNN-LSTM Attention)")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(2, 3, 224, 224, device=device)
    print(f"Device: {device} | Input Tensor: {tuple(dummy_input.shape)}")

    for mode in HybridRetinaNet.SUPPORTED_MODES:
        model = HybridRetinaNet(num_classes=5, mode=mode, pretrained=False).to(device)
        model.eval()
        
        with torch.no_grad():
            logits, attn = model(dummy_input)

        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        attn_shape = tuple(attn.shape) if attn is not None else "None"
        
        print(f"Mode: {mode:<22} | Parameters: {params:,} | Logits: {tuple(logits.shape)} | Attn: {attn_shape}")
        assert logits.shape == (2, 5), f"Expected logits shape (2, 5), got {logits.shape}"
        if "attention" in mode:
            assert attn.shape == (2, 49), f"Expected attn shape (2, 49), got {attn.shape}"
            assert torch.allclose(attn.sum(dim=-1), torch.ones(2, device=device), atol=1e-4), "Attention must sum to 1.0"

    print("=" * 70)
    print("All 4 IEEE ablation modes successfully verified with valid tensor dynamics!")
    print("=" * 70)


# Architecture Alias
HybridCNNLSTMAttention = HybridRetinaNet


if __name__ == "__main__":
    verify_architecture()
