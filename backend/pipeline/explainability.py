"""
Explainable AI (XAI) Suite for Diabetic Retinopathy Detection
Paper Baseline: ijo-19-04-637

Dual Visualization:
1. Grad-CAM (Gradient-weighted Class Activation Mapping) on the final convolutional layer
   of the EfficientNet-B0 backbone to locate deep lesion patterns.
2. Additive Self-Attention Spatial Heatmap from the 7x7 (49 patch) Bahdanau attention layer.
3. High-quality blended overlays and base64 serialization for web streaming.
"""

import io
import base64
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """
    Grad-CAM implementation hooked to EfficientNet-B0's terminal convolutional layer.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.features[-1]
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Generates 2D Grad-CAM heatmap normalized between 0 and 1.
        input_tensor: [1, 3, 224, 224]
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits, _ = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(logits, dim=-1).item()

        # Backward pass on the score of target_class
        score = logits[0, target_class]
        score.backward(retain_graph=True)

        # Global average pool of gradients
        gradients = self.gradients.detach()      # [1, 1280, 7, 7]
        activations = self.activations.detach()  # [1, 1280, 7, 7]

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, 1280, 1, 1]
        cam = torch.sum(weights * activations, dim=1).squeeze(0)    # [7, 7]
        cam = F.relu(cam)  # Discard negative contributions

        cam_np = cam.cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np


def generate_attention_heatmap(attn_weights: np.ndarray or torch.Tensor, target_size=(224, 224)) -> np.ndarray:
    """
    Reshapes (49,) attention weights to (7, 7) and upsamples to target fundus dimensions.
    """
    if isinstance(attn_weights, torch.Tensor):
        attn_weights = attn_weights.detach().cpu().numpy()

    attn_flat = attn_weights.flatten()
    if len(attn_flat) != 49:
        # Fallback if no attention weights
        return np.zeros(target_size, dtype=np.float32)

    grid_7x7 = attn_flat.reshape(7, 7)
    heatmap = cv2.resize(grid_7x7, target_size, interpolation=cv2.INTER_CUBIC)

    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max > h_min:
        heatmap = (heatmap - h_min) / (h_max - h_min)
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap


def blend_heatmap(fundus_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55, colormap=cv2.COLORMAP_JET) -> tuple:
    """
    Blends fundus RGB image with a normalized [0, 1] heatmap.
    Returns:
        colored_map_rgb: uint8 [H, W, 3]
        blended_overlay_rgb: uint8 [H, W, 3]
    """
    if fundus_rgb.max() <= 1.0:
        fundus_rgb = (fundus_rgb * 255).astype(np.uint8)

    H, W = fundus_rgb.shape[:2]
    if heatmap.shape[:2] != (H, W):
        heatmap = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_CUBIC)

    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    colored_map = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_map_rgb = cv2.cvtColor(colored_map, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(fundus_rgb, 1.0 - alpha, colored_map_rgb, alpha, 0)
    return colored_map_rgb, blended


def image_to_base64(img_rgb: np.ndarray, format: str = "PNG") -> str:
    """
    Converts RGB numpy array into a base64 Data URI string.
    """
    if img_rgb.max() <= 1.0:
        img_rgb = (img_rgb * 255).astype(np.uint8)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(f".{format.lower()}", img_bgr)
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/{format.lower()};base64,{b64_str}"


def generate_explainability_suite(
    model,
    input_tensor: torch.Tensor,
    fundus_rgb: np.ndarray,
    clahe_rgb: np.ndarray = None,
    alpha: float = 0.55,
    target_class: int = None
) -> dict:
    """
    End-to-end explainability generation for clinical inference:
    Runs inference, generates Grad-CAM & Attention heatmaps, and serializes
    all artifacts to base64 strings.
    """
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    # 1. Forward Pass
    model.eval()
    with torch.no_grad():
        logits, attn_weights = model(input_tensor)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy().tolist()
        pred_class = target_class if target_class is not None else int(np.argmax(probs))

    # 2. Grad-CAM
    cam_generator = GradCAM(model)
    gradcam_map = cam_generator.generate_cam(input_tensor, target_class=pred_class)
    gradcam_colored, gradcam_overlay = blend_heatmap(fundus_rgb, gradcam_map, alpha=alpha)

    # 3. Attention Heatmap
    if attn_weights is not None:
        attn_map = generate_attention_heatmap(attn_weights[0], target_size=fundus_rgb.shape[:2])
    else:
        attn_map = np.zeros(fundus_rgb.shape[:2], dtype=np.float32)
    attn_colored, attn_overlay = blend_heatmap(fundus_rgb, attn_map, alpha=alpha)

    # 4. Base64 encoding
    suite = {
        "predicted_class": pred_class,
        "probabilities": probs,
        "raw_fundus_b64": image_to_base64(fundus_rgb),
        "clahe_fundus_b64": image_to_base64(clahe_rgb) if clahe_rgb is not None else image_to_base64(fundus_rgb),
        "gradcam_heatmap_b64": image_to_base64(gradcam_colored),
        "gradcam_overlay_b64": image_to_base64(gradcam_overlay),
        "attention_heatmap_b64": image_to_base64(attn_colored),
        "attention_overlay_b64": image_to_base64(attn_overlay)
    }

    return suite


# Compatibility wrappers
def create_gradcam_overlay(original_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    _, blended = blend_heatmap(original_rgb, heatmap, alpha=alpha)
    return blended

numpy_to_base64 = image_to_base64

def _gradcam_generate_compat(self, input_tensor: torch.Tensor, target_class: int = None):
    heatmap = self.generate_cam(input_tensor, target_class=target_class)
    with torch.no_grad():
        logits, _ = self.model(input_tensor)
        probs = F.softmax(logits, dim=-1)
        pred_class = torch.argmax(probs, dim=-1).item() if target_class is None else target_class
        conf = probs[0, pred_class].item()
    return heatmap, pred_class, conf

GradCAM.generate = _gradcam_generate_compat

