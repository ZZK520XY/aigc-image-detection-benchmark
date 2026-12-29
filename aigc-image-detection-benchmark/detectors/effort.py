import os
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .base import BaseDetector

CLIP_REPO = "openai/clip-vit-large-patch14"
SVD_R = 1023
DEFAULT_CHECKPOINT = r"E:\aigc-detect\models\effort\effort_clip_L14_trainOn_sdv14.pth"


class SVDResidualLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, residual_rank: int, bias: bool = True):
        super().__init__()
        self.weight_main = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.S_residual = nn.Parameter(torch.zeros(residual_rank))
        self.U_residual = nn.Parameter(torch.empty(out_features, residual_rank))
        self.V_residual = nn.Parameter(torch.empty(residual_rank, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_main + self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
        return F.linear(x, weight, self.bias)


def _replace_linear(module: nn.Linear, r: int) -> SVDResidualLinear:
    in_f, out_f = module.in_features, module.out_features
    residual_rank = max(min(in_f, out_f) - r, 0)
    return SVDResidualLinear(in_f, out_f, residual_rank, bias=module.bias is not None)


def _apply_svd_residual(model: nn.Module, r: int) -> nn.Module:
    for name, module in list(model.named_children()):
        if "self_attn" in name:
            for sub_name, sub_module in list(module.named_modules()):
                if isinstance(sub_module, nn.Linear):
                    parent = module
                    parts = sub_name.split(".")
                    for p in parts[:-1]:
                        parent = getattr(parent, p)
                    setattr(parent, parts[-1], _replace_linear(sub_module, r))
        else:
            _apply_svd_residual(module, r)
    return model


class EffortModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(pixel_values=pixel_values).pooler_output
        logits = self.head(feat)
        return torch.softmax(logits, dim=1)[:, 1]


class EffortDetector(BaseDetector):
    name = "Effort"

    def __init__(self, checkpoint: Optional[str] = None, device: str = "cuda") -> None:
        super().__init__(device)
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        self.model = None
        self.processor = None

    def load(self) -> None:
        if self.loaded:
            return
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig.from_pretrained(CLIP_REPO)
        backbone = CLIPVisionModel(config)
        _apply_svd_residual(backbone, SVD_R)
        head = nn.Linear(1024, 2)
        model = EffortModel(backbone, head)

        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)

        self.processor = CLIPImageProcessor.from_pretrained(CLIP_REPO)
        self.model = model.to(self.device).eval()
        self.loaded = True

    @torch.no_grad()
    def detect(self, image: Image.Image, **_: Any) -> dict:
        self.load()
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        fake_prob = self.model(pixel_values).item()
        return {
            "detector": self.name,
            "fake_score": float(fake_prob),
            "probability": float(fake_prob),
            "params": {},
        }
