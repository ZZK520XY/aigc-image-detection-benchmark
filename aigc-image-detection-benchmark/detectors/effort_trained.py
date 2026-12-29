import os
from typing import Any, Optional

import torch
import torch.nn as nn
from PIL import Image

from .base import BaseDetector
from .effort import _apply_svd_residual

CLIP_REPO = "openai/clip-vit-large-patch14"
SVD_R = 1023
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_CHECKPOINT = r"E:\aigc-detect\models\effort_trained\model_epoch_19.pth"


class EffortTrainedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from transformers import CLIPConfig, CLIPModel

        config = CLIPConfig.from_pretrained(CLIP_REPO)
        self.model = CLIPModel(config)
        _apply_svd_residual(self.model.vision_model, SVD_R)
        self.fc = nn.Linear(1024, 1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.model.vision_model(pixel_values=pixel_values).pooler_output
        return self.fc(features)


class EffortTrainedDetector(BaseDetector):
    name = "Effort(自训)"

    def __init__(self, checkpoint: Optional[str] = None, device: str = "cuda") -> None:
        super().__init__(device)
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        self.model = None
        self.transform = None

    def load(self) -> None:
        if self.loaded:
            return
        from torchvision import transforms

        model = EffortTrainedModel()
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)

        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(CLIP_MEAN, CLIP_STD),
            ]
        )
        self.model = model.to(self.device).eval()
        self.loaded = True

    @torch.no_grad()
    def detect(self, image: Image.Image, **_: Any) -> dict:
        self.load()
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        logit = self.model(x).item()
        fake_prob = float(torch.sigmoid(torch.tensor(logit)).item())
        return {
            "detector": self.name,
            "fake_score": fake_prob,
            "logit": float(logit),
            "params": {},
        }
