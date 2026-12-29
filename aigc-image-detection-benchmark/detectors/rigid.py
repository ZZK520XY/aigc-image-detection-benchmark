from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .base import BaseDetector

DINOV2_REPO = "facebook/dinov2-large"


class RigidDetector(BaseDetector):
    name = "RIGID"

    def __init__(self, device: str = "cuda") -> None:
        super().__init__(device)
        self.processor = None
        self.model = None

    def load(self) -> None:
        if self.loaded:
            return
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(DINOV2_REPO)
        self.model = AutoModel.from_pretrained(DINOV2_REPO).to(self.device).eval()
        self.loaded = True

    @torch.no_grad()
    def _feature(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).pooler_output

    @torch.no_grad()
    def detect(self, image: Image.Image, lamb: float = 0.05, **_: Any) -> dict:
        self.load()
        x = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        feat = self._feature(x)
        noise = torch.randn_like(x) * lamb
        feat_noisy = self._feature(x + noise)
        sim = F.cosine_similarity(feat, feat_noisy, dim=-1).mean().item()
        fake_score = 1.0 - sim
        return {
            "detector": self.name,
            "fake_score": float(fake_score),
            "similarity": float(sim),
            "params": {"lamb": float(lamb)},
        }
