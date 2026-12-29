from typing import Any

import numpy as np
from PIL import Image

from .aeroblade import AerobladeDetector
from .base import BaseDetector
from .rigid import RigidDetector

RIGID_MIN, RIGID_MAX = 0.0006, 0.1907
AERO_MIN, AERO_MAX = -0.0735, -0.0034


class FusionDetector(BaseDetector):
    name = "融合(RIGID+AeroBlade)"

    def __init__(self, device: str = "cuda") -> None:
        super().__init__(device)
        self.rigid = RigidDetector()
        self.aero = AerobladeDetector(device=device)

    def load(self) -> None:
        if self.loaded:
            return
        self.rigid.load()
        self.aero.load()
        self.loaded = True

    @staticmethod
    def _norm(x: float, lo: float, hi: float) -> float:
        return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))

    def detect(self, image: Image.Image, **_: Any) -> dict:
        self.load()
        r = self.rigid.detect(image, lamb=0.05)["fake_score"]
        a = self.aero.detect(image)["fake_score"]
        r_norm = self._norm(r, RIGID_MIN, RIGID_MAX)
        a_norm = self._norm(a, AERO_MIN, AERO_MAX)
        fusion = float((r_norm + a_norm) / 2.0)
        return {
            "detector": self.name,
            "fake_score": fusion,
            "rigid": r,
            "aero": a,
            "rigid_norm": r_norm,
            "aero_norm": a_norm,
            "params": {},
        }
