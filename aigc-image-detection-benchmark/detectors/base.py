from abc import ABC, abstractmethod
from typing import Any

import PIL.Image


class BaseDetector(ABC):
    name = "base"

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.loaded = False

    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def detect(self, image: PIL.Image.Image, **params: Any) -> dict:
        pass

    @staticmethod
    def verdict(fake_score: float, threshold: float) -> tuple[bool, str]:
        is_fake = fake_score >= threshold
        label = "AI生成" if is_fake else "真实"
        return is_fake, label
