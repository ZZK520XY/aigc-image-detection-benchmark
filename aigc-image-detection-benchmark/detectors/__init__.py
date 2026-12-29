import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"E:\aigc-detect\models\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from .base import BaseDetector
from .rigid import RigidDetector
from .aeroblade import AerobladeDetector
from .effort import EffortDetector
from .effort_trained import EffortTrainedDetector
from .fusion import FusionDetector

__all__ = [
    "BaseDetector",
    "RigidDetector",
    "AerobladeDetector",
    "EffortDetector",
    "EffortTrainedDetector",
    "FusionDetector",
]
