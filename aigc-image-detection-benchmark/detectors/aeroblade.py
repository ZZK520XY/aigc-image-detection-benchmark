import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Optional

import torch

if not getattr(torch, "_aeroblade_compile_patched", False):
    torch.compile = lambda fn, *args, **kwargs: fn
    torch._aeroblade_compile_patched = True

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AEROBLADE_SRC = PROJECT_ROOT / "aeroblade-main" / "src"
if str(AEROBLADE_SRC) not in sys.path:
    sys.path.insert(0, str(AEROBLADE_SRC))

_inversion_stub = types.ModuleType("aeroblade.inversion")
_inversion_stub.create_pipeline = lambda *a, **k: None
sys.modules["aeroblade.inversion"] = _inversion_stub

from .base import BaseDetector  # noqa: E402

DEFAULT_REPOS = [
    "runwayml/stable-diffusion-v1-5",
    "kandinsky-community/kandinsky-2-1",
]


class AerobladeDetector(BaseDetector):
    name = "AeroBlade"

    def __init__(
        self,
        repo_ids: Optional[list[str]] = None,
        distance_metric: str = "lpips_vgg_2",
        device: str = "cuda",
    ) -> None:
        super().__init__(device)
        self.repo_ids = repo_ids or DEFAULT_REPOS
        self.distance_metric = distance_metric
        self._aes: dict[str, Any] = {}
        self._lpips = None

    def load(self) -> None:
        pass

    def _load_ae(self, repo_id: str):
        if repo_id in self._aes:
            return self._aes[repo_id]
        from diffusers import AutoencoderKL, VQModel

        if "kandinsky" in repo_id:
            ae = VQModel.from_pretrained(
                repo_id, subfolder="movq", torch_dtype=torch.float16
            )
        else:
            ae = AutoencoderKL.from_pretrained(
                repo_id, subfolder="vae", torch_dtype=torch.float16, variant="fp16"
            )
        ae.to(self.device).eval()
        self._aes[repo_id] = ae
        return ae

    def _load_lpips(self):
        if self._lpips is None:
            from aeroblade.distances import _PatchedLPIPS

            self._lpips = _PatchedLPIPS(spatial=True, net="vgg").to(self.device).eval()
        return self._lpips

    @staticmethod
    def _to_tensor(image) -> torch.Tensor:
        from torchvision.transforms.functional import pil_to_tensor

        img = image.convert("RGB").resize((512, 512))
        return (pil_to_tensor(img).float() / 255.0).unsqueeze(0)

    @staticmethod
    def _layer_index(metric: str) -> int:
        return int(metric.rsplit("_", 1)[-1])

    @torch.no_grad()
    def _reconstruct(self, img_t: torch.Tensor, repo_id: str) -> torch.Tensor:
        from diffusers.models import VQModel
        from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img import (
            retrieve_latents,
        )

        ae = self._load_ae(repo_id)
        x = img_t.to(self.device, dtype=ae.dtype) * 2.0 - 1.0
        generator = torch.Generator().manual_seed(1)
        latents = retrieve_latents(ae.encode(x), generator=generator)
        decode_dtype = next(iter(ae.post_quant_conv.parameters())).dtype
        if isinstance(ae, VQModel):
            rec = ae.decode(latents.to(decode_dtype), force_not_quantize=True, return_dict=False)[0]
        else:
            rec = ae.decode(latents.to(decode_dtype), return_dict=False)[0]
        return (rec / 2 + 0.5).clamp(0, 1).float()

    @torch.no_grad()
    def _distances(self, img_t: torch.Tensor, repo_id: str, metrics: list[str]) -> dict[str, float]:
        rec = self._reconstruct(img_t, repo_id)
        lpips = self._load_lpips()
        val, layers = lpips(img_t.to(self.device), rec, retPerLayer=True, normalize=True)
        out: dict[str, float] = {}
        for m in metrics:
            idx = self._layer_index(m)
            raw = val if idx == 0 else layers[idx - 1]
            out[m] = -raw.mean().item()
        return out

    def detect(
        self,
        image,
        repo_ids: Optional[list[str]] = None,
        distance_metric: Optional[str] = None,
        **_: Any,
    ) -> dict:
        repo_ids = repo_ids or self.repo_ids
        distance_metric = distance_metric or self.distance_metric
        img_t = self._to_tensor(image)

        best_repo = repo_ids[0]
        best_distance = -float("inf")
        reconstruction = None
        for repo_id in repo_ids:
            dist = self._distances(img_t, repo_id, [distance_metric])[distance_metric]
            if dist > best_distance:
                best_distance = dist
                best_repo = repo_id
                reconstruction = self._save_reconstruction(self._reconstruct(img_t, repo_id))

        return {
            "detector": self.name,
            "fake_score": best_distance,
            "distance": best_distance,
            "reconstruction_error": -best_distance,
            "best_repo": best_repo,
            "params": {
                "repo_ids": list(repo_ids),
                "distance_metric": distance_metric,
            },
            "reconstruction": reconstruction,
        }

    def detect_metrics(
        self,
        image,
        distance_metrics: list[str],
        repo_ids: Optional[list[str]] = None,
    ) -> dict[str, float]:
        repo_ids = repo_ids or self.repo_ids
        img_t = self._to_tensor(image)
        out: dict[str, float] = {}
        for repo_id in repo_ids:
            for m, d in self._distances(img_t, repo_id, distance_metrics).items():
                if m not in out or d > out[m]:
                    out[m] = d
        return out

    @staticmethod
    def _save_reconstruction(rec: torch.Tensor) -> str:
        from torchvision.transforms.functional import to_pil_image

        path = Path(tempfile.mkdtemp(prefix="aeroblade_rec_")) / "reconstruction.png"
        to_pil_image(rec.squeeze(0)).save(path)
        return str(path)
