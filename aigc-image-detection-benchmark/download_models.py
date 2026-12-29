import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"E:\aigc-detect\models\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch  # noqa: E402
from diffusers import AutoPipelineForImage2Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402


def main() -> None:
    print("==> 下载 RIGID 依赖: DINOv2-large")
    AutoModel.from_pretrained("facebook/dinov2-large")
    AutoImageProcessor.from_pretrained("facebook/dinov2-large")

    repos = [
        "runwayml/stable-diffusion-v1-5",
        "kandinsky-community/kandinsky-2-1",
    ]
    for repo in repos:
        variant = None if "kandinsky-2" in repo else "fp16"
        print(f"==> 下载 AeroBlade 依赖: {repo}")
        AutoPipelineForImage2Image.from_pretrained(
            repo,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant=variant,
        )

    print("==> 全部模型下载完成")


if __name__ == "__main__":
    main()
