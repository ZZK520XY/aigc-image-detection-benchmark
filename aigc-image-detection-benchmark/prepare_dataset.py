import io
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"E:\aigc-detect\models\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

DATASET = "TheKernel01/AIGC-Detection-Benchmark"
SHARD = "data/test-00000-of-00060.parquet"
OUT = Path(r"E:\aigc-detect\data\aigc")
N_REAL = 150
N_FAKE_PER_GEN = 9


def main() -> None:
    p = hf_hub_download(DATASET, SHARD, repo_type="dataset")
    t = pq.read_table(p)

    real_dir = OUT / "real"
    fake_dir = OUT / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    n_real_saved = 0
    fake_counts: dict[int, int] = defaultdict(int)

    for i in range(t.num_rows):
        label = t.column("label")[i].as_py()
        gen = t.column("generator")[i].as_py()
        img_bytes = t.column("image")[i].as_py()["bytes"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((512, 512))

        if label == 0:
            if n_real_saved >= N_REAL:
                continue
            n_real_saved += 1
            img.save(real_dir / f"real_{n_real_saved:04d}.png")
        else:
            if fake_counts[gen] >= N_FAKE_PER_GEN:
                continue
            fake_counts[gen] += 1
            img.save(fake_dir / f"fake_gen{gen}_{fake_counts[gen]:03d}.png")

    print("real saved:", n_real_saved)
    print("fake saved:", sum(fake_counts.values()))
    print("per-generator:", dict(sorted(fake_counts.items())))


if __name__ == "__main__":
    main()
