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
SHARDS = ["data/test-00002-of-00060.parquet", "data/test-00003-of-00060.parquet"]
OUT = Path(r"E:\aigc-detect\data\aigc_clean")
N_REAL = 300
N_FAKE_PER_GEN = 18


def main() -> None:
    real_dir = OUT / "real"
    fake_dir = OUT / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    n_real = 0
    fake_counts: dict[int, int] = defaultdict(int)

    for shard in SHARDS:
        print("下载", shard)
        p = hf_hub_download(DATASET, shard, repo_type="dataset")
        t = pq.read_table(p)
        for i in range(t.num_rows):
            label = t.column("label")[i].as_py()
            gen = t.column("generator")[i].as_py()
            if label == 0 and n_real < N_REAL:
                n_real += 1
                img = Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])).convert("RGB").resize((512, 512))
                img.save(real_dir / f"real_{n_real:04d}.png")
            elif label == 1 and fake_counts[gen] < N_FAKE_PER_GEN:
                fake_counts[gen] += 1
                img = Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])).convert("RGB").resize((512, 512))
                img.save(fake_dir / f"fake_gen{gen}_{fake_counts[gen]:03d}.png")
            if n_real >= N_REAL and sum(fake_counts.values()) >= N_FAKE_PER_GEN * 17:
                break

    print("真实图:", n_real)
    print("生成图:", sum(fake_counts.values()))
    print("各生成器:", dict(sorted(fake_counts.items())))


if __name__ == "__main__":
    main()
