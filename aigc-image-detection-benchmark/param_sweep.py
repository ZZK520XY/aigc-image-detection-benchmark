import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

DATA = Path(r"E:\aigc-detect\data\aigc")
REAL_DIR = DATA / "real"
FAKE_DIR = DATA / "fake"
OUT = ROOT / "results"
REPOS = ["runwayml/stable-diffusion-v1-5", "kandinsky-community/kandinsky-2-1"]


def rigid_sweep() -> pd.DataFrame:
    from detectors.rigid import RigidDetector

    d = RigidDetector()
    real = sorted(REAL_DIR.glob("*.png"))
    fake = sorted(FAKE_DIR.glob("*.png"))
    lams = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15]
    rows = []
    for lam in lams:
        sr = [d.detect(Image.open(p).convert("RGB"), lamb=lam)["fake_score"] for p in real]
        sf = [d.detect(Image.open(p).convert("RGB"), lamb=lam)["fake_score"] for p in fake]
        auc = roc_auc_score([0] * len(sr) + [1] * len(sf), sr + sf)
        rows.append({"lamb": lam, "auc": round(auc, 4)})
        print(f"RIGID lamb={lam}: AUC={auc:.4f}")
    return pd.DataFrame(rows)


def aero_sweep() -> pd.DataFrame:
    from detectors.aeroblade import AerobladeDetector

    d = AerobladeDetector()
    real = sorted(REAL_DIR.glob("*.png"))
    fake = sorted(FAKE_DIR.glob("*.png"))
    metrics = ["lpips_vgg_0", "lpips_vgg_1", "lpips_vgg_2", "lpips_vgg_3", "lpips_vgg_4"]

    per_image = []
    for p in real + fake:
        img = Image.open(p).convert("RGB")
        label = 0 if p.parent == REAL_DIR else 1
        scores = d.detect_metrics(img, metrics)
        per_image.append((label, scores))

    rows = []
    for m in metrics:
        sr = [scores[m] for label, scores in per_image if label == 0]
        sf = [scores[m] for label, scores in per_image if label == 1]
        auc = roc_auc_score([0] * len(sr) + [1] * len(sf), sr + sf)
        rows.append({"metric": m, "auc": round(auc, 4)})
        print(f"AeroBlade {m}: AUC={auc:.4f}")
    return pd.DataFrame(rows)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rigid_df = rigid_sweep()
    rigid_df.to_csv(OUT / "rigid_lamb_sweep.csv", index=False)

    aero_df = aero_sweep()
    aero_df.to_csv(OUT / "aero_metric_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(rigid_df["lamb"], rigid_df["auc"], marker="o")
    axes[0].set_xlabel("噪声强度 λ")
    axes[0].set_ylabel("AUC")
    axes[0].set_title("RIGID: λ 对检测性能的影响")
    axes[1].bar(aero_df["metric"], aero_df["auc"])
    axes[1].set_xlabel("LPIPS 层")
    axes[1].set_ylabel("AUC")
    axes[1].set_title("AeroBlade: 距离度量层的影响")
    plt.setp(axes[1].get_xticklabels(), rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "param_sweep.png", dpi=150)
    print("==> 参数对比图保存到", OUT / "param_sweep.png")


if __name__ == "__main__":
    main()
