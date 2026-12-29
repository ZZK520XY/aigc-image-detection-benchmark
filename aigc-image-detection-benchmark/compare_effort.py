import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

DATA = Path(r"E:\aigc-detect\data\aigc_clean")
REAL_DIR = DATA / "real"
FAKE_DIR = DATA / "fake"
OUT = ROOT / "results"
SCORES = OUT / "scores_clean.csv"


def sweep(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    lo, hi = float(np.min(y_score)), float(np.max(y_score))
    grid = np.linspace(lo, hi, 300)
    best = None
    for t in grid:
        pred = (y_score >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if best is None or f1 > best["f1"]:
            best = {
                "threshold": t,
                "f1": f1,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "specificity": recall_score(y_true, pred, pos_label=0, zero_division=0),
                "accuracy": accuracy_score(y_true, pred),
            }
    return {"auc": auc, "ap": ap, "best": best, "fpr": fpr, "tpr": tpr}


def main():
    df = pd.read_csv(SCORES).dropna()
    files = df["file"].tolist()
    labels = df["label"].values

    from detectors.effort_trained import EffortTrainedDetector

    d = EffortTrainedDetector()
    scores = []
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        scores.append(d.detect(img)["fake_score"])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")

    df["effort_trained"] = scores
    df.to_csv(OUT / "scores_all_v2.csv", index=False)

    variants = {"Effort(官方)": df["effort"].values, "Effort(自训)": df["effort_trained"].values}
    rows = []
    curves = {}
    for name, sc in variants.items():
        r = sweep(labels, sc)
        b = r["best"]
        curves[name] = r
        rows.append(
            {
                "方法": name,
                "AUC": round(r["auc"], 4),
                "AP": round(r["ap"], 4),
                "最优阈值": round(float(b["threshold"]), 4),
                "准确率": round(float(b["accuracy"]), 4),
                "精确率": round(float(b["precision"]), 4),
                "召回率": round(float(b["recall"]), 4),
                "特异度": round(float(b["specificity"]), 4),
                "F1": round(float(b["f1"]), 4),
            }
        )

    table = pd.DataFrame(rows)
    print("=== 官方 Effort vs 自训 Effort（干净测试集） ===")
    print(table.to_string(index=False))
    table.to_csv(OUT / "effort_official_vs_trained.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name in variants:
        c = curves[name]
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC={c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("FPR (1-特异度)")
    ax.set_ylabel("TPR (召回率)")
    ax.set_title("官方 Effort vs 自训 Effort ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "effort_official_vs_trained_roc.png", dpi=150)
    plt.close(fig)

    print("\n图表已保存")
    print("  ", OUT / "effort_official_vs_trained_roc.png")


if __name__ == "__main__":
    main()
