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


def run_and_cache() -> pd.DataFrame:
    if SCORES.exists():
        print("读取缓存:", SCORES)
        return pd.read_csv(SCORES)

    from detectors.aeroblade import AerobladeDetector
    from detectors.effort import EffortDetector
    from detectors.effort_trained import EffortTrainedDetector
    from detectors.rigid import RigidDetector

    real = sorted(REAL_DIR.glob("*.png"))
    fake = sorted(FAKE_DIR.glob("*.png"))
    files = [str(p) for p in real + fake]
    labels = [0] * len(real) + [1] * len(fake)

    rigid = RigidDetector()
    aero = AerobladeDetector()
    eff = EffortDetector()
    eff_t = EffortTrainedDetector()

    r_s, a_s, e_s, et_s = [], [], [], []
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        r_s.append(rigid.detect(img, lamb=0.05)["fake_score"])
        a_s.append(aero.detect(img)["fake_score"])
        e_s.append(eff.detect(img)["fake_score"])
        et_s.append(eff_t.detect(img)["fake_score"])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")

    df = pd.DataFrame(
        {"file": files, "label": labels, "rigid": r_s, "aero": a_s, "effort": e_s, "effort_trained": et_s}
    )
    df.to_csv(SCORES, index=False)
    print("已缓存:", SCORES)
    return df


def main():
    df = run_and_cache().dropna()
    y = df["label"].values
    names = {
        "rigid": "RIGID",
        "aero": "AeroBlade",
        "effort": "Effort(官方)",
        "effort_trained": "Effort(自训)",
    }
    rows = []
    curves = {}
    for col, name in names.items():
        r = sweep(y, df[col].values)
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
    print("=== 干净测试集（606 张，无泄漏）四方法对比 ===")
    print(table.to_string(index=False))
    table.to_csv(OUT / "compare_clean_4methods.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name in names.values():
        c = curves[name]
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC={c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("FPR (1-特异度)")
    ax.set_ylabel("TPR (召回率)")
    ax.set_title("干净测试集 ROC 曲线")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "roc_clean_4methods.png", dpi=150)
    plt.close(fig)

    print("\n图表已保存:", OUT / "roc_clean_4methods.png")


if __name__ == "__main__":
    main()
