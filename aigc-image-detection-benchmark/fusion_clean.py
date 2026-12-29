import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

OUT = ROOT / "results"
SCORES = OUT / "scores_clean.csv"


def norm(x, lo, hi):
    return (np.clip(x, lo, hi) - lo) / (hi - lo)


def sweep(y_true, y_score):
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
                "f1": f1,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "specificity": recall_score(y_true, pred, pos_label=0, zero_division=0),
                "accuracy": accuracy_score(y_true, pred),
            }
    return {"auc": auc, "ap": ap, "best": best}


def main():
    df = pd.read_csv(SCORES).dropna()
    y = df["label"].values
    r_min, r_max = df["rigid"].min(), df["rigid"].max()
    a_min, a_max = df["aero"].min(), df["aero"].max()
    rigid_n = norm(df["rigid"].values, r_min, r_max)
    aero_n = norm(df["aero"].values, a_min, a_max)

    variants = {
        "RIGID": df["rigid"].values,
        "AeroBlade": df["aero"].values,
        "平均融合": (rigid_n + aero_n) / 2.0,
        "OR 融合": np.maximum(rigid_n, aero_n),
        "AND 融合": np.minimum(rigid_n, aero_n),
    }
    rows = []
    for name, sc in variants.items():
        r = sweep(y, sc)
        b = r["best"]
        rows.append(
            {
                "方法": name,
                "AUC": round(r["auc"], 4),
                "AP": round(r["ap"], 4),
                "准确率": round(float(b["accuracy"]), 4),
                "精确率": round(float(b["precision"]), 4),
                "召回率": round(float(b["recall"]), 4),
                "特异度": round(float(b["specificity"]), 4),
                "F1": round(float(b["f1"]), 4),
            }
        )

    X = np.column_stack([rigid_n, aero_n])
    clf = LogisticRegression(max_iter=2000).fit(X, y)
    w_r, w_a = clf.coef_[0]
    score_learned = clf.predict_proba(X)[:, 1]
    r = sweep(y, score_learned)
    b = r["best"]
    cv = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=StratifiedKFold(5), scoring="roc_auc")
    rows.append(
        {
            "方法": "学习权重融合",
            "AUC": round(r["auc"], 4),
            "AP": round(r["ap"], 4),
            "准确率": round(float(b["accuracy"]), 4),
            "精确率": round(float(b["precision"]), 4),
            "召回率": round(float(b["recall"]), 4),
            "特异度": round(float(b["specificity"]), 4),
            "F1": round(float(b["f1"]), 4),
        }
    )

    table = pd.DataFrame(rows)
    print("=== 融合（干净测试集 606 张） ===")
    print(table.to_string(index=False))
    print(f"学习权重: RIGID={w_r:.3f}, AeroBlade={w_a:.3f}, 5折CV AUC={cv.mean():.4f}(+-{cv.std():.4f})")
    table.to_csv(OUT / "fusion_clean.csv", index=False)

    with open(OUT / "fusion_clean_weights.txt", "w", encoding="utf-8") as f:
        f.write(f"RIGID_weight={w_r:.4f}\nAeroBlade_weight={w_a:.4f}\ncv5_auc={cv.mean():.4f}\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    short = ["RIGID", "AeroBlade", "平均融合", "OR融合", "AND融合", "学习权重融合"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(6)
    w = 0.2
    for i, m in enumerate(["召回率", "特异度", "F1", "准确率"]):
        vals = [table.iloc[r][m] for r in range(6)]
        ax.bar([j + i * w for j in x], vals, w, label=m)
    ax.set_xticks([j + 1.5 * w for j in x])
    ax.set_xticklabels(short, fontsize=10, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("数值")
    ax.set_title("融合策略设计空间对比（干净测试集）")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fusion_design.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("融合图已更新:", OUT / "fig_fusion_design.png")


if __name__ == "__main__":
    main()
