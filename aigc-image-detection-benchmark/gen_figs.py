import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def fig_clean_4methods():
    methods = ["RIGID", "AeroBlade", "Effort(官方)", "Effort(自训)"]
    auc = [0.7359, 0.7218, 0.8905, 0.9622]
    acc = [0.6667, 0.6551, 0.8333, 0.9010]
    f1 = [0.7089, 0.7217, 0.8490, 0.9016]
    recall = [0.8039, 0.8856, 0.9281, 0.8987]
    spec = [0.5267, 0.4200, 0.7367, 0.9033]

    x = range(len(methods))
    w = 0.15
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - 2 * w for i in x], auc, w, label="AUC")
    ax.bar([i - w for i in x], acc, w, label="准确率")
    ax.bar([i for i in x], f1, w, label="F1")
    ax.bar([i + w for i in x], recall, w, label="召回率")
    ax.bar([i + 2 * w for i in x], spec, w, label="特异度")
    ax.set_xticks(list(x))
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("数值")
    ax.set_title("干净测试集上四种方法的性能对比")
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_clean_4methods_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_training_curve():
    steps = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
    loss = [0.0572, 0.0712, 0.0074, 0.0119, 0.0072, 0.0004, 0.00004, 0.0063]

    epochs = list(range(20))
    acc = [0.7925, 0.9025, 0.9263, 0.9163, 0.9338, 0.9438, 0.9238, 0.94, 0.9288, 0.9488,
           0.9225, 0.9413, 0.9538, 0.9563, 0.9313, 0.9388, 0.9525, 0.9525, 0.9475, 0.945]
    ap = [0.8974, 0.9659, 0.9748, 0.9784, 0.9790, 0.9803, 0.9815, 0.9820, 0.9819, 0.9815,
          0.9827, 0.9833, 0.9842, 0.9850, 0.9848, 0.9855, 0.9848, 0.9855, 0.9860, 0.9863]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(steps, loss, marker="o", color="tab:red")
    axes[0].set_xlabel("训练步数")
    axes[0].set_ylabel("训练损失")
    axes[0].set_title("Effort 训练损失曲线")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, acc, marker="o", label="准确率")
    axes[1].plot(epochs, ap, marker="s", label="AP")
    axes[1].set_xlabel("训练轮次")
    axes[1].set_ylabel("数值")
    axes[1].set_title("Effort 验证集指标")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_training_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_fusion():
    methods = ["RIGID", "AeroBlade", "平均融合", "OR融合", "AND融合", "学习权重融合"]
    recall = [0.8039, 0.8856, 0.8725, 0.8856, 0.7810, 0.8725]
    spec = [0.5267, 0.4200, 0.5067, 0.4167, 0.5667, 0.5100]
    f1 = [0.7089, 0.7217, 0.7406, 0.7207, 0.7081, 0.7417]

    x = range(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - w for i in x], recall, w, label="召回率")
    ax.bar([i for i in x], spec, w, label="特异度")
    ax.bar([i + w for i in x], f1, w, label="F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(methods, fontsize=10, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("数值")
    ax.set_title("融合策略设计空间对比")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fusion_design.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_param_sweep():
    lams = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15]
    lamb_auc = [0.7453, 0.7775, 0.7695, 0.7597, 0.7602, 0.7190]
    layers = ["vgg_0", "vgg_1", "vgg_2", "vgg_3", "vgg_4"]
    layer_auc = [0.6713, 0.7000, 0.7111, 0.6603, 0.6247]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(lams, lamb_auc, marker="o")
    axes[0].set_xlabel("噪声强度 λ")
    axes[0].set_ylabel("AUC")
    axes[0].set_title("RIGID：λ 对检测性能的影响")
    axes[0].grid(alpha=0.3)
    axes[1].bar(layers, layer_auc)
    axes[1].set_xlabel("LPIPS 层")
    axes[1].set_ylabel("AUC")
    axes[1].set_title("AeroBlade：距离度量层的影响")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_param_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_clean_4methods()
    fig_training_curve()
    fig_fusion()
    fig_param_sweep()
    print("所有图表已生成")
