import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"E:\aigc-detect\models\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import tempfile
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from detectors import AerobladeDetector, EffortDetector, EffortTrainedDetector, FusionDetector, RigidDetector

_DETECTORS = {}
DEFAULT_THRESHOLD = {"RIGID": 0.02, "AeroBlade": -0.03, "Effort": 0.5, "Effort(自训)": 0.5, "融合(RIGID+AeroBlade)": 0.5}
DISTANCE_METRICS = ["lpips_vgg_0", "lpips_vgg_1", "lpips_vgg_2", "lpips_vgg_3", "lpips_vgg_4"]


def _get(name: str):
    if name not in _DETECTORS:
        if name == "RIGID":
            _DETECTORS[name] = RigidDetector()
        elif name == "AeroBlade":
            _DETECTORS[name] = AerobladeDetector()
        elif name == "Effort":
            _DETECTORS[name] = EffortDetector()
        elif name == "Effort(自训)":
            _DETECTORS[name] = EffortTrainedDetector()
        else:
            _DETECTORS[name] = FusionDetector()
    return _DETECTORS[name]


def _verdict(fake_score: float, threshold: float) -> str:
    return "AI生成" if fake_score >= threshold else "真实"


def detect_single(image, model, rigid_threshold, aeroblade_threshold, effort_threshold, fusion_threshold, lamb, distance_metric):
    if image is None:
        return "请先上传图片", None
    try:
        pil = Image.open(image).convert("RGB")
    except Exception as e:
        return f"图片读取失败：{e}\n请上传常见的 JPG/PNG 格式图片。", None
    lines = []
    reconstruction = None

    try:
        if model in ("RIGID", "对比"):
            r = _get("RIGID").detect(pil, lamb=lamb)
            label = _verdict(r["fake_score"], rigid_threshold)
            lines.append(
                f"【RIGID】相似度={r['similarity']:.4f}  伪造分={r['fake_score']:.4f}  →  {label}"
            )

        if model in ("AeroBlade", "对比"):
            a = _get("AeroBlade").detect(pil, distance_metric=distance_metric)
            label = _verdict(a["fake_score"], aeroblade_threshold)
            lines.append(
                f"【AeroBlade】重建误差(LPIPS)={a['reconstruction_error']:.4f}  分数={a['fake_score']:.4f}  →  {label}"
            )
            reconstruction = a["reconstruction"]

        if model in ("Effort", "对比"):
            e = _get("Effort").detect(pil)
            label = _verdict(e["fake_score"], effort_threshold)
            lines.append(
                f"【Effort】伪造概率={e['fake_score']:.4f}  →  {label}"
            )

        if model in ("Effort(自训)", "对比"):
            et = _get("Effort(自训)").detect(pil)
            label = _verdict(et["fake_score"], effort_threshold)
            lines.append(
                f"【Effort(自训)】伪造概率={et['fake_score']:.4f}  →  {label}"
            )

        if model in ("融合(RIGID+AeroBlade)", "对比"):
            f = _get("融合(RIGID+AeroBlade)").detect(pil)
            label = _verdict(f["fake_score"], fusion_threshold)
            lines.append(
                f"【融合】归一化分={f['fake_score']:.4f} (RIGID_={f['rigid_norm']:.2f} / Aero_={f['aero_norm']:.2f})  →  {label}"
            )
    except Exception as e:
        lines.append(f"检测出错：{e}\n（首次运行需加载模型，请稍候重试一次）")

    return "\n".join(lines), reconstruction


def detect_batch(files, model, threshold, lamb, distance_metric):
    if not files:
        return None, "请先上传图片"
    rows = []
    for f in files:
        pil = Image.open(f.name).convert("RGB")
        name = Path(f.name).name
        if model == "RIGID":
            r = _get("RIGID").detect(pil, lamb=lamb)
            rows.append(
                {
                    "file": name,
                    "fake_score": round(r["fake_score"], 6),
                    "similarity": round(r["similarity"], 6),
                    "label": _verdict(r["fake_score"], threshold),
                }
            )
        elif model == "AeroBlade":
            a = _get("AeroBlade").detect(pil, distance_metric=distance_metric)
            rows.append(
                {
                    "file": name,
                    "fake_score": round(a["fake_score"], 6),
                    "distance": round(a["distance"], 6),
                    "label": _verdict(a["fake_score"], threshold),
                }
            )
        elif model == "Effort":
            e = _get("Effort").detect(pil)
            rows.append(
                {
                    "file": name,
                    "fake_score": round(e["fake_score"], 6),
                    "probability": round(e["probability"], 6),
                    "label": _verdict(e["fake_score"], threshold),
                }
            )
        elif model == "Effort(自训)":
            et = _get("Effort(自训)").detect(pil)
            rows.append(
                {
                    "file": name,
                    "fake_score": round(et["fake_score"], 6),
                    "logit": round(et["logit"], 6),
                    "label": _verdict(et["fake_score"], threshold),
                }
            )
        else:
            f = _get("融合(RIGID+AeroBlade)").detect(pil)
            rows.append(
                {
                    "file": name,
                    "fake_score": round(f["fake_score"], 6),
                    "RIGID_归一化": round(f["rigid_norm"], 6),
                    "Aero_归一化": round(f["aero_norm"], 6),
                    "label": _verdict(f["fake_score"], threshold),
                }
            )
    df = pd.DataFrame(rows)
    summary = f"共 {len(df)} 张，判定为 AI生成 {sum(df['label'] == 'AI生成')} 张"
    return df, summary


def compare_params(image, model):
    if image is None:
        return None, None
    pil = Image.open(image).convert("RGB")

    if model == "RIGID":
        lams = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]
        rows = []
        for l in lams:
            r = _get("RIGID").detect(pil, lamb=l)
            rows.append({"lamb": l, "similarity": r["similarity"], "fake_score": r["fake_score"]})
        df = pd.DataFrame(rows)
        fig, ax = plt.subplots()
        ax.plot(df["lamb"], df["fake_score"], marker="o")
        ax.set_xlabel("噪声强度 lamb")
        ax.set_ylabel("伪造分 fake_score")
        ax.set_title("RIGID 参数对比")
    else:
        metrics = DISTANCE_METRICS
        scores = _get("AeroBlade").detect_metrics(pil, metrics)
        df = pd.DataFrame(
            [{"metric": m, "fake_score": scores[m]} for m in metrics]
        )
        fig, ax = plt.subplots()
        ax.bar(df["metric"], df["fake_score"])
        ax.set_xlabel("距离度量")
        ax.set_ylabel("伪造分 fake_score")
        ax.set_title("AeroBlade 参数对比")
        plt.setp(ax.get_xticklabels(), rotation=45)

    return df, fig


with gr.Blocks(title="AI 生成图像识别系统") as demo:
    gr.Markdown("# AI 生成图像识别系统\nRIGID（加噪鲁棒性）+ AeroBlade（重建误差）+ Effort（监督学习）+ 融合模型 四类检测")

    with gr.Tab("单图检测"):
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="filepath", label="输入图片")
                model = gr.Radio(["RIGID", "AeroBlade", "Effort", "Effort(自训)", "融合(RIGID+AeroBlade)", "对比"], value="对比", label="检测方法")
                lamb = gr.Slider(0.01, 0.2, value=0.05, step=0.01, label="RIGID 噪声强度 lamb")
                distance_metric = gr.Dropdown(DISTANCE_METRICS, value="lpips_vgg_2", label="AeroBlade 距离度量")
                rigid_threshold = gr.Slider(0.0, 0.5, value=0.02, step=0.005, label="RIGID 判决阈值")
                aeroblade_threshold = gr.Slider(-1.0, 0.0, value=-0.03, step=0.005, label="AeroBlade 判决阈值(负数)")
                effort_threshold = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Effort 判决阈值")
                fusion_threshold = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="融合 判决阈值")
                btn = gr.Button("开始检测")
            with gr.Column():
                result_out = gr.Textbox(label="检测结果", lines=10)
                recon_out = gr.Image(type="filepath", label="AeroBlade 重建图")
        btn.click(
            detect_single,
            [image_in, model, rigid_threshold, aeroblade_threshold, effort_threshold, fusion_threshold, lamb, distance_metric],
            [result_out, recon_out],
        )

    with gr.Tab("批量检测"):
        with gr.Row():
            with gr.Column():
                files_in = gr.Files(label="上传多张图片")
                b_model = gr.Radio(["RIGID", "AeroBlade", "Effort", "Effort(自训)", "融合(RIGID+AeroBlade)"], value="RIGID", label="检测方法")
                b_threshold = gr.Slider(-1.0, 1.0, value=0.02, step=0.005, label="判决阈值(RIGID~0.02 / AeroBlade~-0.03 / Effort~0.5 / 融合~0.5)")
                b_lamb = gr.Slider(0.01, 0.2, value=0.05, step=0.01, label="lamb")
                b_metric = gr.Dropdown(DISTANCE_METRICS, value="lpips_vgg_2", label="距离度量")
                b_btn = gr.Button("批量检测")
            with gr.Column():
                b_summary = gr.Textbox(label="统计")
                b_table = gr.Dataframe(label="结果表")
        b_btn.click(
            detect_batch,
            [files_in, b_model, b_threshold, b_lamb, b_metric],
            [b_table, b_summary],
        )

    with gr.Tab("参数对比"):
        with gr.Row():
            with gr.Column():
                c_image = gr.Image(type="filepath", label="输入图片")
                c_model = gr.Radio(["RIGID", "AeroBlade"], value="RIGID", label="检测方法")
                c_btn = gr.Button("对比")
            with gr.Column():
                c_table = gr.Dataframe(label="参数结果")
                c_plot = gr.Plot(label="对比图")
        c_btn.click(compare_params, [c_image, c_model], [c_table, c_plot])


if __name__ == "__main__":
    demo.launch(show_error=True)
