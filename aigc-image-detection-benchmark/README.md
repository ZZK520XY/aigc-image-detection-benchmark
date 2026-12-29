# AI-Generated Image Detection Benchmark & Interactive System

A unified benchmark and interactive Gradio application comparing **training-free** and **supervised** foundation-model detectors for AI-generated image recognition across **17 generative models** (GANs and Diffusion models).

## Key Highlights
- **Leak-Free Evaluation Benchmark:** Constructed a strictly partitioned 606-image test set (300 real, 306 synthetic across 17 generators) after identifying and resolving train/test partition leakage.
- **Paradigm Comparison:** Systematic evaluation of perturbation robustness (**RIGID**, DINOv2 ViT-L/14), autoencoder reconstruction error (**AeroBlade**, SD 1.5 / Kandinsky 2.1), and orthogonal subspace feature decoupling (**Effort**, CLIP ViT-L/14).
- **Score Fusion Analysis:** Quantitatively demonstrated that simple score fusion (Average, OR, AND, 5-fold CV Logistic Regression) between RIGID and AeroBlade yields minimal gain due to **error correlation rather than complementarity** (learned weights: `3.365` vs. `3.391`).
- **Modular System & UI:** Encapsulated all detectors behind a unified `Detector` backend interface (`detectors/`) with a Gradio web UI supporting single-image comparison, batch inference, and real-time hyperparameter sweeps.

## Benchmark Results (Clean Test Set, N = 606)

| Method | Paradigm | AUC | AP | Accuracy | Recall | Specificity | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RIGID** | Training-Free (Perturbation) | 0.736 | 0.743 | 0.667 | 0.804 | 0.527 | 0.709 |
| **AeroBlade** | Training-Free (Reconstruction) | 0.722 | 0.696 | 0.655 | 0.886 | 0.420 | 0.722 |
| **Effort (Official)** | Supervised (SVD Decoupling) | 0.891 | 0.858 | 0.833 | 0.928 | 0.737 | 0.849 |
| **Effort (Self-Trained)** | Supervised (17 Generators) | **0.962** | **0.970** | **0.901** | 0.899 | **0.903** | **0.902** |

*(Tip: Embed your ROC curve and Gradio UI screenshots here using `![ROC Curve](assets/roc_curve.png)`)*

## Project Structure
- `detectors/` — Unified `Detector` interface wrapping RIGID, AeroBlade, Effort, and Fusion models
- `app.py` — Gradio web interface (Single Detection, Batch Detection, Parameter Comparison)
- `prepare_dataset.py` / `prepare_clean_test.py` — Leak-free dataset partitioning scripts
- `evaluate_clean.py` / `fusion_clean.py` — Benchmark evaluation and 5-fold CV fusion experiments
- `param_sweep.py` / `gen_figs.py` — Hyperparameter sensitivity sweeps ($\lambda$, LPIPS layers) and plotting

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download pretrained backbones
python download_models.py

# 3. Launch the interactive Gradio UI
python app.py