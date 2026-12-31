# CLAUDE.md

Guidance for Claude (and any AI assistant) working in this repository.

## Project

**Explainable deepfake video detection that generalises across datasets.** B.Tech AI & ML mini project (S6, 2027) that continues as the final-year project (S7, S8).

- Backing IEEE paper (journal, Aug 2025): Son and Kim, "Advancing Generalization in Deepfake Detection: Supervised Contrastive Representation Learning With Dual Stream Spatio-Temporal Features", IEEE Access vol. 13, DOI 10.1109/ACCESS.2025.3598782, https://ieeexplore.ieee.org/document/11124838
- Dataset paper: FaceForensics++ (Rössler et al., ICCV 2019), https://ieeexplore.ieee.org/document/9010912. Cite it for the dataset only.
- Paper rule: any paper used as backing must be an IEEE journal or Transactions article published in Dec 2024 or later, not a conference paper.
- Full plan, datasets and timeline: see `ROADMAP.md`. Keep it updated when the plan changes.
- **Current phase:** S6 setup (dataset requests, environment, literature review).

## Goals

1. Detect manipulated face videos (frame-level, then temporal).
2. Explain each decision with heatmaps, and measure explanation quality against FaceForensics++ manipulation masks.
3. Generalise to unseen datasets and methods (Celeb-DF v2, DFDC, leave-one-method-out).
4. Ship a demo app, and later a light model for phones.

## Stack

- Python 3.11, PyTorch, timm (EfficientNet, Xception)
- Face detection: RetinaFace or MTCNN (facenet-pytorch); OpenCV for video I/O
- Explanations: pytorch-grad-cam
- Metrics: scikit-learn (AUC, accuracy, F1)
- Demo: Streamlit first, FastAPI backend later
- Training compute: Kaggle / Colab GPUs (the owner runs these). The assistant's workspace may have no GPU, so test code on CPU with tiny samples.

## Planned layout

```
configs/        YAML configs, one per experiment
src/data/       face extraction, frame sampling, datasets and splits
src/models/     backbones and temporal heads
src/train.py    training entry point (reads a config)
src/eval.py     in-dataset and cross-dataset evaluation
src/explain/    Grad-CAM and mask-overlap metrics
app/            Streamlit / FastAPI demo
notebooks/      Kaggle / Colab notebooks that call src/
docs/           literature review, results tables, report drafts
```

Create folders only when they are needed.

## Rules

- **Never commit datasets, videos, face crops, or model weights.** Keep them under `data/` and `checkpoints/`, and add both folders to `.gitignore` before the first data download. Follow each dataset's terms of use and cite its paper.
- **Use the official FaceForensics++ train/val/test split** so results compare with published work. Never let frames of one video appear in two splits.
- Every experiment: a config file, a fixed seed, and a line in the results log (config, dataset, compression, frame AUC, video AUC).
- Keep code readable for a student viva: type hints, short functions, docstrings that say *why*, no clever one-liners.
- When you change code, explain what changed and why in plain words, so the owner can defend every part in reviews and viva.
- Prefer small, focused commits and pull requests.
- Do not add new heavy dependencies without saying why.

## Common commands (once code exists)

```bash
pip install -r requirements.txt
python -m src.data.extract_faces --config configs/ffpp_c23.yaml
python -m src.train --config configs/effb0_ffpp_c23.yaml
python -m src.eval --config configs/effb0_ffpp_c23.yaml --test-set celebdf
streamlit run app/streamlit_app.py
```

## Definition of done (S6)

- Video-level AUC on FF++ c23 test set reported and close to the paper's baselines.
- Grad-CAM heatmaps evaluated against manipulation masks, per method.
- Demo runs on a laptop CPU.
- Results table and report draft in `docs/`.
