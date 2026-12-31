# Roadmap: Explainable deepfake video detection that generalises across datasets

S6 mini project (2027) that grows into the S7 and S8 final-year project.

**Backing IEEE paper (journal, published 14 Aug 2025):** [Advancing Generalization in Deepfake Detection: Supervised Contrastive Representation Learning With Dual Stream Spatio-Temporal Features](https://ieeexplore.ieee.org/document/11124838), Sangho Son and Wooju Kim, IEEE Access vol. 13, pp. 148646-148667 (open access), DOI 10.1109/ACCESS.2025.3598782. It trains a dual-stream model (I3D for motion, 2D ResNet for frames) with supervised contrastive learning and tests it across FaceForensics++, Celeb-DF and DFDC, with explainability analysis. It is our main baseline for the cross-dataset work in S7 and S8.

**Dataset paper:** FaceForensics++ (Rössler et al., ICCV 2019) defines the main dataset and its split. It is a conference paper, so it is cited for the dataset only, not as the backing paper.

**One-line goal:** detect face-manipulated videos, show *why* a video was flagged, and keep working on deepfake methods the model never saw in training.

Month ranges below are approximate. Adjust them to the college academic calendar once it is out.

---

## 1. Datasets (checked 31 Dec 2026)

All four datasets are still offered by their authors. None is a direct download: each needs a request or an account first, so send the requests in week 1.

| Dataset | What it has | How to get it | Used in |
| --- | --- | --- | --- |
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | 1,000 original YouTube videos plus manipulated versions (Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter) and Google's DeepFakeDetection set; manipulation masks for most methods | Fill in the Google form on the GitHub page and accept the FaceForensics Terms of Use. Once accepted, the team emails a download script. They say no reply within a week usually means the email is bouncing. The script offers raw, c23 and c40 compression; the original YouTube videos alone are about 40 GB, so download c23 first | S6 (train + test), S7, S8 |
| [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) | 590 real celebrity videos, 300 extra real YouTube videos, 5,639 deepfake videos | Request form (Google or Tencent) on the GitHub page, under the "Terms to Use Celeb-DF". Download link is emailed once accepted | S7 cross-dataset test |
| [DFDC](https://ai.meta.com/datasets/dfdc/) (Meta) | Full set: 124k videos, 8 face-swap methods. Preview set: 5k videos, 2 methods | Meta's page says you need an AWS account with an IAM user and access keys, and your AWS account number to sign up. Very large, so use a subset | S7 cross-dataset test |
| [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) | 20,000 videos (500 real, 19,500 fake) with cloned audio | Google request form on the GitHub page; download script emailed once accepted | S8 audio-visual work |

**Rules for all datasets:** research use under each dataset's terms, cite each dataset's paper, never commit videos or face crops to this repo, and never publish frames of identifiable people beyond what the dataset terms allow.

**Kaggle copies (checked 31 Dec 2026):** unofficial uploads of the [FaceForensics++ c23 videos](https://www.kaggle.com/datasets/xdxd003/ff-c23/versions/1) and [Celeb-DF v2](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2) exist. Use them only as a stopgap, with the guide's approval, and still send the official requests. The FaceForensics++ copy does not list the manipulation masks, which S6 needs. DFDC has an official [Kaggle competition page](https://www.kaggle.com/c/deepfake-detection-challenge). No FakeAVCeleb copy was found. Request steps are in [MILESTONES.md](MILESTONES.md).

**Fallback if a request is slow:** start the pipeline on FaceForensics++ c23 only. Celeb-DF and DFDC are not needed until S7.

---

## 2. Compute plan

- Training runs on **free Kaggle or Colab GPUs**. Claude's workspace has no GPU, so Claude writes and checks code on CPU with tiny samples, and Anush runs the full training.
- Extract face crops **once** (e.g. 32 frames per video), save them as a Kaggle dataset, and train from crops, not raw videos. This is what makes the project fit free GPUs.
- Log every run (config, seed, metrics) to a CSV or Weights & Biases so results can be compared and reproduced in the report.

---

## 3. Semester roadmap

### S6: mini project (about Jan to Apr/May 2027)

**Aim:** reproduce a FaceForensics++ baseline, add explanations, ship a demo.

| Weeks | Work | Done when |
| --- | --- | --- |
| 1 | Send FaceForensics++ and Celeb-DF requests; set up repo, Python env, Kaggle | Requests sent, env runs |
| 2-3 | Literature review: FF++ paper plus 10-15 papers on detection, generalisation and explainability | Review table in `docs/` |
| 4-5 | Face extraction pipeline (RetinaFace or MTCNN), frame sampling, train/val/test split using the official FF++ split | Crops for c23 saved as a Kaggle dataset |
| 6-8 | Frame-level classifier: EfficientNet-B0 baseline, then Xception (the FF++ paper's strongest model); video score = mean of frame scores | Frame and video AUC/accuracy on FF++ c23 test set, close to the paper's baselines |
| 9-10 | Explanations: Grad-CAM and Grad-CAM++ heatmaps; compare heatmaps with FF++ manipulation masks (IoU, pointing game) | Table of explanation quality per manipulation method |
| 11 | Demo: Streamlit or FastAPI app, upload a video, see per-frame scores and heatmaps | Demo runs locally on CPU |
| 12-13 | Report, slides, results table, viva prep | Mini-project report submitted |

**S6 deliverables:** working pipeline, trained baseline, explanation evaluation, demo, report, clean GitHub repo.

**Novel angle to stress in the report:** measuring how well heatmaps match the real manipulated region using FF++ masks, not just showing heatmaps.

#### What the heatmaps mean

A heatmap shows which parts of the face pushed the model towards "fake". Here the mouth was faked, and the heatmap is hottest there.

![A drawn face with a faked mouth area, its heatmap, and the heatmap placed over the face with the mouth in red](docs/images/heatmap_how_to_read.png)

A correct answer is not enough, because the model may be looking at the wrong thing. So each heatmap is compared with the mask, which marks the pixels that were really changed:

- **IoU:** area shared by the heatmap and the mask, divided by the total area they cover. 1 is a perfect match, 0 is no overlap. The heatmap is first cut at a threshold (50% of its peak in this example).
- **Pointing game:** a hit if the hottest point falls inside the mask, otherwise a miss.

![Two cases where the model correctly says fake. In the first the heatmap covers the faked mouth, IoU 0.76, hit. In the second it covers a window in the background, IoU 0, miss](docs/images/heatmap_vs_mask.png)

Both rows give the right answer, but only the first is right for the right reason. The second model relied on the background, so it is likely to fail on new videos.

*These are drawn illustrations with made-up heatmaps, not results from the trained model. They will be joined by real outputs in weeks 9-10, within the dataset terms.*

### Summer break (about May to Jul 2027)

- Write a short paper: baseline + explanation-vs-mask evaluation. Target an IEEE or Scopus-indexed conference your guide approves.
- Start the Celeb-DF and DFDC downloads if access has come through.

### S7: final-year project phase 1 (about Jul to Nov 2027)

**Aim:** show where the S6 model breaks, and start fixing it.

1. **Temporal model:** add a sequence head (GRU or a small Transformer over frame features) and compare with frame averaging.
2. **Cross-dataset test:** train on FF++, test on Celeb-DF v2 and a DFDC subset. Expect a large drop; measuring it is the point.
   Compare against the backing paper's dual-stream contrastive model on the same protocol.
3. **Robustness:** test on c40 (heavier compression) and common edits (resize, blur).
4. **Leave-one-method-out:** train on three FF++ methods, test on the fourth.
5. Phase-1 review: report, results, plan for S8.

**S7 done when:** a results table shows in-dataset vs cross-dataset AUC for frame and temporal models.

### S8: final-year project phase 2 (about Jan to Apr 2028)

**Aim:** a method that generalises better, plus a usable system.

1. **Generalisation method** (pick one with your guide): supervised contrastive training as in the backing paper, blending-artefact augmentation (self-blended images), or self-supervised pretraining on real faces. Show the cross-dataset gain over S7 and over the backing paper's reported results.
2. **Audio-visual check:** use FakeAVCeleb to flag lip-sync and voice mismatch alongside the visual score.
3. **Light model:** distil to MobileNet or EfficientNet-Lite, quantise, export to ONNX or TFLite; measure speed on a phone or laptop CPU.
4. **System:** FastAPI backend + web or mobile front end showing score, heatmaps and the reason.
5. **Evaluation:** cross-dataset AUC, explanation quality, speed, and a small user study on whether the explanations help people decide.
6. Final report, demo, and journal or conference paper.

---

## 4. Who does what

| Claude | Anush |
| --- | --- |
| Literature summaries and review table | Request datasets and accept their terms |
| Code: data pipeline, models, training scripts, Grad-CAM, evaluation, demo | Run training on Kaggle or Colab GPUs and share logs |
| Debug from logs; suggest experiments | Decide experiments with the guide |
| Draft report chapters, slides, paper | Understand and be able to explain every part for reviews and viva |
| | Check the department's rules on using AI help; final submission and authorship |

---

## 5. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| Dataset request delayed | Start with whatever arrives first; FF++ alone is enough for all of S6 |
| Free GPU time runs out | Train from saved face crops, smaller backbone (EfficientNet-B0), fewer frames per video |
| Crowded research area | Lean on the explanation-vs-mask evaluation and cross-dataset results as the contribution |
| Storage limits | Download c23 only; keep crops, delete raw videos |
| Cross-dataset results stay low | That is still a valid finding; report it with analysis |

---

## 6. Key references

- Son and Kim, Advancing Generalization in Deepfake Detection, IEEE Access, 2025 (backing paper) — [IEEE Xplore](https://ieeexplore.ieee.org/document/11124838)
- Rössler et al., FaceForensics++, ICCV 2019 (dataset paper) — [IEEE Xplore](https://ieeexplore.ieee.org/document/9010912)
- Celeb-DF v2 — [project repository](https://github.com/yuezunli/celeb-deepfakeforensics)
- DFDC — [Meta dataset page](https://ai.meta.com/datasets/dfdc/)
- FakeAVCeleb — [project repository](https://github.com/DASH-Lab/FakeAVCeleb)
