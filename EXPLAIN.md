# Project and Paper Explained

**Project:** Explainable deepfake video detection that generalises across datasets (S6 mini project, continuing to S7 and S8)

**Backing paper:** S. Son and W. Kim, "Advancing Generalization in Deepfake Detection: Supervised Contrastive Representation Learning With Dual Stream Spatio-Temporal Features", *IEEE Access*, vol. 13, pp. 148646-148667, 2025. [DOI 10.1109/ACCESS.2025.3598782](https://doi.org/10.1109/ACCESS.2025.3598782)

Table and equation numbers below refer to this paper. The full timeline is in [ROADMAP.md](ROADMAP.md).

---

## 1. Two-minute summary

**Problem.** Deepfake detectors score very well on the kinds of fakes they were trained on, then fail on new kinds. In the paper's tests, Xception trained on two fake types gets about 91-93% on those two, but only 63-65% on two types it never saw (Table 4). Real-world fakes are always new, so this is the problem that matters.

**The paper's idea.** Do not only teach the network to answer "real or fake". First teach it to *organise* videos so that real ones sit together, fake ones sit together, and the two groups are apart. Then draw the decision boundary. It looks at both single frames (visual flaws) and motion across frames (flicker, unnatural movement).

**The paper's result.** Trained on only two fake types from FaceForensics++, it reaches 91.1% accuracy on FaceForensics++, 85.0% on Celeb-DF and 87.2% on DFDC, two datasets it never trained on (Table 5).

**What is still open.** The paper shows heatmaps of where the model looks, but only judges them by eye. It never measures whether the heatmap matches the area that was actually faked.

**My project.** In S6, I build a detector and *measure* its heatmaps against the true manipulated region. In S7, I test how badly it breaks on unseen data. In S8, I improve that, using ideas such as the paper's contrastive training.

---

## 2. Background needed to follow the paper

### Types of face manipulation

| Type | What changes | Methods in FaceForensics++ |
| --- | --- | --- |
| Face swap (identity) | One person's face is replaced by another's | Deepfakes, FaceSwap |
| Reenactment (expression) | Same person, but the expression or lips are changed | Face2Face, NeuralTextures |

The two types leave different traces. A swap disturbs face structure and blending edges. Reenactment disturbs movement, mostly around the mouth.

### Three levels of testing

| Level | Train on | Test on | Difficulty |
| --- | --- | --- | --- |
| Intra-dataset | All FF++ methods | Same FF++ methods | Easy |
| Cross-manipulation | Some FF++ methods | FF++ methods left out | Harder |
| Cross-dataset | FF++ | Celeb-DF, DFDC | Hardest, closest to real use |

**Generalisation** means doing well on the last two rows.

### Key terms

- **2D CNN:** looks at one frame at a time. Finds spatial flaws such as blurry edges or odd texture.
- **3D CNN:** its filters also slide over time, so it sees several frames together. Finds temporal flaws such as flicker.
- **I3D (Inflated 3D):** a 2D CNN "inflated" into 3D, so it can start from weights already learned on images.
- **Embedding:** the list of numbers a network produces to describe a video. Similar videos should get similar embeddings.
- **Grad-CAM:** a heatmap of which image regions most influenced the decision.

---

## 3. How the paper's method works

```mermaid
flowchart LR
    A[Video] --> B[Face detection<br/>and crop with margin]
    B --> C[20 frames,<br/>one every 5]
    C --> D[3D stream<br/>I3D + Non-Local Blocks<br/>motion]
    C --> E[2D stream<br/>CNN<br/>frame detail]
    D --> F[Join features]
    E --> F
    F --> G[SVM-style<br/>classifier]
    G --> H[Real or fake]
```

Training has two steps: first train the feature extractors with contrastive loss, then freeze them and train only the classifier.

### Step 1: Preprocessing

1. Remove corrupted or low-quality videos (outliers found with the interquartile range).
2. Detect the face with RetinaFace.
3. Crop the face **with a margin**. A full frame brings in background noise, while a tight crop cuts off the blending edge where flaws often appear.
4. Take 20 frames, **one every 5 frames**. At 30 fps, 20 consecutive frames cover only 0.66 seconds, so hardly anything changes between them.

These choices matter (accuracy, Table 9):

| Crop | Consecutive frames | Every 5th frame | Chosen by optical flow |
| --- | --- | --- | --- |
| Full frame | 83.1% | 88.6% | 85.6% |
| **Face with margin** | 92.3% | **97.2%** | 94.2% |
| Tight face | 90.9% | 95.1% | 93.8% |

### Step 2: Two streams

- **Temporal stream:** ResNet-based I3D with **Non-Local Blocks** in its last two stages. A normal convolution sees only a small neighbourhood. A Non-Local Block is a form of self-attention: every position is compared with all others, so the model can notice that, for example, the mouth does not agree with the eyes.
- **Spatial stream:** a 2D CNN that picks up detail within single frames.

### Step 3: Contrastive learning (the heart of the paper)

**Intuition.** Think of arranging photos on a table. Pull photos of the same class together and push different classes apart. Once the table is well arranged, one line can separate the groups, and a new kind of fake is more likely to land on the fake side.

**Base loss, Supervised Contrastive (Eq. 5):**

$$
L_{sup} = \sum_{i \in I} \frac{1}{|P(i)|} \sum_{p \in P(i)} -\log \frac{\exp(sim(z_i, z_p)/\tau)}{\sum_{a \in A(i)} \exp(sim(z_i, z_a)/\tau)}
$$

- $z_i$: embedding of the current video (the *anchor*)
- $P(i)$: other samples of the **same class** (positives)
- $A(i)$: all other samples in the batch
- $sim$: cosine similarity
- $\tau$: temperature; a smaller value makes the model focus more on hard cases

**Small example (my own numbers).** Take a fake anchor, one other fake and one real video, with $\tau = 0.5$.

- Good arrangement: similarity to the fake 0.8, to the real 0.2. Loss = $-\log\frac{e^{1.6}}{e^{1.6}+e^{0.4}} \approx 0.26$
- Bad arrangement: the two similarities swapped. Loss $\approx 1.46$

The higher loss pushes the network to fix the bad arrangement.

**Why the base loss is not enough.** It pulls *all* fakes together equally. But a face swap and a reenactment are quite different, so forcing them onto one point loses useful information. The paper adds three things:

| Addition | What it does | Simple meaning |
| --- | --- | --- |
| Domain weight (Eq. 6) | Weight 1 if two fakes are the same manipulation type, a smaller $\alpha_{domain}$ if not | "Both are fake, but do not treat them as identical" |
| GMM weight (Eq. 7) | $w = \alpha_{GMM} + (1-\alpha_{GMM}) \cdot S$, where $S$ is the cluster similarity of the pair | "Pull similar samples strongly, less similar ones gently" |
| MMD term (Eq. 10) | Measures the distance between the real and fake *distributions* and regularises it | "Keep the overall layout balanced, not only single pairs" |

The paper's own example for the GMM weight: with $\alpha_{GMM} = 0.4$ and $S = 0.2$, the weight is $0.4 + 0.6 \times 0.2 = 0.52$.

**Total loss (Eq. 12):** $L_{total} = L_{weighted} + \lambda_1 \cdot L_{MMD}$, where $L_{weighted}$ is the contrastive loss with the domain and GMM weights applied (Eq. 9)

### Step 4: Classifier

The two feature vectors are joined and given to a small neural network trained with **hinge loss**, the loss used in SVMs. It looks for the boundary with the widest gap between the classes. A wide gap leaves room for new samples that differ slightly from the training data. Strictly, it is an "SVM-style MLP", not a classic SVM.

---

## 4. What the results say

### Against other models on unseen data (accuracy, Table 5)

All models were trained on FaceSwap + Face2Face only.

| Model | FF++ | Celeb-DF | DFDC |
| --- | --- | --- | --- |
| Xception | 77.9% | 65.2% | 38.2% |
| EfficientNet + LSTM | 77.4% | 58.0% | 34.1% |
| RECCE | 85.2% | 23.7% | 28.7% |
| GenConViT | 72.6% | 57.8% | 60.1% |
| **Paper's method** | **91.1%** | **85.0%** | **87.2%** |

### Which part helps most (Tables 7 and 8)

| Loss used | Accuracy |
| --- | --- |
| SupCon only | 67.3% |
| SupCon + MMD | 68.5% |
| SupCon + domain and GMM weights | 89.1% |
| All together | **91.1%** |

| Streams used | Accuracy |
| --- | --- |
| 2D only | 71.2% |
| 3D only | 85.7% |
| Both | **91.1%** |

**Reading this:** the weighting is the real contribution, adding about 22 points. MMD adds about 1 to 2. Motion matters more than single frames, but the two together are best.

### Choice of training fakes matters (Table 3)

Training on FaceSwap + Face2Face gives 95.5-96.0% on the two unseen methods. Training on Deepfakes + Face2Face drops to 70.4% on FaceSwap. So generalisation depends on *which* fakes are used, not only on the model.

### Cost (Table 10)

| Model | Accuracy | Time | Parameters |
| --- | --- | --- | --- |
| 2D only | 71.2% | 13.6 ms | 23.5 M |
| Full model | 91.1% | 93.1 ms | 154.9 M |
| Full model + wavelet compression | 87.2% | 26.6 ms | 154.9 M |

These times are on an RTX 3090 Ti GPU, so the full model is heavy for a laptop or phone.

---

## 5. Limits of the paper

Reading it critically, these are the points I would raise:

1. **Explanations are judged only by eye.** Grad-CAM shows focus on the eyes and mouth for correct cases, and often on background for wrong ones. No number says how accurate the heatmaps are.
2. **Only accuracy and F1 are reported, not AUC.** Accuracy depends on the chosen threshold and on the real/fake mix. AUC does not depend on a threshold and is common in this field.
3. **It is not the best on the easy test.** On FF++ with all methods seen, "Artifacts" scores higher (98.2% against 97.2%), and Xception has a higher F1 (0.9795 against 0.9560). The strength is generalisation, not the seen-data score.
4. **It misses some fakes.** With the best training pair, precision is 96.6% but recall is 85.2%, so roughly 15 in 100 fakes get through (Table 2).
5. **Some details are unclear, which makes it harder to reproduce:**
   - The 2D stream is called ResNet in the abstract and Tables 8 and 10, but EfficientNet in Section III-C.
   - Final values for $\tau$, $\lambda_1$ and the $\alpha$ weights, the learning rate and the number of epochs are not given.
   - The text says MMD keeps real and fake apart, but also that it prevents too much separation. Since the term is added to a loss that is minimised, mathematically it pulls the two distributions closer, so it acts as a restraint.
   - Table 3 lists one case with accuracy 0.9970 and F1 1.0000. A perfect F1 means no errors, so one of the two is probably a typo.
6. **Heavy model:** 154.9 M parameters, trained on a 24 GB GPU.

---

## 6. How my project builds on it

| Limit in the paper | What I do | When |
| --- | --- | --- |
| Heatmaps judged only by eye | Compare heatmaps with FF++ manipulation masks using numbers | S6 |
| No AUC | Report AUC along with accuracy and F1 | S6 onwards |
| Heavy model | Start with EfficientNet-B0; build a light version later | S6, S8 |
| Real-world edits not tested | Test heavier compression, resizing and blur | S7 |
| Video only, no sound | Add a check for lip-sync and voice mismatch | S8 |

### S6: detect and explain

```mermaid
flowchart LR
    A[FF++ video] --> B[Face crops]
    B --> C[EfficientNet-B0<br/>then Xception]
    C --> D[Score per frame]
    D --> E[Average =<br/>video score]
    C --> F[Grad-CAM<br/>heatmap]
    F --> G[Compare with<br/>true mask]
```

FaceForensics++ provides masks marking which pixels were altered for most methods. That gives a correct answer to compare the heatmap with:

- **IoU (Intersection over Union):** overlap area divided by combined area. If the heatmap covers 100 pixels, the mask 120, and they share 80, then IoU = 80 / (100 + 120 - 80) = 0.57.
- **Pointing game:** is the hottest point of the heatmap inside the mask? Count how often it is.

This answers a useful question: **is the model right for the right reason?** A model can be correct while looking at the background, and such a model is likely to fail on new data.

From the paper I also reuse the margin crop and the spaced-out frame sampling, since both clearly helped.

**S6 output:** trained baseline, table of explanation quality per manipulation method, working demo, report.

### S7: find where it breaks

- Add a temporal model (GRU or small Transformer) and compare it with simple frame averaging.
- Train on FF++, test on Celeb-DF v2 and part of DFDC.
- Train on three FF++ methods and test on the fourth.
- Repeat the paper's setup (train on FaceSwap + Face2Face) so that the comparison with its numbers is fair.

I expect a clear drop on unseen data. Measuring it properly is the goal of this phase.

### S8: improve it

- Try one generalisation method: contrastive training as in this paper, self-blended images, or self-supervised pretraining.
- Add the audio-visual check using FakeAVCeleb.
- Compress the model and build a usable app that shows the score, the heatmap and the reason.

---

## 7. Questions I may be asked

**Why not use the paper's model from the start?**
It is large and some settings are not published. A simple baseline first gives a verified pipeline and something to compare against. The paper's ideas come in at S8, once the weakness has been measured.

**What is new in the mini project?**
Measuring explanation quality against true masks, for each manipulation method. The backing paper shows heatmaps but does not score them. The literature review will check how other papers have handled this.

**Why does an ordinary detector fail on new fakes?**
It learns shortcuts: traces specific to one generation method, or to one dataset's compression. When these change, it has nothing to rely on.

**How is contrastive learning different from normal classification?**
Normal classification only asks for the correct label. Contrastive learning shapes the whole feature space, so that same-class samples are close and different classes are far apart.

**Why supervised contrastive and not self-supervised, such as SimCLR?**
SimCLR treats only two versions of the same image as a match. Real and fake faces look almost the same, so labels are needed to tell the model which small differences matter. The paper also tested models trained only on real videos, and they could not separate real from fake (Appendix A).

**Why both 2D and 3D networks?**
Some flaws are visible in one frame, others only in motion. Using both gave 91.1%, against 71.2% and 85.7% alone.

**Why AUC and not only accuracy?**
Celeb-DF has 590 real and 5,639 fake videos. A model that always says "fake" would get about 90% accuracy on the full set and be useless. Its AUC would be 0.5, the same as guessing.

**Does Grad-CAM prove why the model decided?**
No. It shows which regions influenced the output, which is evidence and not proof. That is exactly why I check it against the masks.

**How will you avoid data leakage?**
By using the official FF++ train/validation/test split and never letting frames of one video fall into two splits.

**What if cross-dataset results are poor?**
That is still a valid finding. S7 is meant to measure and analyse the drop, and S8 tries to reduce it.

**Can this run on limited hardware?**
Yes for S6. Faces are cropped once and saved, training uses free cloud GPUs with a small model, and the demo is planned to run on a laptop CPU.

---

## 8. One line to remember

> The paper shows how to detect fakes the model has never seen. My project asks whether the model is also looking in the right place, and measures it.

---

## References

1. S. Son and W. Kim, "Advancing Generalization in Deepfake Detection: Supervised Contrastive Representation Learning With Dual Stream Spatio-Temporal Features," *IEEE Access*, vol. 13, pp. 148646-148667, 2025. (Backing paper)
2. A. Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images," *ICCV*, 2019. (Dataset)
3. Y. Li et al., "Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics," *CVPR*, 2020. (Dataset)
4. B. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset," arXiv:2006.07397, 2020. (Dataset)
