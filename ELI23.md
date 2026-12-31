# ELI23: the whole project, from zero

For a 3rd-year AI & ML student who is new to deepfake detection. It explains every important term in the project and its backing paper, in an order where each idea builds on the one before.

- Short on time? Read Parts 1, 5, 6 and 8.
- Want the formal version for a professor? See [EXPLAIN.md](EXPLAIN.md).
- Want the timeline? See [ROADMAP.md](ROADMAP.md).

**Contents:** [1. The story](#part-1-the-story) · [2. Deepfakes](#part-2-deepfakes) · [3. Deep learning basics](#part-3-deep-learning-basics) · [4. Networks](#part-4-the-networks) · [5. Contrastive learning](#part-5-contrastive-learning) · [6. Measuring results](#part-6-measuring-results) · [7. Datasets and preprocessing](#part-7-datasets-and-preprocessing) · [8. Explainability](#part-8-explainability) · [9. Later semesters](#part-9-terms-for-s7-and-s8) · [10. Quick lookup](#part-10-quick-lookup)

---

## Part 1: The story

Imagine a guard who checks for fake currency. He has only ever seen fakes from **one** printing press, and that press always smudges the corner. So he learns "smudged corner = fake".

He gets a perfect score, until a second press opens that does not smudge corners. Now he misses everything.

Deepfake detectors have the same problem. They memorise the flaws of the fakes they trained on, and fail on new ones.

- **The paper** trains the guard better, so he can catch notes from presses he has never seen.
- **My project** also asks the guard to *point at* what looks wrong, and checks whether he pointed at the right place.

That is the whole project. The rest is detail.

---

## Part 2: Deepfakes

**Deepfake:** a video or image where a face has been changed using AI. The name comes from "deep learning" + "fake".

**Pristine:** the paper's word for a real, untouched video.

**Manipulation / forgery method:** the technique used to make the fake. There are two families here:

| Family | Meaning | Think of it as |
| --- | --- | --- |
| **Face swap** (identity manipulation) | Person A's face is put on person B | Wearing someone's mask |
| **Reenactment** (expression manipulation) | Same person, but the expression or lips are changed | Controlling someone like a puppet |

The methods in our main dataset:

| Method | Family | How it works, roughly |
| --- | --- | --- |
| Deepfakes | Swap | A neural network learns both faces and redraws one as the other |
| FaceSwap | Swap | Older computer graphics: fit a 3D face model and paste |
| FaceShifter | Swap | A newer neural network swap |
| Face2Face | Reenactment | Computer graphics: copy expressions from one person to another |
| NeuralTextures | Reenactment | A neural network redraws the face, mostly the mouth |

> Careful: "deepfakes" means all such videos, but **Deepfakes** with a capital D is also the name of one specific method.

**GAN (Generative Adversarial Network):** two networks competing. One makes fakes, the other tries to catch them, and both improve. It is a common way to generate realistic faces.

**Artifact:** a small mistake left by the faking process, such as a blurry edge, mismatched skin tone or odd teeth. Detectors look for these.

**Blending boundary:** the edge where the fake face was pasted into the original frame. Artifacts are often found here.

**Spatial flaw:** visible in a single frame (blurry jaw).
**Temporal flaw:** visible only across frames (the face flickers).
**Spatio-temporal:** both together.

---

## Part 3: Deep learning basics

**Model / network:** a function with millions of adjustable numbers. Image in, answer out.

**Parameters / weights:** those adjustable numbers. "154.9 M parameters" means 154.9 million of them.

**Training:** adjusting the weights using examples until the answers get good.

**Loss:** a number for how wrong the model is. Training tries to make it small.

**Gradient:** tells us which way to change each weight to reduce the loss, and how strongly.

**Epoch:** one full pass over the training data. **Batch:** the small group of samples processed together.

**Learning rate:** how big each adjustment is. Too large overshoots, too small takes forever.

**Hyperparameter:** a setting that *we* choose, such as the learning rate. The model does not learn it.

**Seed:** a fixed starting number for randomness, so the same run can be repeated.

**Label:** the correct answer (real or fake). **Supervised learning** uses labels. **Self-supervised learning** makes its own training signal from unlabelled data.

**Class:** a category. We have two, real and fake, so this is **binary classification**.

**Classifier:** the part of the model that gives the final decision.

**Decision boundary:** the line separating "real" from "fake" in the model's view.

**Overfitting:** memorising the training data instead of learning the idea. Like learning last year's answers by heart and failing a new paper.

**Generalisation:** doing well on data never seen before. *This is the main word of the project.*

**Regularisation:** any trick that discourages overfitting.

**Data augmentation:** making altered copies of training images (crop, flip, greyscale, cover a patch) so the model does not depend on one exact look.

**Pretrained weights / transfer learning:** start from a network already trained on a large dataset such as **ImageNet**, instead of from zero. This saves time and data.

**Frozen layers:** weights we stop updating. The paper freezes the feature extractor and trains only the classifier at the end.

**Baseline:** a simple first model that later ones are compared with.

**Ablation study:** remove one part at a time and see how much worse things get. It shows which part matters. Like taking one ingredient out of a recipe to find out what it does.

---

## Part 4: The networks

**Convolution:** slide a small window (a **filter** or **kernel**, for example 3×3) over the image and look for a pattern such as an edge.

**CNN (Convolutional Neural Network):** many convolution layers stacked. Early layers find edges, middle layers find eyes and noses, deep layers find complex patterns.

**Feature:** something useful the network has picked up from the input.

**Feature extractor / backbone / encoder:** the main body of the network, which turns an image into features. In this project the three words mean nearly the same thing.

**Feature map:** a grid showing where in the image a feature was found.

**Receptive field:** how much of the image one unit can see. A 3×3 window sees only a tiny area.

**Pooling:** shrinking a feature map by keeping the maximum or average of each area.

### 2D CNN vs 3D CNN

- A **2D CNN** looks at a photo. It can say "this edge is blurry".
- A **3D CNN** looks at a stack of photos in time order. It can say "this face jumped between frames".

### Names you will meet

| Name | In one line |
| --- | --- |
| **ResNet** | A CNN with shortcut (skip) connections, which allow very deep networks to train. ResNet50 has 50 layers |
| **Xception** | A CNN with a cheaper kind of convolution. The strongest detector in the FaceForensics++ paper |
| **EfficientNet** | A CNN family balanced for size and accuracy. **B0** is the smallest, B7 the largest. We start with B0 |
| **I3D** | "Inflated 3D": take a 2D CNN and stretch its filters along time, so image-trained weights can be reused for video |
| **RNN / LSTM / GRU** | Networks that read a sequence step by step with a memory. GRU is a lighter LSTM |
| **Transformer** | Reads the whole sequence at once and uses attention to decide what matters |
| **ViT** | Vision Transformer: cuts an image into patches and treats them like words |

**Attention:** letting the model decide which parts of the input matter for each other part.

**Query, key, value:** the three pieces inside attention. Think of a library: the *query* is your question, the *keys* are the book titles, and the *values* are the contents. Match the question to the titles, then read mostly from the best matches.

**Non-Local Block (NLBlock):** an attention block placed inside a CNN. A normal filter sees only its neighbours, while this compares every position with every other. So the model can notice that the smiling mouth does not match the still eyes. This is a **long-range dependency**.

**Dual stream:** two networks side by side. In the paper, one is 3D (motion) and one is 2D (detail).

**Fusion / concatenation:** joining the two outputs into one long list. If one gives `[1, 2]` and the other `[7, 8]`, joining gives `[1, 2, 7, 8]`.

---

## Part 5: Contrastive learning

This is the hardest part of the paper, so take it slowly.

### Embedding

The network turns each video into a list of numbers, called an **embedding** (also *representation* or *feature vector*). Treat it as an address on a map. Videos the model finds similar get nearby addresses. The map is the **embedding space** or feature space.

**Representation learning:** training the network to make a *good map*, before worrying about the final answer.

### The idea

Seat guests at a wedding: put family members at the same table and keep different families apart. If the seating is good, anyone can point to where one family ends and another begins.

**Contrastive learning** does this with embeddings: pull similar ones together, push different ones apart.

- **Anchor:** the sample we are looking at now
- **Positive:** a sample that should be near it (same class)
- **Negative:** a sample that should be far from it (other class)

**Supervised Contrastive Loss (SupCon):** contrastive learning that uses labels to decide who is a positive. All fakes are positives for a fake.

**Cosine similarity:** how much two embeddings point in the same direction. 1 = same direction, 0 = unrelated, -1 = opposite.

**Temperature (τ):** a strictness knob. A low value makes the model focus on the hardest, most confusing samples.

**Representation collapse:** a failure where every video gets the same address. The map is then useless. Negatives help to prevent it.

**Projection head:** a small extra network used only while training with contrastive loss.

**Intra-class** = within one class. **Inter-class** = between classes. We want small distances within, large distances between.

### The paper's three additions

Plain SupCon says "all fakes, sit together". But a mask-wearer (swap) and a puppet (reenactment) are quite different. Squeezing them onto one point throws information away.

**1. Domain-aware weight.** *Domain* here means the type of manipulation. Two fakes of the same type are pulled together fully (weight 1). Two fakes of different types are pulled more gently, for example with weight 0.5.
> Same family gets the same table. Cousins get the next table, not the same chair.

**2. GMM-based weight.** A **Gaussian Mixture Model** describes data as several overlapping bell-shaped groups, or clusters. The paper uses cluster similarity to decide how hard to pull a pair: very similar pairs strongly, less similar pairs weakly.

**3. MMD (Maximum Mean Discrepancy).** Contrastive loss works on pairs. MMD compares two whole *crowds*: is the overall spread of real videos different from that of fake ones? The paper uses it to keep the whole map balanced.

- **Distribution:** how the data is spread out overall
- **Kernel (RBF kernel):** here, a function that scores how close two points are. Identical points get 1, faraway points get almost 0. (Not the same as a CNN kernel.)
- **λ (lambda):** a knob for how much the MMD part counts in the total loss

Total loss = weighted contrastive loss + λ × MMD

**Did it help?** Plain SupCon: 67.3%. With the two weights: 89.1%. With everything: **91.1%**.

### The final classifier

The map is ready, so now draw the boundary.

**SVM (Support Vector Machine):** draws the line with the widest possible empty road between the two classes. The width of that road is the **margin**, and the line is called a **hyperplane** when there are many dimensions.

**Hinge loss:** the SVM's loss. It gives zero penalty only if a sample is on the correct side *and* clear of the road.

Formula: `max(0, 1 - y × score)`, where y is +1 or -1.

| True y | Score | Loss | Meaning |
| --- | --- | --- | --- |
| +1 | 2.0 | 0 | Correct and safely clear |
| +1 | 0.3 | 0.7 | Correct, but too close to the line |
| +1 | -1.0 | 2.0 | Wrong side |

**MLP (Multi-Layer Perceptron):** a plain, fully connected neural network. The paper uses a small MLP trained with hinge loss, so it is "SVM-style".

---

## Part 6: Measuring results

Say we test 100 fakes and 100 real videos, and treat "fake" as the positive class:

| | Model says fake | Model says real |
| --- | --- | --- |
| **Actually fake** | 85 (true positive) | 15 (false negative, a missed fake) |
| **Actually real** | 3 (false positive, a false alarm) | 97 (true negative) |

This table is a **confusion matrix**. From it:

| Metric | Question it answers | Here |
| --- | --- | --- |
| **Accuracy** | How many answers were right overall? | (85 + 97) / 200 = 91% |
| **Precision** | When it says "fake", how often is it right? | 85 / 88 = 96.6% |
| **Recall** | Of all the fakes, how many did it catch? | 85 / 100 = 85% |
| **F1-score** | One number balancing precision and recall | 0.90 |

I chose these numbers because they land very close to the paper's best result (91.1%, 96.6%, 85.2%, 0.905). In plain words, the paper's model rarely raises a false alarm but misses about 15 fakes in every 100.

**Threshold:** the cut-off for calling something fake, often 0.5. Change it and accuracy, precision and recall all change.

**AUC (Area Under the ROC Curve):** judges the model without picking a threshold. Simple meaning: *take one random fake and one random real video; what is the chance that the fake gets the higher score?*

- 1.0 = perfect, 0.5 = coin toss
- Example: fakes score 0.9 and 0.6, reals score 0.7 and 0.2. Of the 4 pairs, the fake wins 3. AUC = 0.75

**ROC curve:** the graph behind AUC. It plots fakes caught against false alarms, for every threshold.

**Class imbalance:** far more of one class than the other. Celeb-DF has 5,639 fakes and 590 real videos, so always saying "fake" is about 90% accurate and still useless. AUC exposes this, because it would be 0.5.

**Frame-level vs video-level:** a score for each frame, or one for the whole video. We average the frame scores to get the video score.

### Speed and size

**Inference:** using the trained model. **Latency / inference time:** how long one prediction takes.

**FLOPs:** the number of calculations needed for one prediction. More means slower and heavier. G means billion.

---

## Part 7: Datasets and preprocessing

| Dataset | What it is | Our use |
| --- | --- | --- |
| **FaceForensics++ (FF++)** | 1,000 real videos plus fakes made from them by several methods | Train and test in S6 |
| **Celeb-DF v2** | 590 real celebrity videos and 5,639 more realistic fakes | Unseen test in S7 |
| **DFDC** | Meta's very large Deepfake Detection Challenge set | Unseen test in S7 |
| **FakeAVCeleb** | Fakes in both video and voice | Sound check in S8 |

**Raw, c23, c40:** FF++ compression levels. Raw is untouched, c23 is lightly compressed (good quality), c40 is heavily compressed (poor quality, like a video forwarded many times). Compression wipes out small flaws, so c40 is harder.

**Train / validation / test split:** study material, mock test, final exam. The final exam must stay unseen.

**Data leakage:** when exam questions slip into the study material. Here it happens if frames of the same video land in both train and test. Scores look great but mean nothing.

**Intra-dataset test:** exam from the same book you studied.
**Cross-manipulation test:** same book, but a chapter you skipped.
**Cross-dataset test:** a different book altogether. This is the real challenge.

**Leave-one-method-out:** train on three fake methods, test on the fourth, then rotate.

**Domain shift:** when test data looks different from training data (new camera, new method, new compression). It is the reason accuracy drops.

### Preparing the videos

**Face detection:** finding the face in a frame. **RetinaFace** and **MTCNN** are ready-made networks for this.

**Face crop with margin:** cut out the face *plus a little around it*, because the pasting edge is often just outside the face.

**fps (frames per second):** FF++ videos run at about 30.

**Frame sampling:** choosing which frames to use. 20 frames in a row cover only 0.66 seconds, so they look almost the same. Taking every 5th frame covers more than 3 seconds, so more movement is visible.

**Optical flow:** a method that estimates how each pixel moves between frames. The paper tried it for choosing frames, but simple even spacing did better.

**IQR (Interquartile Range) filter:** a way to remove odd samples. Sort the values and take the middle 50%; its width is the IQR. Anything more than 1.5 × IQR outside that middle part is usually treated as an outlier. If the middle half of videos have 280 to 320 frames, the IQR is 40, so we keep 220 to 380.

---

## Part 8: Explainability

**Explainable AI (XAI):** making a model show *why* it gave an answer.

It matters because "this video is 92% fake" is hard to trust alone. "92% fake, because of this area around the mouth" can be checked by a person.

**Heatmap:** a coloured overlay. Red = this area affected the decision a lot, blue = very little.

**Grad-CAM:** the most common way to make this heatmap for a CNN:

1. Run the image and get the "fake" score.
2. Use gradients to ask which feature maps raised that score the most.
3. Add up the feature maps, giving more weight to the important ones.
4. Keep the positive part, stretch it to image size and colour it.

**Grad-CAM++:** an improved version that copes better when several areas matter.

**t-SNE:** squeezes long embeddings down to 2D dots so we can plot the map. Good for looking, but distances in the picture are not exact.

**Qualitative** = judged by looking. **Quantitative** = judged with numbers.

### The main idea of the S6 project

The paper checks heatmaps by looking. I check them with numbers.

**Manipulation mask:** a black-and-white image from FF++ marking which pixels were changed. It works as the *answer key* for the heatmap.

**IoU (Intersection over Union):** overlap ÷ total area covered by either one.
> Heatmap covers 100 pixels, mask covers 120, they share 80. IoU = 80 / (100 + 120 - 80) = 0.57. A perfect match is 1, no overlap is 0.

**Binarising:** a heatmap has shades and a mask is only yes/no. So before computing IoU, we pick a cut-off and turn the heatmap into yes/no too.

**Pointing game:** a simpler check. Is the *hottest single point* inside the mask? Yes = hit, no = miss. The score is the percentage of hits.

**Why this matters:** a student can guess the right answer with wrong working. In the same way, a model can say "fake" correctly while looking at the background. This test catches that.

---

## Part 9: Terms for S7 and S8

You only need a rough idea of these for now.

| Term | Simple meaning |
| --- | --- |
| **Temporal head** | A small GRU or Transformer added on top, which reads frame features in order |
| **Robustness** | Still working after the video is compressed, resized or blurred |
| **Self-blended images** | Make a practice fake by blending a face with a slightly altered copy of itself. Teaches the model to spot blending edges in general |
| **Self-supervised pretraining** | First learn what normal faces look like, without labels |
| **Audio-visual detection** | Check that lips and voice match |
| **Knowledge distillation** | A big "teacher" model trains a small "student" model to copy it |
| **Quantisation** | Store weights with fewer bits, such as 8 instead of 32. Smaller and usually faster, with a small loss in accuracy |
| **Pruning** | Remove parts of the network that contribute little |
| **MobileNet / EfficientNet-Lite** | Small networks designed for phones |
| **ONNX / TFLite** | File formats for running a trained model outside the training code, including on phones |
| **Wavelet transform** | Splits an image into a smooth part and fine detail. The paper keeps only the smooth part to run faster, and loses some accuracy |
| **User study** | Ask real people whether the explanations helped them decide |

### Tools

| Tool | Used for |
| --- | --- |
| **PyTorch** | Building and training networks |
| **timm** | A library of ready-made image models |
| **OpenCV** | Reading videos and handling images |
| **scikit-learn** | Computing AUC, F1 and similar |
| **pytorch-grad-cam** | Making the heatmaps |
| **Streamlit** | Quick demo web page in Python |
| **FastAPI** | A proper backend for the final app |
| **Kaggle / Colab** | Free GPUs in the cloud |
| **CUDA** | NVIDIA's software for running code on its GPUs |

### Other models named in the paper

These appear in its comparison tables. One line each is enough.

| Name | Idea |
| --- | --- |
| **NPR** | Looks at how neighbouring pixels relate, to catch traces left when a generator enlarges images |
| **RECCE** | Learns to rebuild real faces, then uses what it cannot rebuild well as a clue |
| **GenConViT** | Mixes CNN and Transformer parts with generative models |
| **OST** | Adapts itself to each test sample before deciding |
| **Decoupling** | Separates clues common to all fakes from clues specific to one method |
| **MARLIN** | Learns facial video features by hiding parts and predicting them |
| **SimCLR, BYOL, SwAV** | Well-known self-supervised methods for learning representations without labels |
| **Triplet loss** | An earlier contrastive loss using one anchor, one positive and one negative |

---

## Part 10: Quick lookup

**The paper in five steps**

1. Crop the face with a margin and take 20 spaced-out frames.
2. A 3D network studies motion and a 2D network studies detail.
3. Contrastive training arranges real and fake videos on a map.
4. A max-margin classifier draws the boundary.
5. Test on fakes and datasets it has never seen.

**My project in three steps**

1. **S6:** detect fakes and measure whether the heatmap points at the right area.
2. **S7:** test on unseen data and find out how much it drops.
3. **S8:** reduce that drop and build a usable app.

**Numbers worth remembering**

| Number | What it is |
| --- | --- |
| 91.1% | Paper's accuracy on FF++, trained on only two fake types |
| 85.0% / 87.2% | Its accuracy on Celeb-DF / DFDC, never seen in training |
| 71.2% / 85.7% | Accuracy with only the 2D / only the 3D network |
| 154.9 M | Its number of parameters |

**Words that are easy to mix up**

| These two | Difference |
| --- | --- |
| Deepfakes (method) / deepfakes (general) | One technique / all such videos |
| Kernel in a CNN / kernel in MMD | Sliding filter / closeness score |
| Precision / recall | Few false alarms / few missed fakes |
| Intra-class / intra-dataset | Within one category / train and test on the same dataset |
| Validation / test set | For tuning / for the final score only |
| Domain weight / domain shift | Manipulation type / change in the data |

### Check yourself

Try to answer without scrolling up. If you can, you understand the project.

1. Why does a detector with 97% accuracy fail on a new kind of fake?
2. What can a 3D CNN see that a 2D CNN cannot?
3. In contrastive learning, what are the anchor, the positive and the negative?
4. Why not pull all fakes together equally?
5. Why can 90% accuracy be useless on Celeb-DF?
6. What does the mask do in this project, and what does IoU measure?
7. How can a model be right for the wrong reason?

<details>
<summary>Answers</summary>

1. It learned flaws specific to the methods it trained on, and the new method does not have them.
2. Changes over time, such as flicker or unnatural movement.
3. The current sample, a sample of the same class, and a sample of the other class.
4. Swap and reenactment fakes differ a lot. Forcing them together loses useful information and hurts generalisation.
5. About 90% of its videos are fake, so always answering "fake" gets that score without detecting anything.
6. It is the answer key showing which pixels were changed. IoU measures how much the heatmap overlaps with it.
7. It can give the correct label while looking at something irrelevant, such as the background.

</details>
