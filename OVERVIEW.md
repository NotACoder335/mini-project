# Explainable deepfake video detection: the rough idea

A short overview in simple words. For more detail, see [ELI23.md](ELI23.md) (every term explained), [EXPLAIN.md](EXPLAIN.md) (the paper in depth) and [ROADMAP.md](ROADMAP.md) (full plan).

## The idea

A deepfake is a video where someone's face has been changed using AI. Many tools can detect them, but they have two problems:

1. **They fail on new fakes.** They learn the mistakes of the fakes they trained on, so a new type of fake gets past them.
2. **They don't show a reason.** They only say "fake", so it is hard to trust them.

My project builds a detector that says real or fake, **shows which part of the face looks wrong**, and is then improved to work on new types of fakes.

## Where the paper comes in

The base paper is by [Son and Kim (IEEE Access, 2025)](https://doi.org/10.1109/ACCESS.2025.3598782), and it works on the first problem. It trains the model to keep real videos in one group and fake videos in another, using both single frames and movement. It trained on only two types of fakes, and got these results:

| Tested on | Accuracy |
| --- | --- |
| FaceForensics++ (the dataset it trained on) | 91.1% |
| Celeb-DF (never seen) | 85.0% |
| DFDC (never seen) | 87.2% |

**What it leaves open:** it shows heatmaps, but only judges them by eye. My project measures them with numbers. The paper is also what I compare against in S7 and S8.

> **Dataset:** a collection of videos used to train or test the model.
>
> **Heatmap:** colours placed over the face. Red areas affected the answer the most.

## The full process

1. Take a video and pick some frames.
2. Find the face and crop it.
3. The model gives each frame a fake score.
4. Average the scores to get one answer for the video.
5. Make a heatmap showing where the model looked.
6. During testing, compare the heatmap with the area that was really changed.

> **Frame:** one still picture from a video.
>
> **Mask:** an image from the dataset that marks the area really changed. It works like an answer key.

This picture shows step 6. Both models say "fake" correctly, but only the first one looks at the right place. It is a drawn example, not a real result.

![Two cases where the model correctly says fake. In the first the heatmap covers the faked mouth. In the second it covers a window in the background](docs/images/heatmap_vs_mask.png)

> **IoU:** how much the heatmap and the mask overlap. 1 is a perfect match, 0 is no overlap.
>
> **Pointing game:** a hit if the hottest point of the heatmap is inside the mask, otherwise a miss.

## Plan from S6 to S8

| Semester | Main question | Work | Expected output |
| --- | --- | --- | --- |
| **S6** | Can it detect fakes and show why? | Train a basic model, make heatmaps, compare them with masks | Working model, heatmap scores, demo app, report |
| **S7** | Where does it fail? | Test on new datasets, new fake types and low-quality videos; add movement checking | Table showing how much the accuracy drops, phase 1 report |
| **S8** | How can we improve it? | Try a better training method such as the paper's, add a lip and voice match check, make the model smaller | Improved model, final app, final report and a paper |

## Final expected output

An app where you upload a video and see:

- **Result:** real or fake, with a score
- **Heatmap:** the area that looks wrong
- **Reason:** a short explanation, such as "unusual area near the mouth"

I expect good results on known fakes and a clear drop on new ones. Measuring that drop is S7, and reducing it is S8. Nothing is trained yet, so there are no results of my own so far.

## In 30 seconds

> Deepfake detectors work well on fakes they know but fail on new ones, and they don't explain their answer. The base paper improves detection of new fakes. My project builds a detector that also shows where the face looks fake, and measures whether it is looking at the right place. In S6 I build it, in S7 I find where it fails, and in S8 I improve it and make the final app.
