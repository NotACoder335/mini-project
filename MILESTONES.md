# Milestones

Tracks what is done, what is next, and what each semester must produce. The detailed plan is in [ROADMAP.md](ROADMAP.md).

**How to use:** change `[ ]` to `[x]` when a step is finished, and update the "Where I am now" section.

---

## Where I am now

**Last updated:** 31 December 2026

**Stage:** getting ready for S6. Planning is done. No code written, no data collected and no model trained yet.

| Stage | Status |
| --- | --- |
| Planning | Done |
| S6 preparation (requests, setup) | **Now** |
| S6 mini project | Not started |
| S7 final-year project, phase 1 | Not started |
| S8 final-year project, phase 2 | Not started |

### Do these next

1. [ ] Show [OVERVIEW.md](OVERVIEW.md) to my guide and get the topic approved
2. [ ] Ask my guide if unofficial Kaggle copies can be used while waiting for official access
3. [ ] Send the FaceForensics++ request
4. [ ] Send the Celeb-DF request
5. [ ] Set up the Kaggle account and turn on GPU access
6. [ ] Set up the Python environment

---

## Done so far

- [x] Topic chosen: explainable deepfake video detection
- [x] Backing paper chosen: Son and Kim, IEEE Access, 2025
- [x] Paper added to the repo
- [x] Plan for S6 to S8 written
- [x] Overview, paper explanation and beginner guide written
- [x] Pictures explaining heatmaps made
- [x] Checked where each dataset can be found

---

## How to request the datasets

| Dataset | Form | Needed for | Status |
| --- | --- | --- | --- |
| FaceForensics++ | [Google form](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform) | S6, S7, S8 | Not sent |
| Celeb-DF v2 | [Google form](https://forms.gle/2jYBby6y1FBU3u6q9) | S7 | Not sent |
| DFDC | [Kaggle competition page](https://www.kaggle.com/c/deepfake-detection-challenge), accept the rules | S7 | Not done |
| FakeAVCeleb | [Google form](https://docs.google.com/forms/u/1/d/e/1FAIpQLSfPDd3oV0auqmmWEgCSaTEQ6CGpFeB-ozQJ35x-B_0Xjd93bw/viewform) | S8 | Send during S7 |

**Steps**

1. Read the dataset's terms of use.
2. Open the form and use my **college email** if I have one. It shows that I am a student.
3. Give my real details, and my guide's name if the form asks for a supervisor and my guide agrees.
4. Paste the purpose text below if the form asks for a reason.
5. Note the date sent in the table above.
6. Check the inbox and the spam folder. The FaceForensics++ team says that no reply within a week may mean their email is bouncing.

**Purpose text**

> I am a third-year B.Tech Artificial Intelligence and Machine Learning student at Mar Athanasius College of Engineering, Kerala, India. I am requesting this dataset for my academic project on explainable deepfake video detection. I will use it only for non-commercial research, to train and test a detection model and to study whether its heatmaps match the manipulated regions. I will not share the data, and I will follow the terms of use and cite your paper.

The last part is a promise, so the dataset must never be uploaded to this repo or shared publicly.

**While waiting:** Kaggle has unofficial copies of the FaceForensics++ (c23) and Celeb-DF v2 videos. Use them only if my guide agrees. The copies I found do not list the **masks**, which are needed for the heatmap check, so official FaceForensics++ access is still required.

**If the masks come late:** compare each fake frame with its matching real frame and mark the pixels that differ. This gives only a rough mask, so the report must say so.

---

## S6: build a detector and check its heatmaps

**About January to April/May 2027**

| Milestone | Weeks | Finished when |
| --- | --- | --- |
| M1. Setup | 1 | Requests sent, environment runs |
| M2. Reading | 2-3 | Table of 10-15 papers ready |
| M3. Data | 4-5 | Face crops saved on Kaggle |
| M4. Model | 6-8 | Accuracy, F1 and AUC measured on the test set |
| M5. Heatmap check | 9-10 | Heatmap scores ready for each fake type |
| M6. Demo | 11 | App runs on a laptop |
| M7. Report | 12-13 | Report submitted |

**M1. Setup**
- [ ] Topic approved by guide
- [ ] Dataset requests sent
- [ ] Python environment and Kaggle working
- [ ] `.gitignore` added, so that videos and models are never uploaded

**M2. Reading**
- [ ] Read the backing paper and the FaceForensics++ paper
- [ ] Read 10-15 related papers and fill in a comparison table
- [ ] Check whether others have already scored heatmaps against masks

**M3. Data**
- [ ] Get the FaceForensics++ c23 videos
- [ ] Get the masks
- [ ] Pick frames, find faces and crop them with a margin
- [ ] Split using the official train, validation and test lists

**M4. Model**
- [ ] Train EfficientNet-B0
- [ ] Train Xception
- [ ] Average the frame scores to get one score per video
- [ ] Record accuracy, F1 and AUC

**M5. Heatmap check (my main addition)**
- [ ] Make Grad-CAM and Grad-CAM++ heatmaps
- [ ] Compare them with the masks using IoU and the pointing game
- [ ] Make a results table for each fake type

**M6. Demo**
- [ ] App that takes a video and shows the score and heatmap

**M7. Report**
- [ ] Report, slides and viva preparation

**Output of S6:** trained model, heatmap scores, demo app, report.

---

## Summer break

**About May to July 2027**

- [ ] Write a short paper on the S6 results, if my guide agrees
- [ ] Get Celeb-DF and a small part of DFDC ready

---

## S7: find where it fails

**About July to November 2027**

| Milestone | Finished when |
| --- | --- |
| M8. Movement check | Model using several frames together is compared with the S6 model |
| M9. New datasets | Tested on Celeb-DF and part of DFDC |
| M10. New fake types | Trained on three fake types, tested on the fourth |
| M11. Low quality | Tested on compressed, resized and blurred videos |
| M12. Phase 1 review | Report and results presented |

- [ ] M8. Add a GRU or a small Transformer
- [ ] M9. Test on the new datasets
- [ ] M9. Repeat the paper's setup (train on FaceSwap + Face2Face) for a fair comparison
- [ ] M10. Leave out one fake type at a time
- [ ] M11. Test on low-quality videos
- [ ] M12. Phase 1 report
- [ ] Send the FakeAVCeleb request for S8

**Output of S7:** a table showing how much the results drop on new data, and the phase 1 report.

---

## S8: improve it and finish

**About January to April 2028**

| Milestone | Finished when |
| --- | --- |
| M13. Better training | One new method tried and compared with S7 |
| M14. Voice check | Lip and voice mismatch is detected |
| M15. Smaller model | Speed measured on a phone or laptop |
| M16. Final app | Shows the result, heatmap and reason |
| M17. User test | A few people try it and give feedback |
| M18. Final submission | Report, demo and paper finished |

- [ ] M13. Pick one method with my guide, such as the backing paper's contrastive training
- [ ] M14. Add the lip and voice check
- [ ] M15. Make the model smaller
- [ ] M16. Build the final app
- [ ] M17. Run a small user test
- [ ] M18. Final report, demo and paper

**Output of S8:** improved model, final app, final report and a paper.

---

## If time runs short

Finish these first:

- **S6:** M3, M4 and M5. The demo can stay simple.
- **S7:** M9, because testing on new datasets is the main goal.
- **S8:** M13 and M16. The voice check and the smaller model can be reduced.
