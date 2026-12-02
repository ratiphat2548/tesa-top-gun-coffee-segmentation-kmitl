# Evaluation

| Protocol | Settings | Meaning |
|---|---|---|
| Package F1 | conf=0.35, imgsz=640, ROI and mask cleanup | Operating-point performance of PNG/polygon outputs |
| Native mAP | conf=0.001, confidence curve, no package cleanup | Framework mask AP; new scope uses prepared crops, old scope uses full images |

F1@IoU0.95 is F1 at a 0.95 instance-match threshold, **not** F1 averaged over IoU 0.50–0.95. Class-aware matching additionally requires the class to be correct. Native precision/recall should not be interpreted as package precision/recall at conf=0.35.

New validation: 4 images / 31 beans. Old validation: 127 images / 3,410 instances (120 synthetic, 7 real images). Training augmentation uses train sources only, but rearranged photos of the same physical beans may remain related without verified group metadata. Repeated selection on validation means these scores are not untouched-test estimates.

ClassBoost improved new-set mask AP50–95 for broken (47.36% to 58.38%) and immature (66.13% to 79.14%), but shell decreased (86.17% to 78.50%). Aggregate gains do not imply every class improved.

The compression/pruning table predates ClassBoost and uses its own S fine-tuned baseline. Later regularization and final-refit workflows are excluded. Once former new-val images enter final-refit training, their `fit_seen` results cannot be called test results.

Recorded results are transcribed from the development tables. Source/package smoke tests do not rerun GPU training, NCNN inference, or Pi 5 timing. Reproduction needs original data and checkpoints.
