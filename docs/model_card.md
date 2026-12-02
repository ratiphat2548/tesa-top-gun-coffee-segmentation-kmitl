# Model card: S ClassBoost NCNN FP16

| Field | Value |
|---|---|
| Architecture | YOLO26s-seg |
| Task | Seven-class instance segmentation |
| Classes | black, broken, good, husk, immature, parchment, shell |
| Workflow | Train-only class-focused augmentation and fine-tuning of existing S fine-tuned PT |
| Recorded selection | trial_a_last, before regularization/final-refit |
| Deployment | NCNN FP16, CPU, Raspberry Pi 5 target |
| Export size | Approximately 19.94 MiB |
| Inference | imgsz=640, conf=0.35, ROI=auto, max_det=500, no TTA |
| Included weights | None in initial source snapshot |

Intended setting: controlled tabletop coffee-bean images with light-paper backgrounds. Changes in light, camera, bean populations, occlusion, and background may alter performance. Test --roi full outside the intended ROI setting.

Mask postprocessing keeps the largest visible component, fills holes, and may discard very small/invalid polygons. These choices improve output consistency but can remove valid irregular fragments. Inspect broken/shell failure cases.

The small new validation set and repeated selection limit generalization claims. No independent hidden-test score or verified Pi 5 latency is reported here.

Future releases should include exact PT/NCNN hashes, config, source commit, dependencies, and saved evaluation provenance. Confirm the actual competition checkpoint before describing an asset as the championship submission.
