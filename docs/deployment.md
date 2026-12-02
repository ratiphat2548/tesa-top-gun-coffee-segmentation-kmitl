# Raspberry Pi 5 deployment

Use 64-bit OS/Python with compatible CPU PyTorch/torchvision. Install dependencies before offline inference.

```bash
python -m pip install -r requirements.txt
python infer.py --input /path/to/images --weights weights --out outputs/run_001
```

Provide the complete NCNN export under weights/best_ncnn_model plus inference_config.json. Default backend prefers NCNN over PT; --backend pt uses local weights/best.pt explicitly.

Outputs use instance IDs 1..N per image, background 0, and original EXIF-corrected polygon coordinates. Root infer.py emits all class names in lowercase. Derive masks, prediction objects, and downstream MQTT counts from the same final instance list.

**Integration boundary:** client.py HTTP/MQTT publisher is not included. This snapshot does not claim to be the complete Day 3 submission. Import and credit the team's actual integration before presenting an end-to-end system.

```bash
python benchmark_pi.py --input /path/to/images --weights weights \
  --out benchmark/run_001 --warmup 5
```

Record OS, packages, cooling, power, image size, threads, repeats, and timed stages. This warmed diagnostic includes read/ROI/predict/mask/PNG, but excludes final JSON, overlay, HTTP, and MQTT. No measured Pi 5 logs are included yet.
