# S ClassBoost -> NCNN FP16: training source and Colab

โค้ดสำหรับงาน **S ClassBoost ก่อน regularization และก่อน final refit**
เครื่องเป้าหมาย inference: **Raspberry Pi 5**; ฝึกบน Colab NVIDIA GPU

`ClassBoost` คือชื่อกระบวนการปรับข้อมูลและ fine-tune ของโครงการนี้
สถาปัตยกรรมยังเป็น YOLO26s-seg ขนาด S; ไม่ได้ทำ pruning, KD หรือ INT8 ใน workflow นี้

## สิ่งที่อยู่ในชุดโค้ด

- `train.py`: CLI สำหรับ prepare / train / evaluate / export / bundle-existing
- `coffee_classboost/`: โค้ดเครื่องมือที่แยกจาก PAYLOAD ใน Colab เดิม เซลล์ 1-18
- `configs/classboost.json`: ค่าที่ใช้สร้างข้อมูลและฝึก
- `pi/`: inference / benchmark ต้นฉบับสำหรับตรวจย้อนกลับ
- `requirements-train.txt`: dependency สำหรับฝึกและ export
- `requirements.txt`: dependency สำหรับ inference บน Pi
- `SOURCE_FILES_SHA256.json`, `source_provenance.json`: ตรวจความตรงกับโค้ดต้นฉบับ

ต้องเก็บ `train.py` พร้อมโฟลเดอร์และไฟล์เหล่านี้ การคัดลอกเฉพาะ train.py ไม่พอ
ไม่มีการดาวน์โหลด weight เริ่มต้นโดยอัตโนมัติ และ ZIP ชุดโค้ดไม่ได้บรรจุ weight หรือ dataset

## ทางเลือก A: แพ็กโมเดลที่ฝึกไว้แล้ว (ไม่ต้องเทรนซ้ำ)

ใช้ Python 3.10+; คำสั่งนี้ใช้ standard library ไม่ต้องติดตั้ง PyTorch หรือใช้ GPU
ชี้ไปยังโฟลเดอร์ ClassBoost ที่ sync บน Drive ซึ่งมี state.json, config.json,
models/baseline.pt, models/selected.pt และ exports/ ที่สร้างไว้แล้ว

```bash
python train.py bundle-existing \
  --project "/content/drive/MyDrive/dataset day3/Day3_ClassBoost/classboost_s_v1" \
  --expected-chosen trial_a_last \
  --output "/content/drive/MyDrive/dataset day3/ClassBoost_Submission_Exports"
```

คำสั่งนี้อ่านไฟล์เดิมโดยไม่แก้น้ำหนัก ไม่ฝึก ไม่ export ซ้ำ ตรวจ PT hash และ export recipe
รวมทั้ง hash ในรายงานประเมิน NCNN ถ้ามีให้ตรวจ แล้วสร้าง ZIP ใหม่ภายนอกโครงการเดิม
`--expected-chosen trial_a_last` ใช้ป้องกันการเลือกผิดโครงการสำหรับโมเดลที่เราตกลงใช้
หาก checkpoint ไม่ตรงให้ตรวจพาร์ธและ state ก่อน ไม่ควรลบเงื่อนไขเพื่อข้ามข้อผิดพลาด

ZIP ที่สร้างจริงจะมี:

- `train.py`, helpers, configs, requirements, README
- `weights/best.pt`: checkpoint .pt ที่ตรงกับรุ่น deployment ที่ผ่านเกณฑ์
- `weights/best_ncnn_model/`: NCNN FP16 เดิม คัดลอกโดยตรวจ checksum
- `weights/inference_config.json`: conf=0.35, imgsz=640, ROI=auto
- `infer.py`, `benchmark_pi.py`, `provenance.json`, `checksums.json`
- `training_records/`: state, selection และรายงานที่มีอยู่ ใช้ตรวจย้อนกลับ

หากระบบเลือก baseline เป็น deployment จะบันทึกว่าเป็น baseline อย่างชัดเจนใน provenance
ไม่สวมชื่อว่าเป็น ClassBoost trial ที่พัฒนาดีขึ้น

## ทางเลือก B: สร้างข้อมูลและฝึก ClassBoost ใหม่

ใช้ Colab GPU และโครงการใหม่ เช่น classboost_s_submission_v1
ต้องมี **full-session backup ของ Day3_Finetune** ที่มีข้อมูลฝึก, label, split,
tools และ focus_state.json ซึ่งบันทึก fine-tuned best.pt ไว้
Pi ZIP หรือ weight อย่างเดียวใช้แทน full-session dataset ไม่ได้
ข้อมูลฝึกไม่ถูกบรรจุใน ZIP ส่งโค้ด หากกรรมการต้องฝึกซ้ำต้องให้ dataset/backup ที่เกี่ยวข้องด้วย

```bash
python -m pip install -r requirements-train.txt
python train.py inspect
python train.py all \
  --root /content/coffee_classboost/classboost_s_submission_v1 \
  --drive "/content/drive/MyDrive/dataset day3/Day3_ClassBoost/classboost_s_submission_v1" \
  --source-zip "/path/to/full_day3_finetune_session.zip" \
  --output "/content/drive/MyDrive/dataset day3/ClassBoost_Submission_Exports"
```

หรือเรียกแยก `prepare`, `train`, `evaluate`, `export` ด้วย root/drive/config เดียวกัน
เมื่อต้องกู้ runtime ให้เพิ่ม `--restore` และเพิ่ม `--resume` สำหรับขั้น train
`--restore-zip` ใช้ระบุ full backup ของโครงการ ClassBoost ที่จะกู้ ถ้าไม่ระบุจะอ่าน pointer บน Drive
บันทึก checkpoint ขึ้น Drive หลังจบแต่ละ epoch; epoch ที่ค้างอาจต้องทำใหม่
การเปลี่ยน config หลังเริ่มแล้วต้องใช้โครงการใหม่

ขั้นตอนฝึกตามต้นฉบับ:

1. นำเข้า S fine-tuned .pt และแยก train/validation เดิมไว้
2. วัด baseline และหาภาพยากจาก train เท่านั้น ไม่มี pseudo-label
3. เก็บ train เดิม เพิ่ม copy-paste 200 ภาพ, real augment 8 ชุด/ภาพ และ hard-source bonus 4
4. เน้น broken-shell, good-immature, parchment-immature, black-husk; ไม่ใช้ภาพ val สร้าง train
5. trial_a: cls=0.50; trial_b: cls=0.75 ทั้งคู่เริ่มจาก baseline เดียวกัน
6. AdamW, lr0=0.00003, imgsz=640, batch=2, สูงสุด 20 epochs/trial, patience=7, seed=42
7. ประเมิน best/last แล้วเลือกด้วย F1 class-aware ที่ mask IoU>=0.95 เฉลี่ย new_val/old_val เท่ากัน
8. new F1 ต้องไม่ลด; old F1 และ geometry ลดได้ไม่เกิน 2 จุดเปอร์เซ็นต์ และคะแนนเฉลี่ยต้องดีขึ้นจึงเปลี่ยนจาก baseline
9. export NCNN ด้วย quantize=16 แล้วตรวจ export เทียบ baseline FP16 อีกครั้ง พร้อมคำนวณ native Mask mAP

การฝึกใหม่อาจไม่ให้ checkpoint/hash/คะแนนตรงรุ่นเก่าทุกหลัก แม้ใช้ค่าฝึกเดียวกัน
ถ้าต้องส่งโมเดลเดิมที่วัดคะแนนไว้ให้ใช้ทางเลือก A

## รัน inference บน Raspberry Pi 5

หลังแตก ZIP **ที่มี weights จริง** และเข้าโฟลเดอร์ repo:

```bash
python -m pip install -r requirements.txt
python infer.py --input /path/to/test_images --weights weights --out outputs
python benchmark_pi.py --input /path/to/test_images --weights weights --out bench --warmup 5
```

ใช้ output ใหม่/ว่างทุกครั้ง ค่าเริ่มต้น CLI เลือก NCNN ก่อน .pt เมื่อมีทั้งคู่ใน weights/
ไฟล์ infer.py ระดับบนใน submission จะปรับชื่อคลาสให้เป็น lowercase ทั้ง 7 คลาส
(รวม parchment) เพื่อให้ตรง key ของ counts โดยไม่แก้ model หรือ internal training/evaluation helpers

ชุดนี้ครอบคลุม training, model export และ local inference เท่านั้น
**ยังไม่มี client.py สำหรับ HTTP + MQTT** ต้องรวมกับส่วน integration ของทีมก่อนส่ง repo สมบูรณ์
benchmark เป็น warmed diagnostic ซึ่งรวม read/ROI/inference/mask/PNG
แต่ไม่รวม final JSON, overlay และ HTTP/MQTT จึงไม่ใช่เวลาปลายทางครบทุกขั้น
ไม่มีผล latency บน Raspberry Pi 5 ที่ตรวจยืนยันจากเครื่องนี้

## การอ่านคะแนน

Package F1 วัดหลัง ROI/mask cleanup ที่ conf=0.35
Native Mask mAP ใช้ validator ที่ conf=0.001 และไม่ได้ผ่าน cleanup แบบ package
new_val_framework ใช้ภาพ crop เดิม; old_val_framework ใช้ภาพเต็ม
ควรเทียบก่อน-หลังภายใน scope และวิธีประเมินเดียวกัน
validation เดิมถูกใช้เลือกโมเดลและมี new_val เพียง 4 ภาพ/31 เม็ด
คะแนนเหล่านี้จึงไม่ใช่หลักฐานจาก test อิสระ และไม่รับรองว่าจะไม่ overfit
workflow นี้ไม่รวม regularization รุ่นต่อมาและไม่ย้าย val เข้า train แบบ final refit

## สถานะการตรวจชุดโค้ด

ตรวจ syntax ของ Python / เซลล์ notebook, CLI, การคัดลอกและป้องกันพาร์ธผิด,
การแพ็กด้วย fixture และการตรวจ checksum แล้ว
ไม่ได้รันการฝึก GPU หรือ export NCNN จริงซ้ำในเครื่องที่ใช้จัดชุดส่งนี้
ตรวจสอบการติดตั้ง dependency และรันจริงบน Colab/Pi ตามสภาพแวดล้อมของทีมอีกครั้ง
