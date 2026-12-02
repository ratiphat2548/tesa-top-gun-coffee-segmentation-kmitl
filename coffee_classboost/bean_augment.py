"""Reviewed bean cutouts -> deterministic, split-isolated copy-paste dataset.

No model inference is performed here. All masks must already be reviewed.
Single visible component / no-hole constraints keep YOLO's one-polygon-per-
instance representation exactly consistent with the authoritative PNG masks.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

CLASSES = ["black", "broken", "good", "husk", "immature", "parchment", "shell"]


def _rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def _binary(path):
    with Image.open(path) as image:
        array = np.array(image.convert("L"))
        return array > (0 if array.max(initial=0) <= 1 else 127)


def mask_polygon(mask):
    """Return an exact outer contour, raising for holes or disconnected masks."""
    mask = np.asarray(mask, dtype=np.uint8)
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError("Empty instance mask")
    x, y, w, h = cv2.boundingRect(points)
    local = np.ascontiguousarray(mask[y:y+h, x:x+w])
    contours, hierarchy = cv2.findContours(local, cv2.RETR_CCOMP,
                                            cv2.CHAIN_APPROX_NONE)
    if len(contours) != 1 or hierarchy is None or hierarchy[0, 0, 2] != -1:
        raise ValueError("Mask has disconnected pieces or holes; review it first")
    contour = contours[0].reshape(-1, 2)
    if len(contour) < 3 or cv2.contourArea(contours[0]) < 1:
        raise ValueError("Mask is too thin/small for a polygon")
    check = np.zeros_like(local)
    cv2.fillPoly(check, [contours[0]], 1)
    if not np.array_equal(check, local):
        raise ValueError("Polygon does not exactly reproduce its instance mask")
    return contour + np.array([x, y])


def _validate(catalog, source_records):
    if not catalog:
        raise ValueError("No approved cutouts: finish the review step first")
    sources, source_split, cutouts = {}, {}, {"train": [], "val": []}
    for record in source_records:
        rec = dict(record)
        sid = str(rec["id"])
        split = str(rec["split"])
        if split not in cutouts:
            raise ValueError(f"Invalid source split for {sid}: {split}")
        if sid in source_split and source_split[sid] != split:
            raise ValueError(f"Source leakage across splits: {sid}")
        if sid in sources:
            raise ValueError(f"Duplicate source ID: {sid}")
        if not Path(rec["image_path"]).is_file():
            raise FileNotFoundError(rec["image_path"])
        rec.update(id=sid, split=split)
        sources[sid] = rec
        source_split[sid] = split
    seen_ids = set()
    for record in catalog:
        rec = dict(record)
        cid, sid = str(rec["id"]), str(rec["source_id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate cutout ID: {cid}")
        seen_ids.add(cid)
        split, name = str(rec["split"]), str(rec["class_name"])
        if split not in cutouts or name not in CLASSES:
            raise ValueError(f"Bad cutout split/class: {cid}")
        if sid not in sources or sources[sid]["split"] != split:
            raise ValueError(f"Source leakage or missing source for cutout: {cid}")
        if sources[sid]["class_name"] != name:
            raise ValueError(f"Cutout class differs from its single-class source: {cid}")
        image, mask = _rgb(rec["rgb_path"]), _binary(rec["mask_path"])
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Crop and mask dimensions differ: {cid}")
        try:
            mask_polygon(mask)
        except ValueError as exc:
            raise ValueError(f"Cutout {cid}: {exc}") from exc
        rec.update(id=cid, source_id=sid, split=split, class_name=name,
                   _rgb=image, _mask=mask, _class_id=CLASSES.index(name))
        cutouts[split].append(rec)
    for split, records in cutouts.items():
        absent = set(CLASSES) - {x["class_name"] for x in records}
        if absent:
            raise ValueError(f"{split} has no approved cutouts for: {sorted(absent)}")
    # Optional physical-bean group IDs prevent leakage between rearranged photos.
    groups = {}
    for records in cutouts.values():
        for rec in records:
            group = rec.get("group_id")
            if group not in (None, ""):
                if group in groups and groups[group] != rec["split"]:
                    raise ValueError(f"Physical-bean group leakage: {group}")
                groups[group] = rec["split"]
    return sources, cutouts


def _background(record, rng, size):
    if "_background_region" not in record:
        image = _rgb(record["image_path"])
        h, w = image.shape[:2]
        # The supplied photographs have clear paper above the central group.
        # Override per source with different photos; preview backgrounds.
        box = record.get("background_bbox", [int(w*.15), int(h*.05),
                                              int(w*.85), int(h*.20)])
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"Invalid background_bbox: {record['id']}")
        # Copy the small paper patch; do not retain a view of a 12 MP image.
        record["_background_region"] = image[y0:y1, x0:x1].copy()
    region = record["_background_region"]
    ph, pw = region.shape[:2]
    side = min(ph, pw)
    if side < 32:
        raise ValueError(f"Background patch is too small: {record['id']}")
    # Select the least textured/saturated of several same-split paper patches.
    candidates = []
    for _ in range(5):
        left = int(rng.integers(0, pw-side+1))
        top = int(rng.integers(0, ph-side+1))
        patch = region[top:top+side, left:left+side]
        small = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        score = float(hsv[..., 1].mean() + .5*hsv[..., 2].std())
        candidates.append((score, patch))
    patch = min(candidates, key=lambda item: item[0])[1]
    bg = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
    gain = float(rng.uniform(.94, 1.06))
    return np.clip(bg.astype(np.float32)*gain, 0, 255)


def _transform(rec, rng, size, long_side_range):
    rgb, mask = rec["_rgb"], rec["_mask"]
    ys, xs = np.nonzero(mask)
    rgb = rgb[ys.min():ys.max()+1, xs.min():xs.max()+1]
    mask = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    if rng.random() < .5:
        rgb, mask = rgb[:, ::-1].copy(), mask[:, ::-1].copy()
    if rng.random() < .5:
        rgb, mask = rgb[::-1].copy(), mask[::-1].copy()
    target = float(rng.uniform(*long_side_range))*size/640
    h, w = mask.shape
    scale = target/max(h, w)
    angle = float(rng.uniform(0, 360))
    rotation = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    cos, sin = abs(rotation[0, 0]), abs(rotation[0, 1])
    ow, oh = int(np.ceil(h*sin+w*cos))+4, int(np.ceil(h*cos+w*sin))+4
    rotation[:, 2] += np.array([ow/2-w/2, oh/2-h/2])
    alpha0 = mask.astype(np.float32)
    premult = rgb.astype(np.float32)*alpha0[..., None]
    alpha = cv2.warpAffine(alpha0, rotation, (ow, oh), flags=cv2.INTER_LINEAR)
    premult = cv2.warpAffine(premult, rotation, (ow, oh), flags=cv2.INTER_LINEAR)
    color = premult/np.maximum(alpha[..., None], 1e-6)
    # Conservative photometric change preserves the supplied class appearance.
    color = np.clip(color*float(rng.uniform(.94, 1.06)) +
                    rng.uniform(-3, 3, size=(1, 1, 3)), 0, 255)
    hard = alpha >= .5
    mask_polygon(hard)
    return color, alpha, hard


def _can_place(labels, hard, x, y, objects, min_visible_fraction, min_area):
    h, w = hard.shape
    patch = labels[y:y+h, x:x+w]
    overlaps = np.unique(patch[hard])
    for old_id in overlaps[overlaps != 0]:
        obj = objects[int(old_id)]
        bx0, by0, bx1, by1 = obj["_bbox"]
        visible = (labels[by0:by1, bx0:bx1] == old_id)
        trial = visible.copy()
        ix0, iy0, ix1, iy1 = max(x, bx0), max(y, by0), min(x+w, bx1), min(y+h, by1)
        trial[iy0-by0:iy1-by0, ix0-bx0:ix1-bx0] &= ~hard[iy0-y:iy1-y, ix0-x:ix1-x]
        area = int(trial.sum())
        if area < min_area or area/obj["original_area"] < min_visible_fraction:
            return False
        try:
            mask_polygon(trial)
        except ValueError:
            return False
    return True


def _shadow(canvas, hard, x, y, rng, direction):
    sigma = float(rng.uniform(1.1, 3.0))*canvas.shape[0]/640
    dx, dy = direction
    pad = int(np.ceil(3*sigma))+max(abs(dx), abs(dy))+2
    h, w = hard.shape
    local = np.pad(hard.astype(np.float32), pad)
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    local = cv2.warpAffine(local, matrix, (local.shape[1], local.shape[0]))
    local = cv2.GaussianBlur(local, (0, 0), sigma)
    left, top = x-pad, y-pad
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(canvas.shape[1], left+local.shape[1]), min(canvas.shape[0], top+local.shape[0])
    darkness = local[y0-top:y1-top, x0-left:x1-left]*float(rng.uniform(.08, .22))
    canvas[y0:y1, x0:x1] *= 1-darkness[..., None]


def _scene(pool, sources, rng, size, single_class_probability,
           long_side_range, shadows, min_visible_fraction):
    bg_record = sources[int(rng.integers(len(sources)))]
    canvas = _background(bg_record, rng, size)
    labels = np.zeros((size, size), np.uint16)
    objects = {}
    if rng.random() < single_class_probability:
        name = CLASSES[int(rng.integers(len(CLASSES)))]
        eligible = [rec for rec in pool if rec["class_name"] == name]
        class_mode = name
    else:
        eligible, class_mode = pool, "mixed"
    style = str(rng.choice(["sparse", "contact", "pile"], p=[.20, .30, .50]))
    count = int(rng.integers(*{"sparse": (3, 12), "contact": (12, 28), "pile": (25, 55)}[style]))
    center = rng.uniform(.35, .65, size=2)*size
    spread = {"sparse": .28, "contact": .20, "pile": .14}[style]*size
    direction = (int(rng.integers(2, 8)*size/640), int(rng.integers(3, 10)*size/640))
    min_area = max(12, int(25*(size/640)**2))
    for _ in range(count):
        rec = eligible[int(rng.integers(len(eligible)))]
        try:
            color, alpha, hard = _transform(rec, rng, size, long_side_range)
        except ValueError:
            # Rotation at very small scales can change topology. Retry another
            # object/transform, never fill holes or drop visible pieces silently.
            continue
        h, w = hard.shape
        if h >= size or w >= size or int(hard.sum()) < min_area:
            continue
        placed = False
        for _attempt in range(100):
            if style == "sparse":
                x, y = int(rng.integers(0, size-w+1)), int(rng.integers(0, size-h+1))
            else:
                px, py = rng.normal(center, spread)
                x = int(np.clip(px-w/2, 0, size-w))
                y = int(np.clip(py-h/2, 0, size-h))
            occupied = labels[y:y+h, x:x+w][hard] != 0
            overlap = float(occupied.mean())
            max_overlap = {"sparse": 0, "contact": .10, "pile": .40}[style]
            if overlap > max_overlap:
                continue
            if not _can_place(labels, hard, x, y, objects, min_visible_fraction, min_area):
                continue
            oid = len(objects)+1
            if shadows:
                _shadow(canvas, hard, x, y, rng, direction)
            patch = canvas[y:y+h, x:x+w]
            patch[:] = color*alpha[..., None] + patch*(1-alpha[..., None])
            labels[y:y+h, x:x+w][hard] = oid
            objects[oid] = {
                "id": oid, "class": rec["class_name"], "class_id": rec["_class_id"],
                "source_cutout_id": str(rec["id"]), "source_id": str(rec["source_id"]),
                "original_area": int(hard.sum()), "_bbox": [x, y, x+w, y+h],
            }
            placed = True
            break
        if not placed:
            continue
    if not objects:
        raise RuntimeError("Could not place any beans; check cutout sizes/masks")
    exported = []
    yolo = []
    for oid, obj in objects.items():
        mask = labels == oid
        polygon = mask_polygon(mask)
        public = {k: value for k, value in obj.items() if not k.startswith("_")}
        public.update(visible_area=int(mask.sum()), polygon=polygon.tolist())
        exported.append(public)
        # Sufficient precision for a sub-pixel round trip at practical image sizes.
        coords = " ".join(f"{float(value):.8f}" for value in (polygon/[size, size]).reshape(-1))
        yolo.append(f"{obj['class_id']} {coords}")
    return np.clip(canvas, 0, 255).astype(np.uint8), labels, yolo, {
        "background_source_id": str(bg_record["id"]), "style": style,
        "class_mode": class_mode, "requested_count": count, "objects": exported,
    }


def build_dataset(catalog, source_records, output_dir, n_train=600, n_val=120,
                  size=640, seed=42, single_class_probability=.75,
                  long_side_range=(30, 115), shadows=True,
                  min_visible_fraction=.45, overwrite=False, progress=True):
    """Generate synthetic images; return a small export summary.

    Each source record needs id, class_name, split and image_path. Optionally
    provide background_bbox=[x0,y0,x1,y1] for a checked blank-paper region.
    Catalog entries need id, source_id, class_name, split, rgb_path, mask_path;
    optional group_id groups repeated physical beans across rearranged photos.

    All input masks must be approved, one component and without true holes.
    Do not falsely fill a real hole to meet that constraint: review the object
    or keep it out of this polygon-only augmentation pool.

    This export is synthetic only; synthetic validation does not establish
    accuracy on real piled beans. Add separately labeled real-pile validation
    if permitted by the competition. Visible ownership is used for overlap.
    """
    if size < 128 or size > 2048:
        raise ValueError("size must be between 128 and 2048")
    if n_train < 1 or n_val < 1:
        raise ValueError("n_train and n_val must both be positive")
    if not 0 <= single_class_probability <= 1 or not 0 < min_visible_fraction <= 1:
        raise ValueError("Invalid probability or visible-area fraction")
    if not 0 < long_side_range[0] <= long_side_range[1] < 500:
        raise ValueError("Invalid long_side_range (pixels at a 640 canvas)")
    sources, cutouts = _validate(catalog, source_records)
    dest = Path(output_dir).resolve()
    if dest.exists() and any(dest.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output is not empty: {dest}; use a fresh folder or overwrite=True")
        # Delete generated outputs only. Never remove unrelated workspace files.
        marker = dest/"augmentation_manifest.json"
        if not marker.is_file() or json.loads(marker.read_text()).get("generator") != "bean_augment":
            raise ValueError("Refusing to overwrite a folder without an augmentation manifest")
        for directory in ("images", "labels", "masks", "metadata"):
            if (dest/directory).exists():
                shutil.rmtree(dest/directory)
        for filename in ("real_sources.json", "validation_report.json", "data_runtime.yaml"):
            (dest/filename).unlink(missing_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"augmentation_manifest.json").write_text(
        json.dumps({"generator": "bean_augment", "status": "building", "seed": int(seed)}),
        encoding="utf-8")
    counts = {}
    for split, number in (("train", int(n_train)), ("val", int(n_val))):
        for kind in ("images", "labels", "masks", "metadata"):
            (dest/kind/split).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0 if split == "train" else 1]))
        backgrounds = [rec for rec in sources.values() if rec["split"] == split]
        class_counts = {name: 0 for name in CLASSES}
        iterator = range(number)
        if progress:
            try:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, desc=f"Copy-paste {split}")
            except ImportError:
                pass
        for index in iterator:
            rgb, mask, yolo, meta = _scene(cutouts[split], backgrounds, rng, size,
                                          single_class_probability, long_side_range,
                                          shadows, min_visible_fraction)
            stem = f"synthetic_{split}_{index:05d}"
            Image.fromarray(rgb).save(dest/"images"/split/f"{stem}.jpg", quality=95, subsampling=0)
            Image.fromarray(mask).save(dest/"masks"/split/f"{stem}.png")
            (dest/"labels"/split/f"{stem}.txt").write_text("\n".join(yolo)+"\n", encoding="utf-8")
            meta.update(image_name=f"{stem}.jpg", split=split, seed=int(seed),
                        mask_convention="visible_pixels", image_size=[size, size])
            (dest/"metadata"/split/f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            for obj in meta["objects"]:
                class_counts[obj["class"]] += 1
        counts[split] = {"images": number, "objects_per_class": class_counts}
    manifest = {
        "generator": "bean_augment", "status": "ready",
        "seed": int(seed), "size": size, "synthetic_only": True,
        "classes": CLASSES, "counts": counts, "mask_convention": "visible_pixels",
        "single_class_probability": single_class_probability,
        "long_side_range_at_640": list(long_side_range), "shadows_in_image_only": bool(shadows),
        "sources_by_split": {split: sorted(rec["id"] for rec in sources.values() if rec["split"] == split)
                             for split in ("train", "val")},
        "cutouts_by_split": {split: sorted(str(rec["id"]) for rec in records)
                             for split, records in cutouts.items()},
    }
    (dest/"augmentation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_text = "path: .\ntrain: images/train\nval: images/val\nnames:\n" + "".join(
        f"  {index}: {name}\n" for index, name in enumerate(CLASSES))
    (dest/"data.yaml").write_text(yaml_text, encoding="utf-8")
    (dest/"README.md").write_text(
        "# Coffee-bean copy-paste dataset\n\n"
        "Synthetic images only. Source photos and cutouts are isolated by split.\n"
        "Validation is synthetic and does not establish accuracy on real piles; "
        "rearranged photographs may still contain the same physical beans.\n"
        "Set group_id for known repeated beans and follow competition data rules.\n\n"
        "Masks are uint16 PNGs, background 0 and visible instance IDs 1..N. "
        "Shadows are image appearance only. Every exported polygon exactly "
        "rasterizes to its instance mask; placements creating holes or disconnected "
        "visible components are rejected. No hidden mask pieces are dropped.\n\n"
        "data.yaml is portable. Before Ultralytics training call "
        "runtime_data_yaml(dataset_dir) for an absolute local dataset root.\n",
        encoding="utf-8")
    return {"output_dir": str(dest), "data_yaml": str(dest/"data.yaml"), "counts": counts}


def runtime_data_yaml(dataset_dir):
    """Write an absolute-root YAML for the current machine/Colab session."""
    root = Path(dataset_dir).resolve()
    text = "path: " + json.dumps(str(root)) + "\ntrain: images/train\nval: images/val\nnames:\n"
    text += "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    path = root/"data_runtime.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def validate_dataset(dataset_dir):
    """Check every exported image/label/mask pair, including exact polygons.

    Instance rows are in ascending PNG instance-ID order in these exports.
    This checks format/geometry integrity, not real-world model accuracy.
    """
    root = Path(dataset_dir)
    summary = {}
    for split in ("train", "val"):
        images = sorted(path for path in (root/"images"/split).iterdir()
                        if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
        stems = [path.stem for path in images]
        if len(stems) != len(set(stems)) or not stems:
            raise ValueError(f"Duplicate/empty image stems in {split}")
        expected = set(stems)
        for kind, suffix in (("labels", ".txt"), ("masks", ".png")):
            found = {path.stem for path in (root/kind/split).glob("*"+suffix)}
            if found != expected:
                raise ValueError(f"{split}: {kind} and images have different stems")
        counts = {name: 0 for name in CLASSES}
        for image in images:
            with Image.open(image) as opened:
                width, height = opened.size
            mask = np.array(Image.open(root/"masks"/split/f"{image.stem}.png"))
            if mask.ndim != 2 or mask.shape != (height, width) or not np.issubdtype(mask.dtype, np.integer):
                raise ValueError(f"Mask shape/dtype invalid: {image.stem}")
            ids = np.unique(mask)
            ids = ids[ids != 0]
            if not np.array_equal(ids, np.arange(1, len(ids)+1)):
                raise ValueError(f"Non-contiguous instance IDs: {image.stem}")
            rows = [row for row in (root/"labels"/split/f"{image.stem}.txt").read_text().splitlines()
                    if row.strip()]
            if len(rows) != len(ids):
                raise ValueError(f"Instance/label count mismatch: {image.stem}")
            for oid, row in zip(ids, rows):
                values = row.split()
                class_id = int(values[0])
                if not 0 <= class_id < len(CLASSES) or len(values) < 7 or (len(values)-1) % 2:
                    raise ValueError(f"Invalid YOLO polygon row: {image.stem}")
                xy = np.array(values[1:], np.float64).reshape(-1, 2)
                if not np.isfinite(xy).all() or xy.min() < 0 or xy.max() > 1:
                    raise ValueError(f"Invalid normalized polygon coordinates: {image.stem}")
                xy = np.rint(xy*np.array([width, height])).astype(np.int32)
                if (xy[:, 0] >= width).any() or (xy[:, 1] >= height).any():
                    raise ValueError(f"Polygon extends beyond image: {image.stem}")
                polygon_mask = np.zeros(mask.shape, np.uint8)
                cv2.fillPoly(polygon_mask, [xy], 1)
                actual = mask == oid
                mask_polygon(actual)  # Also rejects disconnected pieces / holes.
                if not np.array_equal(polygon_mask.astype(bool), actual):
                    raise ValueError(f"YOLO polygon does not equal PNG instance {oid}: {image.stem}")
                counts[CLASSES[class_id]] += 1
        summary[split] = {"images": len(images), "objects_per_class": counts}
    return {"passed": True, "check": "all image-label-mask pairs; exact pixel polygon round trip",
            "counts": summary}


def register_real_sources(dataset_dir):
    """Record bean_core.export_reviewed_sources output and validate all pairs."""
    root = Path(dataset_dir).resolve()
    manifest_path = root/"augmentation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("generator") != "bean_augment":
        raise ValueError("Not a bean_augment dataset")
    records = json.loads((root/"real_sources.json").read_text(encoding="utf-8"))
    real_counts = {split: {"images": 0, "objects_per_class": {name: 0 for name in CLASSES}}
                   for split in ("train", "val")}
    known_sources = {sid: split for split, ids in manifest["sources_by_split"].items() for sid in ids}
    seen = set()
    for record in records:
        sid, split = str(record["source_id"]), str(record["split"])
        if sid in seen or known_sources.get(sid) != split:
            raise ValueError(f"Duplicate/unknown/wrong-split real source: {sid}")
        seen.add(sid)
        if not (root/"images"/split/f"{sid}.jpg").is_file():
            raise FileNotFoundError(f"Missing exported real image: {sid}")
        real_counts[split]["images"] += 1
        for obj in record["objects"]:
            if obj["class"] not in CLASSES:
                raise ValueError(f"Invalid real-source class: {obj['class']}")
            real_counts[split]["objects_per_class"][obj["class"]] += 1
    if seen != set(known_sources):
        raise ValueError("Real-source export is incomplete")
    report = validate_dataset(root)
    for split in ("train", "val"):
        synthetic = manifest["counts"][split]
        expected_counts = {
            "images": synthetic["images"]+real_counts[split]["images"],
            "objects_per_class": {
                name: synthetic["objects_per_class"][name]+real_counts[split]["objects_per_class"][name]
                for name in CLASSES},
        }
        if report["counts"][split] != expected_counts:
            raise ValueError(f"Exported {split} class/count totals differ from provenance metadata")
    manifest.update(synthetic_only=False, real_counts=real_counts,
                    total_counts=report["counts"], real_source_index="real_sources.json",
                    validation_report="validation_report.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (root/"validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    readme = root/"README.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace("Synthetic images only.", "Reviewed real source images plus synthetic copy-paste images.")
    if "real_sources.json" not in text:
        text += ("\nReal-image provenance is in real_sources.json (source ID, split, original "
                 "size, ROI offset and objects). Synthetic per-image provenance is in metadata/. "
                 "validation_report.json checks every image/label/mask pair exactly.\n")
    readme.write_text(text, encoding="utf-8")
    return report


def preview_dataset(dataset_dir, split="train", limit=6, pattern="synthetic_*.jpg"):
    """Return a PIL grid of image/mask overlays for notebook display."""
    root = Path(dataset_dir)
    files = sorted((root/"images"/split).glob(pattern))[:limit]
    if not files:
        raise FileNotFoundError(f"No generated images for {split}")
    tiles = []
    palette_rng = np.random.default_rng(7)
    colors = palette_rng.integers(40, 240, size=(65536, 3), dtype=np.uint8)
    for path in files:
        image = _rgb(path)
        mask = np.array(Image.open(root/"masks"/split/f"{path.stem}.png"))
        overlay = image.copy()
        fg = mask != 0
        overlay[fg] = (.6*image[fg]+.4*colors[mask[fg]]).astype(np.uint8)
        tiles.append(Image.fromarray(overlay).resize((320, 320)))
    cols = min(3, len(tiles))
    result = Image.new("RGB", (cols*320, int(np.ceil(len(tiles)/cols))*320), "white")
    for index, tile in enumerate(tiles):
        result.paste(tile, ((index % cols)*320, (index//cols)*320))
    return result
