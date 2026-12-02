#!/usr/bin/env python3
"""S ClassBoost training / NCNN FP16 export and submission bundling.

Training helpers are the unmodified cells 1-18 payload of the supplied Colab.
No regularization experiments or final-refit stages are included.
Run `python train.py --help`; importing this module never starts training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
ULTRALYTICS_VERSION = "8.4.215"
DEFAULT_CONFIG = HERE / "configs/classboost.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    """State paths must refer to local project files, never external paths."""
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Unsafe project path: " + str(relative))
    result = (Path(root) / value).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("Project path escapes its root")
    return result


def verify_sources():
    for name, expected in read_json(HERE / "SOURCE_FILES_SHA256.json").items():
        path = inside(HERE, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Training helper differs from supplied Colab: " + name)


def validate_config(config):
    if config["inference"] != {"imgsz": 640, "conf": 0.35, "roi": "auto", "max_det": 500}:
        raise ValueError("This reproduction fixes inference to 640 / conf=0.35 / ROI auto")
    d = config["dataset"]
    if any(type(d[k]) is not int or d[k] < 0 for k in ("extra_synthetic", "real_augments", "hard_bonus")):
        raise ValueError("Augmentation counts must be nonnegative integers")
    if not 0 <= d["hard_probability"] <= 1:
        raise ValueError("hard_probability must be between 0 and 1")
    t = config["training"]
    if t["epochs"] < 1 or t["batch"] < 1 or t["patience"] < 1 or t["lr0"] <= 0:
        raise ValueError("Invalid training settings")
    if type(t["second_trial"]) is not bool:
        raise ValueError("second_trial must be a boolean")
    if any(config["guards"][k] < 0 for k in ("max_old_drop_pp", "max_geometry_drop_pp")):
        raise ValueError("Validation guards must be nonnegative")


def get_boost():
    verify_sources()
    import ultralytics
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError("Use ultralytics==" + ULTRALYTICS_VERSION + " as in the original training run")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from coffee_classboost import core
    return core


def runtime_paths(args):
    root, drive = Path(args.root).resolve(), Path(args.drive).resolve()
    if root == drive or root.is_relative_to(drive) or drive.is_relative_to(root):
        raise ValueError("--root and --drive must be separate folders")
    if root.name != drive.name:
        raise ValueError("--root and --drive must have the same project folder name")
    return root, drive


def initialize(args, boost):
    root, drive = runtime_paths(args)
    config = read_json(args.config)
    validate_config(config)
    # Refuse to overwrite a synced project when Colab's ephemeral disk is empty.
    if args.restore:
        boost.restore(root, drive, args.restore_zip)
    elif not (root / "state.json").exists() and (drive / "state.json").exists():
        raise FileExistsError("Project exists on Drive; use --restore or a new project name")
    settings = {"version": 1, "conf": 0.35, "imgsz": 640,
                "ultralytics": ULTRALYTICS_VERSION,
                "helper_sha": read_json(HERE / "source_provenance.json")["original_payload_sha256"]}
    boost.init(root, drive, settings)
    for rel in read_json(HERE / "SOURCE_FILES_SHA256.json"):
        source, target = HERE / rel, root / "tools" / rel
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError("Restored tools differ: " + rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
    recipe = root / "submission_train_config.json"
    if recipe.exists() and read_json(recipe) != config:
        raise ValueError("Recipe changed; use a new project name")
    write_json(recipe, config)
    boost.sync_file(root, drive, recipe)
    return root, drive, config


def prepare(args):
    boost = get_boost()
    root, drive, config = initialize(args, boost)
    source = boost.import_source(root, drive, args.source_mode, args.source_runtime,
                                archive_path=args.source_zip, source_drive=args.source_drive)
    print(json.dumps(source, ensure_ascii=False, indent=2))
    boost.import_extra(root, drive, args.extra_train_zip)
    for scope in ("new_val", "old_val"):
        boost.evaluate(root, drive, "baseline", root / "models/baseline.pt", scope)
    boost.mine_train(root, drive)
    print(json.dumps(boost.prepare(root, drive, config["dataset"]), ensure_ascii=False, indent=2))
    pointer = drive / "prepared_latest.json"
    previous = read_json(pointer) if pointer.is_file() else {}
    if previous.get("dataset_sha") != boost.load(root)["dataset_sha"] or not Path(previous.get("path", "")).is_file():
        print(boost.backup(root, drive, "prepared"))


def train(args):
    boost = get_boost()
    root, drive, config = initialize(args, boost)
    if not boost.load(root).get("prepared"):
        raise ValueError("Run prepare first, or use --restore with a prepared full backup")
    t = config["training"]
    trials = [("trial_a", 0.50)] + ([("trial_b", 0.75)] if t["second_trial"] else [])
    for tag, cls_gain in trials:
        print("Training", tag, "cls=", cls_gain, flush=True)
        settings = {k: t[k] for k in ("epochs", "batch", "patience", "lr0")}
        settings["cls"] = cls_gain
        print(boost.train_trial(root, drive, tag, settings, resume=args.resume))


def evaluate(args):
    boost = get_boost()
    root, drive, config = initialize(args, boost)
    print(boost.evaluate_candidates(root, drive).to_string(index=False))
    print(json.dumps(boost.select(root, drive, **config["guards"]), ensure_ascii=False, indent=2))


def export(args):
    boost = get_boost()
    root, drive, config = initialize(args, boost)
    print(boost.export_fp16(root, drive))
    gate, table = boost.evaluate_exports(root, drive, **config["guards"])
    print(table.to_string(index=False))
    print(gate)
    if not args.skip_native_map:
        print(boost.native_map(root, drive).to_string(index=False))
    print(boost.backup(root, drive, "full_project"))


def validate_existing(project, expected_chosen=None):
    """Read a synchronized ClassBoost project without importing ML libraries."""
    project = Path(project).resolve()
    state = read_json(project / "state.json")
    config = read_json(project / "config.json")
    if config.get("version") != 1 or config.get("conf") != 0.35 or config.get("imgsz") != 640:
        raise ValueError("Expected original ClassBoost v1 project at conf=0.35, imgsz=640")
    selection = state.get("selection", {})
    chosen = selection.get("chosen")
    if chosen not in {"baseline", "trial_a_best", "trial_a_last", "trial_b_best", "trial_b_last"}:
        raise ValueError("Expected pre-regularization ClassBoost selection, not regularization/final-refit")
    if expected_chosen and chosen != expected_chosen:
        raise ValueError(f"Expected {expected_chosen}, found {chosen}; check the project path")
    variant = state.get("deployment_choice")
    gate = state.get("export_gate", {})
    if variant not in {"selected", "baseline"} or gate.get("deploy_variant") != variant:
        raise ValueError("Run FP16 export validation before bundling")
    if variant == "selected" and not gate.get("selected_passed"):
        raise ValueError("Selected FP16 did not pass the saved deployment gate")
    baseline = project / "models/baseline.pt"
    selected = project / "models/selected.pt"
    if sha256(baseline) != state.get("baseline_sha"):
        raise ValueError("Baseline PT checksum does not match saved state")
    if sha256(selected) != selection.get("selected_sha"):
        raise ValueError("Selected PT checksum does not match saved selection")
    checkpoint = selected if variant == "selected" else baseline
    model = inside(project, state["exports"][variant])
    recipe = read_json(model.parent / "recipe.json")
    if recipe != {"pt_sha256": sha256(checkpoint), "imgsz": 640, "quantize": 16}:
        raise ValueError("NCNN export recipe does not match the deployment PT")
    for suffix in (".param", ".bin"):
        if not any(p.is_file() and p.stat().st_size for p in model.glob("*" + suffix)):
            raise FileNotFoundError("Missing NCNN model " + suffix)
    # If both synced reports exist, confirm they refer to these export bytes.
    members = sorted(p for p in model.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    digest = hashlib.sha256(json.dumps([(str(p.relative_to(model)), sha256(p)) for p in members]).encode()).hexdigest()
    for scope in ("new_val", "old_val"):
        report = project / "reports" / ("export_" + variant) / scope / "evaluation.json"
        if report.is_file() and read_json(report).get("signature", {}).get("model_sha") != digest:
            raise ValueError("NCNN files differ from saved validation: " + scope)
    return state, checkpoint, model


def bundle_existing(args):
    """Package existing weights as-is. No training, export or Drive mutation."""
    verify_sources()
    project, output = Path(args.project).resolve(), Path(args.output).resolve()
    state, checkpoint, model = validate_existing(project, args.expected_chosen)
    if output == project or output.is_relative_to(project):
        raise ValueError("Use an --output outside the existing source project")
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    name = "coffee_s_classboost_fp16_submission_" + stamp
    archive = output / (name + ".zip")
    with tempfile.TemporaryDirectory(prefix="classboost_bundle_") as work:
        dest = Path(work) / name
        dest.mkdir()
        for filename in ("train.py", "requirements.txt", "requirements-train.txt", "README.md",
                         "SOURCE_FILES_SHA256.json", "source_provenance.json", "LICENSE", "NOTICE.md"):
            shutil.copy2(HERE / filename, dest / filename)
        for folder in ("coffee_classboost", "pi", "configs", "docs", "results", "notebooks"):
            shutil.copytree(HERE / folder, dest / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Deploy class spelling must match the seven lowercase count keys.
        infer = (HERE / "pi/infer.py").read_text(encoding="utf-8")
        old = "('Parchment' if str(names[int(classes[index])]).lower() == 'parchment' else str(names[int(classes[index])]).lower())"
        if old not in infer:
            raise ValueError("Unexpected original infer.py class serializer")
        (dest / "infer.py").write_text(infer.replace(old, "str(names[int(classes[index])]).lower()").replace("Raspberry Pi 4", "Raspberry Pi 5"), encoding="utf-8")
        shutil.copy2(HERE / "pi/benchmark_pi.py", dest / "benchmark_pi.py")
        weights = dest / "weights"
        weights.mkdir()
        shutil.copy2(checkpoint, weights / "best.pt")
        shutil.copytree(model, weights / "best_ncnn_model", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        write_json(weights / "inference_config.json", read_json(DEFAULT_CONFIG)["inference"])
        if sha256(weights / "best.pt") != sha256(checkpoint):
            raise IOError("Checkpoint copy failed checksum validation")
        for src in sorted(model.rglob("*")):
            if src.is_file() and "__pycache__" not in src.parts and src.suffix != ".pyc":
                if sha256(src) != sha256(weights / "best_ncnn_model" / src.relative_to(model)):
                    raise IOError("NCNN copy failed checksum validation")
        for filename in ("state.json", "config.json", "selection.json", "submission_train_config.json",
                         "dataset_summary.json", "train_focus.json"):
            if (project / filename).is_file():
                target = dest / "training_records" / filename
                target.parent.mkdir(exist_ok=True)
                shutil.copy2(project / filename, target)
        reports = project / "reports"
        if reports.is_dir():
            for source in sorted(reports.rglob("*")):
                if source.is_file() and source.suffix in {".csv", ".json", ".yaml"}:
                    target = dest / "training_records/reports" / source.relative_to(reports)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        provenance = {"model": "S ClassBoost NCNN FP16 before regularization / final-refit",
                      "target": "Raspberry Pi 5", "deployment_variant": state["deployment_choice"],
                      "chosen_checkpoint": state["selection"]["chosen"],
                      "pt_sha256": sha256(checkpoint), "ncnn_recipe": read_json(model.parent / "recipe.json"),
                      "source_project": str(project), "retrained_during_packaging": False,
                      "exported_during_packaging": False, "selection": state["selection"],
                      "export_gate": state["export_gate"],
                      "output_adjustment": "Top-level infer.py serializes all seven class names in lowercase; weights unchanged.",
                      "limitations": "No train dataset included; no client.py / HTTP / MQTT implementation; Pi 5 latency not measured here."}
        write_json(dest / "provenance.json", provenance)
        write_json(dest / "checksums.json", {str(p.relative_to(dest)): sha256(p)
                   for p in sorted(dest.rglob("*")) if p.is_file()})
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for path in sorted(dest.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(Path(work)))
    result = {"path": str(archive), "sha256": sha256(archive), "bytes": archive.stat().st_size,
              "chosen": state["selection"]["chosen"], "deployment_variant": state["deployment_choice"]}
    write_json(output / "latest_submission.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "prepare", "train", "evaluate", "export", "all", "bundle-existing"])
    parser.add_argument("--root", default="./work/classboost_s_submission_v1")
    parser.add_argument("--drive", default="./saved/classboost_s_submission_v1")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--source-mode", choices=["drive_zip", "existing_runtime"], default="drive_zip")
    parser.add_argument("--source-runtime", default="/content/coffee_day3_focus/day3_s_focus_v1")
    parser.add_argument("--source-drive", default="/content/drive/MyDrive/dataset day3/Day3_Finetune/day3_s_focus_v1")
    parser.add_argument("--source-zip", default="")
    parser.add_argument("--extra-train-zip", default="")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--restore-zip", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-native-map", action="store_true")
    parser.add_argument("--project", help="Existing ClassBoost runtime or synchronized Drive project (bundle-existing)")
    parser.add_argument("--expected-chosen", default=None)
    parser.add_argument("--output", default="./submission_exports")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            verify_sources()
            validate_config(read_json(args.config))
            print(json.dumps(read_json(args.config), ensure_ascii=False, indent=2))
            print("Source checksums OK. Training/export not started.")
        elif args.command == "bundle-existing":
            if not args.project:
                parser.error("bundle-existing requires --project")
            bundle_existing(args)
        elif args.command == "all":
            prepare(args)
            train(args)
            evaluate(args)
            export(args)
            args.project = args.root
            bundle_existing(args)
        else:
            {"prepare": prepare, "train": train, "evaluate": evaluate, "export": export}[args.command](args)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, KeyError, ImportError) as error:
        print("ERROR:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
