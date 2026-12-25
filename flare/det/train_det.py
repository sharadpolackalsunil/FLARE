"""Train and evaluate FLARE-Det (AGENT.md Phase 2, Suite 2).

    # Synthetic SBI multi-face scenes from the S-MSDT store (no extra labels needed)
    python -m flare.det.train_det --data sbi_scenes --index data/splits/index.csv --store data/store \
        --size 416 --epochs 30 --seed 42 --out runs/flare_det_sbi \
        --eval-index data/splits/celebdf_test.csv --eval-store data/store_celebdf   # zero-shot AUC after training

    # OpenForensics (COCO-format annotations), every face classified real/fake
    python -m flare.det.train_det --data openforensics --train-ann Train_poly.json --train-images Train \
        --val-ann Val_poly.json --val-images Val --classes real_fake --size 416 --epochs 30 --seed 42

The checkpoint with the best validation mAP@50:95 is kept; validation never uses the
test split. With --eval-index/--eval-store, best.pt is then scored zero-shot on that face
store (video AUC, see flare.det.eval_det) and saved to zero_shot.json. Use flare.export.to_onnx.export_det_to_onnx on the saved model for edge runs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from flare.det.datasets import CLASS_SETS, OpenForensicsDataset, SBISceneDataset, collate
from flare.det.losses import DetLoss, LossWeights
from flare.det.metrics import SegmentationMeter, detection_map
from flare.det.postprocess import decode, seg_probs
from flare.models.backbone import FLAREBackboneConfig
from flare.models.flare_det import FLAREDet, FLAREDetConfig, count_params
from flare.utils import seed_everything


_METRIC_LABELS = (("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"), ("mask_iou", "mask IoU"),
                  ("boundary_f1", "boundary F1"))


def format_epoch(rec: dict, epochs: int, *, lr: float, is_best: bool) -> str:
    """Three aligned lines per epoch: header, training losses, validation metrics."""
    head = f"Epoch {rec['epoch'] + 1:>3}/{epochs}  {rec['time_s']:>6.1f}s  lr {lr:.2e}"
    if is_best:
        head += "   <- best (saved best.pt)"
    losses = " | ".join(f"{k[5:]} {v:.4f}" for k, v in rec.items() if k.startswith("loss_"))
    mets = [f"{label} {rec[k]:.4f}" for k, label in _METRIC_LABELS if k in rec and np.isfinite(rec[k])]
    mets += [f"{k} {v:.4f}" for k, v in rec.items() if k.startswith("AP50_class") and len(
        [c for c in rec if c.startswith("AP50_class")]) > 1]
    return f"{head}\n  train  {losses}\n  val    {' | '.join(mets)}"


@torch.no_grad()
def evaluate(model: FLAREDet, loader: DataLoader, device: torch.device, reg_max: int, image_hw: tuple[int, int],
             conf_thr: float = 0.01) -> dict[str, float]:
    model.eval()
    preds, gts, seg = [], [], None
    for x, targets in loader:
        out = model(x.to(device, non_blocking=True))
        for d, t in zip(decode(out, reg_max, image_hw, conf_thr=conf_thr), targets):
            preds.append({"boxes": d.boxes.cpu().numpy(), "scores": d.scores.cpu().numpy(),
                          "labels": d.labels.cpu().numpy()})
            gts.append({"boxes": t["boxes"].numpy(), "labels": t["labels"].numpy()})
        probs = seg_probs(out, image_hw)
        if "mask" in probs:
            seg = seg or SegmentationMeter()
            for p, t in zip(probs["mask"], targets):
                seg.update(p, t["mask"].numpy())
    res = detection_map(preds, gts)
    if seg is not None:
        res.update(seg.compute())
    return res


def build_data(a, classes):
    if a.data == "sbi_scenes":
        scene_kw = dict(size=a.size, classes=classes, methods=a.methods, max_faces=a.max_faces,
                        face_scale=tuple(a.face_scale), sbi_recipe=a.sbi_recipe)
        tr = SBISceneDataset(a.index, a.store, "train", length=a.scenes_per_epoch, train=True, seed=a.seed,
                             p_pair=a.p_pair, **scene_kw)
        # validation scenes use the same recipe and faces but no pairing, so scores stay comparable
        va = SBISceneDataset(a.index, a.store, "val", length=a.val_scenes, train=False, seed=a.seed + 1,
                             **scene_kw)
    else:
        tr = OpenForensicsDataset(a.train_ann, a.train_images, size=a.size, classes=classes, train=True, seed=a.seed)
        va = OpenForensicsDataset(a.val_ann, a.val_images, size=a.size, classes=classes, train=False)
    return tr, va


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=["sbi_scenes", "openforensics"], required=True)
    p.add_argument("--index"), p.add_argument("--store"), p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--scenes-per-epoch", type=int, default=2000)
    p.add_argument("--val-scenes", type=int, default=300)
    p.add_argument("--sbi-recipe", choices=["simple", "full"], default="full",
                   help="fake generator: full = paper recipe (source-or-target colour/frequency, deformed mask)")
    p.add_argument("--face-scale", type=float, nargs=2, default=[0.25, 0.6],
                   help="pasted face size as a fraction of --size (first baseline used 0.15 0.4)")
    p.add_argument("--max-faces", type=int, default=3)
    p.add_argument("--p-pair", type=float, default=0.3,
                   help="probability that a scene shows one face both real and self-blended")
    p.add_argument("--train-ann"), p.add_argument("--train-images")
    p.add_argument("--val-ann"), p.add_argument("--val-images")
    p.add_argument("--classes", choices=list(CLASS_SETS), default="fake")
    p.add_argument("--size", type=int, default=416, help="input size (416 = Jetson Nano budget)")
    p.add_argument("--widths", type=int, nargs=4, default=[32, 64, 128, 256])
    p.add_argument("--depths", type=int, nargs=4, default=[2, 2, 4, 2])
    p.add_argument("--stem", choices=["plain", "rgb_srm", "forensic"], default="forensic")
    p.add_argument("--gate-type", default="hp_energy")
    p.add_argument("--gate-placement", default="stage_end", choices=["all", "stage_end", "p2_p3"])
    p.add_argument("--no-trace-shortcut", action="store_true")
    p.add_argument("--no-boundary-head", action="store_true")
    p.add_argument("--gate-aux", type=float, default=0.0, help="weight of the auxiliary gate-mask loss (0 = off)")
    p.add_argument("--obj-loss", choices=["varifocal", "focal"], default="varifocal")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--json-log", action="store_true", help="print one raw JSON line per epoch instead of the table")
    p.add_argument("--eval-index", type=str, default=None,
                   help="after training, zero-shot AUC of best.pt on this face store index (e.g. celebdf_test.csv)")
    p.add_argument("--eval-store", type=str, default=None)
    p.add_argument("--eval-face-frac", type=float, nargs="+", default=[0.3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("runs/flare_det"))
    p.add_argument("--max-steps", type=int, default=None, help="debug: stop after this many steps")
    a = p.parse_args(argv)
    # Fail now rather than after hours of training.
    need = ("index", "store") if a.data == "sbi_scenes" else ("train_ann", "train_images", "val_ann", "val_images")
    if bool(a.eval_index) != bool(a.eval_store):
        p.error("--eval-index and --eval-store must be given together")
    for name in need + (("eval_index", "eval_store") if a.eval_index else ()):
        flag, value = "--" + name.replace("_", "-"), getattr(a, name)
        if not value:
            p.error(f"--data {a.data} needs {flag}")
        if not Path(value).exists():
            p.error(f"{flag}: {value} does not exist")

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = CLASS_SETS[a.classes]
    n_types = len(classes) if len(classes) > 1 else 0
    cfg = FLAREDetConfig(
        backbone=FLAREBackboneConfig(widths=tuple(a.widths), depths=tuple(a.depths), stem_type=a.stem,
                                     gate_type=a.gate_type, gate_placement=a.gate_placement, input_size=(a.size, a.size)),
        n_types=n_types, trace_shortcut=not a.no_trace_shortcut, boundary_head=not a.no_boundary_head,
        return_gate_attention=a.gate_aux > 0)
    model = FLAREDet(cfg).to(device)
    crit = DetLoss(reg_max=cfg.reg_max, n_types=n_types, weights=LossWeights(gate=a.gate_aux), obj_loss=a.obj_loss)

    tr, va = build_data(a, classes)
    gen = torch.Generator().manual_seed(a.seed)
    loader_kw = dict(num_workers=a.num_workers, collate_fn=collate, pin_memory=device.type == "cuda",
                     persistent_workers=a.num_workers > 0)
    tl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, generator=gen, drop_last=True, **loader_kw)
    if len(tl) == 0:
        raise ValueError(f"{len(tr)} training images do not fill one batch of {a.batch_size}")
    vl = DataLoader(va, batch_size=a.batch_size, shuffle=False, **loader_kw)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = max(1, a.epochs * len(tl))
    warm = int(a.warmup_epochs * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda")

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"FLARE-Det {count_params(model):,} params | train {len(tr)} | val {len(va)} | classes {classes} | "
          f"{a.epochs} epochs | size {a.size} | device {device}", flush=True)
    best, history, step, best_rec = -1.0, [], 0, None
    for epoch in range(a.epochs):
        model.train()
        t0, running, n_steps = time.time(), {}, 0
        for x, targets in tl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=a.amp and device.type == "cuda"):
                out = model(x)
            loss, parts = crit(out, targets, (a.size, a.size))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n_steps += 1
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + v
            if a.max_steps and step >= a.max_steps:
                break
        metrics = evaluate(model, vl, device, cfg.reg_max, (a.size, a.size))
        rec = {"epoch": epoch, "time_s": round(time.time() - t0, 1),
               **{f"loss_{k}": v / max(1, n_steps) for k, v in running.items()},
               **metrics}
        history.append(rec)
        score = metrics.get("mAP50_95", float("nan"))
        is_best = bool(np.isfinite(score) and score > best)
        if a.json_log:
            print(json.dumps(rec), flush=True)
        else:
            print(format_epoch(rec, a.epochs, lr=sched.get_last_lr()[0], is_best=is_best), flush=True)
        if is_best:
            best = score
            best_rec = rec
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch, "metrics": metrics,
                        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}},
                       a.out / "best.pt")
        if a.max_steps and step >= a.max_steps:
            break
    (a.out / "history.json").write_text(json.dumps(history, indent=2))
    if best_rec is not None and not a.json_log:
        mets = " | ".join(f"{label} {best_rec[k]:.4f}" for k, label in _METRIC_LABELS
                          if k in best_rec and np.isfinite(best_rec[k]))
        print(f"\nBest epoch {best_rec['epoch'] + 1}/{a.epochs}: {mets}\n"
              f"Saved {a.out / 'best.pt'} and {a.out / 'history.json'}", flush=True)
    result = {"best_mAP50_95": best, "history": history}
    if a.eval_index and a.eval_store and (a.out / "best.pt").exists():
        from flare.det.eval_det import main as eval_main
        result["zero_shot"] = eval_main([
            "--ckpt", str(a.out / "best.pt"), "--index", a.eval_index, "--store", a.eval_store,
            "--size", str(a.size), "--face-frac", *map(str, a.eval_face_frac),
            "--num-workers", str(a.num_workers), "--output-json", str(a.out / "zero_shot.json"),
        ])
    return result


if __name__ == "__main__":
    main()
