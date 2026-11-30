"""Entraînement supervisé, évaluation et extraction de cartes YOLOv8n."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

from .data import CSS, HARD, NAMES, SEED

SIZE = 416
FEATURE_LAYERS = (4, 6, 9)


def setup_runtime(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(directory))
    os.environ.setdefault("MPLCONFIGDIR", str(directory / "matplotlib"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLBACKEND", "Agg")


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load(weights: Path, stage: str | None = None):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Poids absents : {weights}")
    model = YOLO(str(weights), task="detect")
    if stage and tuple(model.names.values()) != NAMES[stage]:
        raise ValueError(f"Classes inattendues pour {stage} : {model.names}")
    return model


def train(stage: str, data: Path, initial: Path, run: Path, epochs: int, batch: int,
          device: str, threads: int, freeze: int, plots: bool) -> None:
    import torch

    torch.set_num_threads(threads)
    if run.exists():
        raise FileExistsError(f"Le dossier d'expérience existe : {run}")
    model = load(initial)
    transfer_classes = stage == CSS and tuple(model.names.values()) == NAMES[HARD]
    if transfer_classes:
        classifier = model.model.model[-1].cv3

        @torch.no_grad()
        def transfer_head(trainer):
            networks = [trainer.model]
            if trainer.ema:
                networks.append(trainer.ema.ema)
            for network in networks:
                for source_branch, target_branch in zip(classifier, network.model[-1].cv3):
                    source_layer, target_layer = source_branch[-1], target_branch[-1]
                    for old, new in ((0, 0), (1, 2)):
                        target_layer.weight[new].copy_(source_layer.weight[old])
                        target_layer.bias[new].copy_(source_layer.bias[old])

        model.add_callback("on_pretrain_routine_end", transfer_head)
    model.train(
        data=str(data.resolve()), imgsz=SIZE, rect=False, epochs=epochs, batch=batch,
        device=device, workers=0, seed=SEED, deterministic=True, amp=False,
        project=str(run.parent.resolve()), name=run.name, exist_ok=False,
        freeze=freeze or None, optimizer="AdamW", lr0=0.002 if stage == HARD else 0.0015,
        warmup_epochs=1.0 if epochs > 4 else 0.0, nbs=batch,
        mosaic=0.2 if epochs > 4 else 0.0, close_mosaic=3,
        patience=12, plots=plots, cache=False,
    )
    training_log = run / "results.csv"
    checkpoint = run / "weights" / "best.pt"
    if not training_log.is_file() or not checkpoint.is_file():
        raise RuntimeError("L'entraînement n'a pas produit de journal et de poids.")
    write_json(run / "provenance.json", {
        "stage": stage, "classes": NAMES[stage], "initialisation": str(initial),
        "donnees": str(data), "epochs_demandees": epochs, "imgsz": SIZE, "seed": SEED,
        "device": device, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)
        if device != "cpu" and torch.cuda.is_available() else None, "couches_gelees": freeze,
        "transfert_explicite_classifieur_casque_personne": transfer_classes,
    })


def evaluate(stage: str, weights: Path, data: Path, destination: Path, batch: int,
             threads: int, split: str, plots: bool) -> None:
    import torch
    import ultralytics

    torch.set_num_threads(threads)
    model = load(weights, stage)
    metrics = model.val(data=str(data.resolve()), split=split, device="cpu", imgsz=SIZE,
                        batch=batch, workers=0, half=False, plots=plots,
                        project=str(destination.parent.resolve()), name=destination.name,
                        exist_ok=True, verbose=True)
    box = metrics.box
    class_rows = {}
    for row, index in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(row)
        class_rows[model.names[int(index)]] = {key: float(value) for key, value in
                                               zip(("precision", "rappel", "ap50", "ap50_95"), (p, r, ap50, ap))}
    write_json(destination / "metrics.json", {
        "partition": split, "poids": str(weights), "jeu": str(data), "imgsz": SIZE,
        "cpu": platform.processor(), "threads": threads, "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "batch": batch,
        "precision": float(box.mp), "rappel": float(box.mr),
        "map50": float(box.map50), "map50_95": float(box.map),
        "par_classe": class_rows, "temps_ms_par_image": metrics.speed,
    })


def feature_maps(weights: Path, source: Path, destination: Path, threads: int) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics.data.augment import LetterBox

    torch.set_num_threads(threads)
    network = load(weights).model.to("cpu").float().eval()
    with Image.open(source) as image:
        pixels = np.asarray(image.convert("RGB"))
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    preview = letterbox(image=pixels)
    tensor = torch.from_numpy(preview.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    activations = {}

    def capture(index):
        def hook(_module, _inputs, output):
            activations[index] = output.detach().cpu().numpy()
        return hook

    handles = [network.model[i].register_forward_hook(capture(i)) for i in FEATURE_LAYERS]
    try:
        with torch.inference_mode():
            network(tensor)
    finally:
        for handle in handles:
            handle.remove()

    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "activations.npz", **{f"couche_{i}": activations[i] for i in FEATURE_LAYERS})
    details = []
    fig, axes = plt.subplots(len(FEATURE_LAYERS), 5, figsize=(12, 7.9), layout="constrained")
    for row, index in enumerate(FEATURE_LAYERS):
        feature = activations[index]
        channels = feature[0]
        selection = np.argsort(channels.std(axis=(1, 2)))[-4:][::-1]
        axes[row, 0].imshow(preview)
        axes[row, 0].set_title(f"Couche {index} · source\n{feature.shape[1]} × {feature.shape[2]} × {feature.shape[3]}")
        for ax, channel in zip(axes[row, 1:], selection):
            ax.imshow(channels[channel], cmap="viridis")
            ax.set_title(f"Canal {channel}")
        for ax in axes[row]:
            ax.axis("off")
        details.append({"couche": index, "module": type(network.model[index]).__name__,
                        "forme_bchw": list(feature.shape), "canaux_affiches": selection.tolist()})
    fig.suptitle("Activations convolutionnelles du backbone YOLOv8n", fontsize=15)
    fig.savefig(destination / "cartes.png", dpi=160)
    plt.close(fig)
    write_json(destination / "activations.json", {
        "image": str(source), "poids": str(weights), "entree_rgb_bchw": list(tensor.shape),
        "couches": details,
    })
