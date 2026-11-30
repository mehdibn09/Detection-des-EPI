"""Relance toutes les phases dans un nouveau dossier d'expérience."""

import argparse
import hashlib
import random
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from epi.data import CSS, HARD

OFFICIAL_WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"


def feature_example(dataset: Path) -> Path:
    validation = sorted((dataset / "images" / "val").iterdir())
    candidates = []
    for image in validation:
        labels = (dataset / "labels" / "val" / f"{image.stem}.txt").read_text().splitlines()
        if {line.split()[0] for line in labels} == {"0", "1", "2"}:
            candidates.append(image)
    return random.Random(42).choice(candidates or validation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--device", default="cpu", help="appareil de la phase finale")
    parser.add_argument("--device-casques", default="cpu", help="appareil de la phase Hard Hat")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs-casques", type=int, default=2)
    parser.add_argument("--epochs-epi", type=int, default=12)
    parser.add_argument("--hard-train", type=int, default=192)
    parser.add_argument("--hard-holdout", type=int, default=96)
    parser.add_argument("--freeze-final", type=int, choices=range(11), default=0)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    work = args.work.resolve()
    origin = args.initial or work / "yolov8n.pt"
    if args.initial is None:
        urllib.request.urlretrieve(OFFICIAL_WEIGHTS, origin)
    with origin.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    print(f"Initialisation : {origin.name}, SHA-256 {digest}", flush=True)

    def epi(*arguments):
        subprocess.run([sys.executable, "-m", "epi", "--runtime", str(work / "runtime"),
                        *map(str, arguments)], check=True)

    prepared = work / "donnees"
    epi("download", "--raw", args.raw)
    epi("prepare", "--raw", args.raw, "--data", prepared, "--source", HARD,
        "--train-limit", args.hard_train, "--holdout-limit", args.hard_holdout)
    epi("prepare", "--raw", args.raw, "--data", prepared, "--source", CSS)
    common = ("--batch", args.batch, "--threads", args.threads)
    hard_run, final_run = work / "phase1", work / "phase2"
    hard_data, final_data = (prepared / stage / "data.yaml" for stage in (HARD, CSS))
    feature_source = feature_example(final_data.parent)
    epi("features", "--weights", origin, "--source", feature_source, "--threads", args.threads,
        "--output", work / "cartes-preentrainement")
    epi("train", "--stage", HARD, "--data", hard_data, "--initial", origin, "--run", hard_run,
        "--epochs", args.epochs_casques, "--freeze", 10, "--device", args.device_casques, *common)
    hard_best = hard_run / "weights" / "best.pt"
    epi("train", "--stage", CSS, "--data", final_data, "--initial", hard_best, "--run", final_run,
        "--epochs", args.epochs_epi, "--freeze", args.freeze_final, "--device", args.device, *common)
    final_best = final_run / "weights" / "best.pt"
    for stage, checkpoint, config in ((HARD, hard_best, hard_data), (CSS, final_best, final_data)):
        epi("evaluate", "--stage", stage, "--weights", checkpoint, "--data", config, "--threads", args.threads,
            "--output", work / f"test-{stage}")
    epi("audit", "--weights", final_best, "--data", final_data.parent, "--threads", args.threads,
        "--output", work / "audit")
    candidates = sorted((final_data.parent / "images" / "test").iterdir())
    sample = random.Random(42).choice(candidates)
    epi("features", "--weights", final_best, "--source", feature_source, "--threads", args.threads,
        "--output", work / "cartes-finetuning")
    epi("predict", "--weights", final_best, "--source", sample, "--threads", args.threads,
        "--output", work / "demonstration")
    shutil.copy2(final_best, work / "best.pt")
    print(f"Poids obtenus : {work / 'best.pt'}")


if __name__ == "__main__":
    main()
