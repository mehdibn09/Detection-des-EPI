"""Import Kaggle et construction reproductible des jeux YOLO."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile

HARD = "hard-hat-detection"
CSS = "construction-site-safety"
SOURCES = {
    HARD: "andrewmvd/hard-hat-detection",
    CSS: "snehilsanyal/construction-site-safety-image-dataset-roboflow",
}
NAMES = {HARD: ("casque", "personne"), CSS: ("casque", "gilet", "personne")}
HARD_MAP = {"helmet": 0, "person": 1}
# L'ordre est lu et vérifié dans le YAML source. Les labels NO-* restent
# disponibles pour l'audit de conformité, sans entrer dans la tête de YOLO.
CSS_NAMES = (
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
    "Safety Cone", "Safety Vest", "machinery", "vehicle",
)
CSS_MAP = {0: 0, 7: 1, 5: 2}
SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Sample:
    image: str
    label: str
    group: str
    split: str = ""


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, slug in SOURCES.items():
        destination = raw / f"{name}.zip"
        if destination.exists() and is_zipfile(destination):
            print(f"Archive disponible : {destination}")
            continue
        temporary = destination.with_suffix(".part")
        request = urllib.request.Request(
            f"https://www.kaggle.com/api/v1/datasets/download/{slug}",
            headers={"User-Agent": "Sujet17-EPI/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as file:
                shutil.copyfileobj(response, file)
            if not is_zipfile(temporary):
                raise ValueError(f"Kaggle n'a pas renvoyé une archive ZIP pour {slug}.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Archive téléchargée : {destination} ({destination.stat().st_size:,} octets)")


def hard_samples(archive: ZipFile) -> list[Sample]:
    images = {}
    labels = {}
    for member in map(PurePosixPath, archive.namelist()):
        if member.parent.name == "images" and member.suffix.lower() in IMAGE_SUFFIXES:
            images[member.stem] = str(member)
        if member.parent.name == "annotations" and member.suffix.lower() == ".xml":
            labels[member.stem] = str(member)
    if not images or images.keys() != labels.keys():
        raise ValueError("Paires image/XML Hard Hat manquantes ou arborescence inconnue.")
    samples = []
    contents = set()
    for key in sorted(images):
        digest = hashlib.sha256(archive.read(images[key])).digest()
        if digest not in contents:
            samples.append(Sample(images[key], labels[key], key))
            contents.add(digest)
    random.Random(SEED).shuffle(samples)
    train_end = round(len(samples) * 0.80)
    val_end = round(len(samples) * 0.90)
    return [
        Sample(item.image, item.label, item.group, ("train" if i < train_end else "val" if i < val_end else "test"))
        for i, item in enumerate(samples)
    ]


def css_samples(archive: ZipFile) -> tuple[list[Sample], Counter]:
    import yaml

    members = set(archive.namelist())
    metadata = yaml.safe_load(archive.read("results_yolov8n_100e/kaggle/working/ppe_data.yaml"))
    if tuple(metadata["names"]) != CSS_NAMES:
        raise ValueError("Ordre inattendu des classes Construction Site Safety.")
    candidates = {split: [] for split in ("test", "valid", "train")}
    for entry in sorted(members):
        path = PurePosixPath(entry)
        if len(path.parts) != 4 or path.parts[0] != "css-data":
            continue
        split, folder = path.parts[1:3]
        if split not in candidates or folder != "images" or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = str(path.parent.parent / "labels" / f"{path.stem}.txt")
        if label not in members:
            raise ValueError(f"Fichier de labels absent pour {entry}.")
        group = path.stem.split(".rf.", 1)[0].casefold()
        candidates[split].append(Sample(entry, label, group, "val" if split == "valid" else split))
    used_groups = set()
    used_contents = set()
    selected = []
    for split, items in candidates.items():
        if not items:
            raise ValueError(f"Aucune image Construction Site Safety dans {split}.")
        for item in items:
            digest = hashlib.sha256(archive.read(item.image)).digest()
            if item.group not in used_groups and digest not in used_contents:
                selected.append(item)
                used_groups.add(item.group)
                used_contents.add(digest)
    return selected, Counter({split: len(items) for split, items in candidates.items()})


def hard_labels(payload: bytes) -> list[tuple[str, tuple[float, ...]]]:
    root = ET.fromstring(payload)
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    if min(width, height) <= 0:
        raise ValueError("Dimensions invalides dans un XML PASCAL VOC.")
    result = []
    for obj in root.findall("object"):
        category = obj.findtext("name", "").strip()
        if category not in (*HARD_MAP, "head"):
            raise ValueError(f"Classe PASCAL VOC inconnue : {category!r}")
        fields = ("xmin", "ymin", "xmax", "ymax")
        x1, y1, x2, y2 = [float(obj.findtext(f"bndbox/{field}", "nan")) for field in fields]
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            raise ValueError("Coordonnée non finie dans un XML PASCAL VOC.")
        x1, y1 = max(0, x1 - 1), max(0, y1 - 1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            result.append((category, ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                                      (x2 - x1) / width, (y2 - y1) / height)))
    return result


def css_labels(payload: bytes) -> list[tuple[int, tuple[float, ...]]]:
    result = []
    for line in payload.decode("utf-8").splitlines():
        if not line.strip():
            continue
        category, *coordinates = line.split()
        index = int(category)
        if len(coordinates) != 4 or not 0 <= index < len(CSS_NAMES):
            raise ValueError(f"Annotation YOLO invalide : {line!r}")
        x, y, w, h = map(float, coordinates)
        if not all(0 <= v <= 1 for v in (x, y, w, h)) or min(w, h) <= 0:
            raise ValueError(f"Coordonnée YOLO invalide : {line!r}")
        x1, y1, x2, y2 = max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2)
        result.append((index, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)))
    return result


def yolo_line(category: int, box: tuple[float, ...]) -> str:
    return f"{category} " + " ".join(f"{value:.8f}" for value in box) + "\n"


def build_dataset(raw: Path, target: Path, name: str, limit: int | None, holdout_limit: int | None) -> None:
    path = raw / f"{name}.zip"
    target.mkdir()
    counts = {split: Counter() for split in ("train", "val", "test")}
    rows = []
    with path.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    with ZipFile(path) as archive:
        if name == HARD:
            samples = hard_samples(archive)
            original = {"images": sum(PurePosixPath(p).suffix.lower() in IMAGE_SUFFIXES
                                      for p in archive.namelist())}
            convert, mapping = hard_labels, HARD_MAP
        else:
            samples, original = css_samples(archive)
            convert, mapping = css_labels, CSS_MAP
        # Limites facultatives pour des expériences à budget de calcul réduit.
        random.Random(SEED).shuffle(samples)
        if name == HARD and (limit or holdout_limit):
            # Préserver les exemples de la classe rare, annotée sur peu d'images.
            rare, other = [], []
            for sample in samples:
                subset = rare if b"<name>person</name>" in archive.read(sample.label) else other
                subset.append(sample)
            preferred = []
            remaining = []
            for split, cap in (("train", limit), ("val", holdout_limit), ("test", holdout_limit)):
                group = [sample for sample in rare if sample.split == split]
                priority = max(1, cap // 4) if cap else 0
                preferred.extend(group[:priority])
                remaining.extend(group[priority:])
            rest = other + remaining
            random.Random(SEED).shuffle(rest)
            samples = preferred + rest
        for item in samples:
            split = item.split
            stats = counts[split]
            cap = limit if split == "train" else holdout_limit
            if cap and stats["images"] >= cap:
                continue
            image_path = PurePosixPath(item.image)
            image = target / "images" / split / image_path.name
            label = target / "labels" / split / f"{image_path.stem}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image_bytes = archive.read(item.image)
            labels = convert(archive.read(item.label))
            retained = [(mapping[category], box) for category, box in labels if category in mapping]
            image.write_bytes(image_bytes)
            label.write_text("".join(yolo_line(category, box) for category, box in retained), encoding="utf-8")
            if name == CSS and split != "train":
                audit = target / "audit" / split / label.name
                audit.parent.mkdir(parents=True, exist_ok=True)
                audit.write_text("".join(yolo_line(category, box) for category, box in labels), encoding="utf-8")
            stats["images"] += 1
            stats["sans_objet_cible"] += int(not retained)
            stats.update(NAMES[name][category] for category, _ in retained)
            rows.append({"split": split, "source_image": item.image, "source_label": item.label,
                         "groupe": item.group, "image": image.relative_to(target).as_posix(),
                         "sha256": hashlib.sha256(image_bytes).hexdigest()})
    if any(not all(stats[key] > 0 for key in ("images", *NAMES[name])) for stats in counts.values()):
        raise ValueError(f"Au moins une classe cible est absente d'une partition : {counts}")
    config = {"train": "images/train", "val": "images/val", "test": "images/test",
              "names": dict(enumerate(NAMES[name]))}
    # JSON est un sous-ensemble de YAML. Sans clé path, Ultralytics utilise le dossier du YAML.
    (target / "data.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with (target / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"kaggle": SOURCES[name], "sha256_archive": sha, "seed": SEED,
               "archive_images": original, "classes": NAMES[name], "partitions": counts}
    (target / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def prepare(raw: Path, data: Path, source: str, limit: int | None, holdout_limit: int | None) -> None:
    for name in SOURCES if source == "all" else [source]:
        target = data / name
        if target.exists():
            raise FileExistsError(f"Le répertoire {target} existe déjà.")
        data.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prep-", dir=data) as temp:
            staging = Path(temp) / name
            build_dataset(raw, staging, name, limit, holdout_limit)
            staging.rename(target)
