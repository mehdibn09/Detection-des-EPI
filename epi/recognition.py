"""Inférence CPU et conformité visuelle par association personne–équipement."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import CSS, IMAGE_SUFFIXES, NAMES
from .model import SIZE, load, write_json

HELMET, VEST, PERSON = NAMES[CSS]
EQUIPMENT = (HELMET, VEST)
PRESENT = "observé"
MISSING = "non détecté"
UNKNOWN = "indéterminé"
COLORS = {HELMET: "#0068b7", VEST: "#915a00", PERSON: "#555c6c"}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    classe: str
    score: float
    xyxy: Box


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    overlap = intersection(a, b)
    return overlap / max(1.0, area(a) + area(b) - overlap)


def fit(person: Box, item: Box, kind: str) -> float | None:
    x1, y1, x2, y2 = person
    width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x = ((item[0] + item[2]) / 2 - x1) / width
    y = ((item[1] + item[3]) / 2 - y1) / height
    limits = (-0.12, 0.38, 0.10) if kind == HELMET else (0.12, 0.81, 0.44)
    if not (-0.12 <= x <= 1.12 and limits[0] <= y <= limits[1]):
        return None
    padded = (x1 - width * 0.12, y1 - height * 0.15, x2 + width * 0.12, y2)
    contained = intersection(padded, item) / max(1.0, area(item))
    if contained < 0.55 or area(item) > width * height * (0.55 if kind == HELMET else 0.95):
        return None
    return 1.3 * contained - 0.45 * abs(x - 0.50) - 0.8 * abs(y - limits[2])


def associate(people: list[Detection], items: list[tuple[int, Detection]], kind: str) -> tuple[dict[int, int], set[int]]:
    candidates = []
    ambiguous = set()
    for item_index, item in items:
        scores = sorted(
            ((score, index) for index, person in enumerate(people)
             if (score := fit(person.xyxy, item.xyxy, kind)) is not None),
            reverse=True,
        )
        if scores and len(scores) > 1 and scores[0][0] - scores[1][0] < 0.08:
            ambiguous.update(index for score, index in scores if scores[0][0] - score < 0.08)
        elif scores:
            score, person_index = scores[0]
            candidates.append((score + 0.12 * item.score, person_index, item_index))
    assignments = {}
    for _, person_index, item_index in sorted(candidates, reverse=True):
        assignments.setdefault(person_index, item_index)
    return assignments, ambiguous


def visible(box: Box, kind: str, shape: tuple[int, int]) -> bool:
    height, width = shape
    x1, y1, x2, y2 = box
    if (x2 - x1) / width < 0.035 or (y2 - y1) / height < 0.08:
        return False
    if x1 <= 2 or x2 >= width - 2:
        return False
    return kind != HELMET or y1 > 2


def assess(detections: list[Detection], shape: tuple[int, int]) -> list[dict]:
    people = [(index, det) for index, det in enumerate(detections) if det.classe == PERSON]
    results = [{"id": number, "detection": index, "equipements": {}}
               for number, (index, _) in enumerate(people, start=1)]
    for kind in EQUIPMENT:
        items = [(index, det) for index, det in enumerate(detections) if det.classe == kind]
        assignment, ambiguous = associate([person for _, person in people], items, kind)
        for index, (_, person) in enumerate(people):
            item = assignment.get(index)
            state = PRESENT if item is not None else (
                UNKNOWN if index in ambiguous or not visible(person.xyxy, kind, shape) else MISSING
            )
            results[index]["equipements"][kind] = {"etat": state, "detection": item}
    for person in results:
        states = {info["etat"] for info in person["equipements"].values()}
        person["statut"] = ("Conforme visuellement" if states == {PRESENT}
                            else "À vérifier" if MISSING in states else "Indéterminé")
    return results


def image_files(source: Path) -> list[Path]:
    files = [source] if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES else []
    if source.is_dir():
        files = sorted(file for file in source.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"Aucune image JPG, JPEG ou PNG dans {source}")
    return files


def infer_image(model, source: Path, conf: float) -> tuple[Image.Image, list[Detection], dict]:
    with Image.open(source) as file:
        image = file.convert("RGB")
    started = time.perf_counter()
    result = model.predict(image, device="cpu", imgsz=SIZE, rect=False, conf=conf,
                           iou=0.55, half=False, verbose=False)[0]
    boxes = []
    for box, score, category in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                    result.boxes.cls.tolist()):
        boxes.append(Detection(result.names[int(category)], float(score), tuple(box)))
    return image, boxes, {**result.speed, "prediction_complete": (time.perf_counter() - started) * 1000}


def annotate(image: Image.Image, detections: list[Detection], people: list[dict]) -> Image.Image:
    from matplotlib import get_data_path
    from PIL import ImageFont

    scale = max(11, min(24, round(min(image.size) / 40)))
    font_file = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_file), size=scale)
    small_font = ImageFont.truetype(str(font_file), size=max(10, scale - 2))
    gutter = max(6, scale // 2)
    row_height = scale + 7
    panel_height = 2 * gutter + max(1, len(people)) * (row_height * 2 + gutter)
    canvas = Image.new("RGB", (max(300, image.width), image.height + panel_height), "#f1f5f9")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    indexed = {person["detection"]: person for person in people}
    styles = {"Conforme visuellement": "#08764d", "À vérifier": "#9c3f14", "Indéterminé": "#555c6c"}
    labels = []
    for index in sorted(range(len(detections)), key=lambda i: detections[i].classe != PERSON):
        det = detections[index]
        person = indexed.get(index)
        color = COLORS[det.classe]
        caption = f"{det.classe} {det.score:.0%}"
        if person:
            color = styles[person["statut"]]
            caption = f"P{person['id']}"
        draw.rectangle(det.xyxy, outline=color, width=max(2, scale // 7))
        labels.append((det.xyxy, color, caption))

    occupied = []
    for (x1, y1, x2, y2), color, caption in labels:
        text_box = draw.textbbox((0, 0), caption, font=font)
        width, height = text_box[2] + 8, text_box[3] - text_box[1] + 6
        candidates = (
            (x1, y1 - height - 1), (x2 - width, y1 - height - 1),
            (x1, y1 + 2), (x2 + 2, y1), (x1 - width - 2, y1),
            (x1, y2 + 2), (x2 - width, y2 - height - 1),
        )
        for left, top in candidates:
            x = max(0, min(left, image.width - width))
            y = max(0, min(top, image.height - height))
            bounds = (x, y, x + width, y + height)
            if any(intersection(bounds, other) > 0 for other in occupied):
                continue
            occupied.append(bounds)
            draw.rectangle(bounds, fill=color)
            draw.text((x + 4, y + 3 - text_box[1]), caption, font=font, fill="white")
            break

    y = image.height + gutter
    for person in people:
        status = person["statut"]
        draw.text((gutter, y), f"P{person['id']}  {status}", fill=styles[status], font=font)
        detail = " · ".join(f"{kind.capitalize()} {person['equipements'][kind]['etat']}"
                            for kind in EQUIPMENT)
        draw.text((gutter, y + row_height), detail, fill="#26364a", font=small_font)
        y += row_height * 2 + gutter
    if not people:
        draw.text((gutter, y), "Aucune personne détectée", fill="#26364a", font=font)
    return canvas


def predict(weights: Path, source: Path, output: Path, conf: float, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    model = load(weights, CSS)
    files = image_files(source)
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in files:
        image, detections, speed = infer_image(model, path, conf)
        people = assess(detections, (image.height, image.width))
        filename = f"{path.name}.annotated.jpg"
        annotate(image, detections, people).save(output / filename, quality=93)
        report = {"image": path.name, "image_annotee": filename, "imgsz": SIZE, "confiance_min": conf,
                  "detections": [asdict(det) for det in detections], "personnes": people,
                  "statuts": dict(Counter(person["statut"] for person in people)),
                  "message": None if people else "Aucune personne détectée",
                  "temps_ms": speed}
        write_json(output / f"{path.name}.json", report)
        reports.append(report)
        print(f"{path.name} : {len(people)} personne(s) | {report['statuts'] or report['message']}")
    write_json(output / "predictions.json", reports)


def audit_truth(path: Path, width: int, height: int) -> tuple[list[Detection], list[dict]]:
    from .data import css_labels

    parsed = []
    selected = {0: HELMET, 7: VEST, 5: PERSON, 2: "sans casque", 4: "sans gilet"}
    for category, (x, y, w, h) in css_labels(path.read_bytes()):
        if category in selected:
            parsed.append(Detection(selected[category], 1.0, ((x - w / 2) * width, (y - h / 2) * height,
                                                              (x + w / 2) * width, (y + h / 2) * height)))
    people = [det for det in parsed if det.classe == PERSON]
    truth = [{} for _ in people]
    for kind in EQUIPMENT:
        positive, _ = associate(people, [(i, det) for i, det in enumerate(parsed) if det.classe == kind], kind)
        negative, _ = associate(people, [(i, det) for i, det in enumerate(parsed) if det.classe == f"sans {kind}"], kind)
        for index, row in enumerate(truth):
            if (index in positive) != (index in negative):
                row[kind] = index in positive
    return people, truth


def audit(weights: Path, data: Path, split: str, output: Path, conf: float, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    model = load(weights, CSS)
    files = image_files(data / "images" / split)
    infer_image(model, files[0], conf)
    stats = {kind: Counter() for kind in EQUIPMENT}
    matched_count = truth_count = predicted_count = 0
    times = []
    details = []
    for path in files:
        image, detections, speed = infer_image(model, path, conf)
        people = assess(detections, (image.height, image.width))
        truth_boxes, truth = audit_truth(data / "audit" / split / f"{path.stem}.txt", image.width, image.height)
        matches = sorted(
            ((quality, i, j) for i, box in enumerate(truth_boxes) for j, person in enumerate(people)
             if (quality := iou(box.xyxy, detections[person["detection"]].xyxy)) >= 0.50),
            reverse=True,
        )
        paired = {}
        used_predictions = set()
        for _, i, j in matches:
            if i not in paired and j not in used_predictions:
                paired[i] = j
                used_predictions.add(j)
        for i, reference in enumerate(truth):
            for kind, present in reference.items():
                state = people[paired[i]]["equipements"][kind]["etat"] if i in paired else "personne non appariée"
                expected = "présent" if present else "absent"
                stats[kind][f"{expected} → {state}"] += 1
        matched_count += len(paired)
        truth_count += len(truth_boxes)
        predicted_count += len(people)
        times.append(speed["prediction_complete"])
        details.append({"image": path.name, "personnes_annotees": len(truth_boxes),
                        "personnes_detectees": len(people), "personnes_appariees": len(paired),
                        "temps_ms": speed["prediction_complete"]})
    write_json(output / "audit.json", {
        "partition": split, "confiance_min": conf, "iou_personne_min": 0.50, "images": len(files),
        "personnes_annotees": truth_count, "personnes_detectees": predicted_count,
        "personnes_appariees": matched_count, "par_equipement": stats,
        "latence_ms_mediane": float(np.median(times)),
        "latence_ms_p95": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "threads_cpu": threads, "detail": details,
    })
    print(f"Audit {split} : {matched_count}/{truth_count} personnes appariées sur {len(files)} images.")
