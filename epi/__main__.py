"""Point d'entrée du projet Sujet 17."""

import argparse
from pathlib import Path

from .data import CSS, HARD, prepare, download
from .model import evaluate, feature_maps, setup_runtime, train


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("entier strictement positif attendu")
    return number


def confidence(value: str) -> float:
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("nombre strictement compris entre 0 et 1 attendu")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Sujet 17 — Détection d'EPI avec YOLOv8n")
    parser.add_argument("--runtime", type=Path, default=Path(".runtime"))
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="récupérer les archives publiques Kaggle")
    fetch.add_argument("--raw", type=Path, default=Path("data/raw"))
    prep = commands.add_parser("prepare", help="convertir et contrôler les jeux YOLO")
    prep.add_argument("--raw", type=Path, default=Path("data/raw"))
    prep.add_argument("--data", type=Path, default=Path("data/yolo"))
    prep.add_argument("--source", choices=(HARD, CSS, "all"), default="all")
    prep.add_argument("--train-limit", type=positive)
    prep.add_argument("--holdout-limit", type=positive)

    training = commands.add_parser("train", help="entraîner un modèle de détection sur une partition train")
    training.add_argument("--stage", choices=(HARD, CSS), required=True)
    training.add_argument("--data", type=Path, required=True, help="chemin du fichier data.yaml")
    training.add_argument("--initial", type=Path, required=True, help="checkpoint de départ")
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--epochs", type=positive, required=True)
    training.add_argument("--batch", type=positive, default=8)
    training.add_argument("--threads", type=positive, default=4)
    training.add_argument("--device", default="cpu")
    training.add_argument("--freeze", type=int, choices=range(11), default=0)
    training.add_argument("--no-plots", action="store_true")

    evaluation = commands.add_parser("evaluate", help="mesurer la détection et la vitesse sur CPU")
    evaluation.add_argument("--stage", choices=(HARD, CSS), default=CSS)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--weights", type=Path, default=Path("model/best.pt"))
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--split", choices=("val", "test"), default="test")
    evaluation.add_argument("--batch", type=positive, default=4)
    evaluation.add_argument("--threads", type=positive, default=4)
    evaluation.add_argument("--no-plots", action="store_true")

    features = commands.add_parser("features", help="exporter les vraies cartes d'activation du backbone")
    features.add_argument("--weights", type=Path, default=Path("model/best.pt"))
    features.add_argument("--source", type=Path, required=True)
    features.add_argument("--output", type=Path, required=True)
    features.add_argument("--threads", type=positive, default=4)

    for name, help_text in [
        ("predict", "annoter une image ou un dossier sur CPU"),
        ("audit", "évaluer les règles de conformité sur les labels explicites du test"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--weights", type=Path, default=Path("model/best.pt"))
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--conf", type=confidence, default=0.25)
        command.add_argument("--threads", type=positive, default=4)
    commands.choices["predict"].add_argument("--source", type=Path, required=True)
    commands.choices["audit"].add_argument("--data", type=Path, required=True, help="dossier du jeu préparé")
    commands.choices["audit"].add_argument("--split", choices=("val", "test"), default="test")

    args = parser.parse_args()
    if args.command == "download":
        download(args.raw)
        return
    if args.command == "prepare":
        prepare(args.raw, args.data, args.source, args.train_limit, args.holdout_limit)
        return
    setup_runtime(args.runtime.resolve())
    if args.command == "train":
        train(args.stage, args.data, args.initial, args.run, args.epochs, args.batch,
              args.device, args.threads, args.freeze, not args.no_plots)
    elif args.command == "evaluate":
        evaluate(args.stage, args.weights, args.data, args.output, args.batch, args.threads,
                 args.split, not args.no_plots)
    elif args.command == "features":
        feature_maps(args.weights, args.source, args.output, args.threads)
    elif args.command == "predict":
        from .recognition import predict

        predict(args.weights, args.source, args.output, args.conf, args.threads)
    elif args.command == "audit":
        from .recognition import audit

        audit(args.weights, args.data, args.split, args.output, args.conf, args.threads)


if __name__ == "__main__":
    main()
