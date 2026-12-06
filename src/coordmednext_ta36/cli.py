import argparse
import os
from pathlib import Path

from .config import Config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="TopBrain TA36 single-stage Fold 0 pipeline"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Validate paired TA36 data and build the Fold 0 cache"
    )
    prepare.add_argument("--data", type=Path, required=True)
    train = commands.add_parser("train", help="Train with the Fold 0 training patients")
    train.add_argument("--run", type=Path, required=True)
    train.add_argument(
        "--resume", action="store_true", help="Resume from the last completed epoch"
    )
    predict = commands.add_parser(
        "predict", help="Write native-grid Fold 0 validation masks"
    )
    predict.add_argument("--checkpoint", type=Path, required=True)
    evaluate = commands.add_parser(
        "evaluate", help="Run the official evaluator on validation masks"
    )
    evaluate.add_argument("--predictions", type=Path, required=True)

    for command in commands.choices.values():
        command.add_argument("--cache", type=Path, required=True)
    for command in (prepare, train):
        command.add_argument("--config", type=Path, default=Path("configs/fold0.json"))
    for command in (train, predict):
        command.add_argument(
            "--device", choices=("auto", "cpu", "cuda"), default="auto"
        )
    for command in (predict, evaluate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        from .data import prepare as prepare_data

        print(prepare_data(args.data, args.cache, Config.load(args.config)))
    elif args.command == "evaluate":
        from .evaluate import evaluate_fold

        evaluate_fold(args.cache, args.predictions, args.output)
    else:
        import torch

        from .train import get_device

        torch.set_num_threads(min(8, os.cpu_count() or 1))
        device = get_device(args.device)
        if args.command == "train":
            from .train import train as train_fold

            print(
                train_fold(
                    args.cache, args.run, Config.load(args.config), device, args.resume
                )
            )
        else:
            from .predict import predict_fold

            predict_fold(args.cache, args.checkpoint, args.output, device)
