import argparse
from pathlib import Path

from .data import prepare
from .evaluate import evaluate_fold


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TopBrain TB56 Fold 0 data and scoring")
    commands = parser.add_subparsers(dest="command", required=True)
    preparing = commands.add_parser("prepare", help="Check the TB56 release and write the Fold 0 patient split")
    preparing.add_argument("--data", type=Path, required=True)
    scoring = commands.add_parser("evaluate", help="Run the official evaluator on validation masks")
    scoring.add_argument("--predictions", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--cache", type=Path, default=Path("data/fold0-tb56"))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(prepare(args.data, args.cache))
    else:
        evaluate_fold(args.cache, args.predictions, args.output)
