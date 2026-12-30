"""Train one subject fold. Fold numbers start at zero."""

import argparse
from pathlib import Path

from train import train


def run_train(dataset_name, output_dir, K_fold, random_seed, **options):
    config_file = Path(__file__).parent / "config" / f"{dataset_name}.py"
    train(
        config_file,
        Path(output_dir)
        / f"out_{dataset_name}_resnet"
        / f"fold-{options.get('fold', 1)}",
        random_seed,
        n_folds=K_fold,
        **options,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--dataset_name",
        "--dataset-name",
        choices=["sleepedf", "sleepedfx"],
        default="sleepedf",
    )
    cli.add_argument("--output_dir", "--output-dir", default="outputs")
    cli.add_argument("--data-dir")
    cli.add_argument("--K_fold", "--folds", type=int, default=10)
    cli.add_argument("--fold", type=int, default=1)
    cli.add_argument("--random_seed", "--seed", type=int, default=9)
    cli.add_argument("--epochs", dest="n_epochs", type=int)
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--sequence-length", dest="n_sleep_epochs", type=int)
    cli.add_argument("--learning-rate", type=float)
    cli.add_argument(
        "--demo", action="store_true", help="One epoch on three synthetic recordings"
    )
    run_train(**vars(cli.parse_args()))
