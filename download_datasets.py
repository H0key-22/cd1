"""Download the training and evaluation datasets into `data/`.

Usage:
    python download_datasets.py --all
    python download_datasets.py --datasets gsm8k math
    python download_datasets.py --status
"""
import argparse
import importlib
import os
import sys
from typing import List

from dataset import DATA_DIR

# name -> (description, files)
AVAILABLE_DATASETS = {
    "math": ("MATH-500 and the MATH training split", ["math.json", "math_train.jsonl"]),
    "gsm8k": ("GSM8K test split", ["gsm8k.jsonl"]),
    "olympiad": ("OlympiadBench, English open-ended math", ["olympiad.jsonl"]),
    "mbpp": ("MBPP and MBPP+", ["mbpp.jsonl", "mbpp_plus.jsonl"]),
    "humaneval": ("HumanEval and HumanEval+", ["humaneval.jsonl", "humaneval_plus.jsonl.gz"]),
    "lcb": ("LiveCodeBench code generation, release_v6", ["lcb.jsonl", "lcb_tests"]),
}


def missing_files(name: str) -> List[str]:
    files = AVAILABLE_DATASETS[name][1]
    return [file_name for file_name in files if not os.path.exists(os.path.join(DATA_DIR, file_name))]


def print_status() -> None:
    for name, (description, files) in AVAILABLE_DATASETS.items():
        missing = missing_files(name)
        state = "ready" if not missing else "missing " + ", ".join(missing)
        print(f"{name:10s} {description} ({', '.join(files)}): {state}")


def download(name: str, force: bool) -> bool:
    if not force and not missing_files(name):
        print(f"[{name}] already downloaded, use --force to download again")
        return True
    print(f"[{name}] downloading")
    try:
        importlib.import_module(f"dataset.{name}").main()
    except Exception as error:
        print(f"[{name}] failed: {error}")
        return False
    return not missing_files(name)


def parse_args():
    parser = argparse.ArgumentParser(description="Download the datasets used by cd1")
    parser.add_argument("--all", "-a", action="store_true", help="download all datasets")
    parser.add_argument("--datasets", "-d", nargs="+", choices=list(AVAILABLE_DATASETS), metavar="DATASET",
                        help="datasets to download: " + ", ".join(AVAILABLE_DATASETS))
    parser.add_argument("--status", "-s", action="store_true", help="show which datasets are present")
    parser.add_argument("--force", "-f", action="store_true", help="download again even if the files exist")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.status:
        print_status()
        return 0
    names = list(AVAILABLE_DATASETS) if args.all else args.datasets
    if not names:
        print("Nothing to do, pass --all, --datasets or --status.")
        return 1
    failed = [name for name in names if not download(name, args.force)]
    if failed:
        print("Failed: " + ", ".join(failed))
        return 1
    print("All requested datasets are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
