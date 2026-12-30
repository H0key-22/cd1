"""Download MBPP (all splits) and the MBPP+ tests.

Usage:
    python -m dataset.mbpp

Output:
    data/mbpp.jsonl, data/mbpp_plus.jsonl
"""
import gzip
import os
import shutil

from datasets import concatenate_datasets, load_dataset

from dataset import data_path, download_file, write_jsonl

MBPP_FIELDS = ("text", "code", "task_id", "test_setup_code", "test_list", "challenge_test_list")
MBPP_PLUS_URL = "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"


def main():
    splits = load_dataset("google-research-datasets/mbpp", "full")
    rows = concatenate_datasets([splits[split_name] for split_name in splits])
    records = [{field: row[field] for field in MBPP_FIELDS} for row in rows]
    write_jsonl(records, data_path("mbpp.jsonl"))

    plus_path = data_path("mbpp_plus.jsonl")
    archive_path = plus_path + ".gz"
    download_file(MBPP_PLUS_URL, archive_path)
    with gzip.open(archive_path, "rb") as archive, open(plus_path, "wb") as f:
        shutil.copyfileobj(archive, f)
    os.remove(archive_path)


if __name__ == "__main__":
    main()
