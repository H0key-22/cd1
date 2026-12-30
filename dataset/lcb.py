"""Download LiveCodeBench code generation (release_v6) and keep the problems of the evaluation window.

Usage:
    python -m dataset.lcb

Output:
    data/lcb.jsonl, data/lcb_tests/<question_id>.json.gz
"""
import base64
import gzip
import json
import os
import pickle
import re
import shutil
import zlib
from datetime import datetime
from typing import Any, Dict, List

from huggingface_hub import hf_hub_download

from dataset import data_path, write_jsonl

LCB_REPO_ID = "livecodebench/code_generation_lite"
LCB_RAW_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")
LCB_START_DATE = "2024-08-01"
LCB_END_DATE = "2025-05-31"
PROBLEM_FIELDS = ("question_id", "question_title", "question_content", "platform", "contest_id", "starter_code",
                  "difficulty")
_CONTEST_DATE = re.compile(rb'"contest_date": "([^"]*)"')


def in_date_range(contest_date: str) -> bool:
    start = datetime.strptime(LCB_START_DATE, "%Y-%m-%d")
    end = datetime.strptime(LCB_END_DATE, "%Y-%m-%d")
    return start <= datetime.fromisoformat(contest_date) <= end


def decode_tests(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """Return the public and private tests of a raw problem. Private tests may be compressed."""
    public_tests = json.loads(row["public_test_cases"])
    try:
        private_tests = json.loads(row["private_test_cases"])
    except ValueError:
        packed = base64.b64decode(row["private_test_cases"].encode("utf-8"))
        private_tests = json.loads(pickle.loads(zlib.decompress(packed)))
    return public_tests + private_tests


def process(raw_paths: List[str], problems_path: str, tests_dir: str) -> None:
    """Write one test file per problem in the date window, then the problem list sorted by contest date."""
    os.makedirs(tests_dir, exist_ok=True)
    records = []
    for raw_path in raw_paths:
        with open(raw_path, "rb") as raw_file:
            for line in raw_file:
                # The date is read from the raw line so that problems outside the window are not decoded.
                if not line.strip() or not in_date_range(_CONTEST_DATE.search(line).group(1).decode()):
                    continue
                row = json.loads(line)
                tests = decode_tests(row)
                fn_name = json.loads(row["metadata"]).get("func_name", None)
                test_data = {"inputs": [test["input"] for test in tests],
                             "outputs": [test["output"] for test in tests], "fn_name": fn_name}
                with gzip.open(os.path.join(tests_dir, f"{row['question_id']}.json.gz"), "wt") as tests_file:
                    tests_file.write(json.dumps(test_data))
                record = {field: row[field] for field in PROBLEM_FIELDS}
                record["contest_date"] = datetime.fromisoformat(row["contest_date"]).isoformat()
                record["fn_name"] = fn_name
                record["num_tests"] = len(tests)
                records.append(record)
    records.sort(key=lambda record: (record["contest_date"], record["question_id"]))
    write_jsonl(records, problems_path)


def main():
    raw_dir = data_path("lcb_raw")
    raw_paths = [hf_hub_download(LCB_REPO_ID, file_name, repo_type="dataset", local_dir=raw_dir)
                 for file_name in LCB_RAW_FILES]
    process(raw_paths, data_path("lcb.jsonl"), data_path("lcb_tests"))
    shutil.rmtree(raw_dir)


if __name__ == "__main__":
    main()
