"""Download HumanEval and the HumanEval+ tests.

Usage:
    python -m dataset.humaneval

Output:
    data/humaneval.jsonl, data/humaneval_plus.jsonl.gz
"""
from datasets import load_dataset

from dataset import data_path, download_file, write_jsonl

HUMANEVAL_FIELDS = ("task_id", "prompt", "entry_point", "canonical_solution", "test")
HUMANEVAL_PLUS_URL = "https://github.com/evalplus/humanevalplus_release/raw/main/HumanEvalPlus.jsonl.gz"


def main():
    rows = load_dataset("openai/openai_humaneval", split="test")
    records = [{field: row[field] for field in HUMANEVAL_FIELDS} for row in rows]
    write_jsonl(records, data_path("humaneval.jsonl"))
    download_file(HUMANEVAL_PLUS_URL, data_path("humaneval_plus.jsonl.gz"))


if __name__ == "__main__":
    main()
