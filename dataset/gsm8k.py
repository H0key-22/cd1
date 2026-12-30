"""Download the GSM8K test split.

Usage:
    python -m dataset.gsm8k

Output:
    data/gsm8k.jsonl
"""
from datasets import load_dataset

from dataset import data_path, write_jsonl


def main():
    rows = load_dataset("openai/gsm8k", "main", split="test")
    records = [{"question": row["question"], "answer": row["answer"]} for row in rows]
    write_jsonl(records, data_path("gsm8k.jsonl"), ensure_ascii=True)


if __name__ == "__main__":
    main()
