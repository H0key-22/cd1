"""Download the English open-ended math problems of OlympiadBench.

Usage:
    python -m dataset.olympiad

Output:
    data/olympiad.jsonl
"""
from datasets import load_dataset

from dataset import data_path, write_jsonl


def main():
    rows = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    records = [{"question": row["question"], "final_answer": row["final_answer"]} for row in rows]
    write_jsonl(records, data_path("olympiad.jsonl"))


if __name__ == "__main__":
    main()
