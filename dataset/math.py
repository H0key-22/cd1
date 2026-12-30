"""Download MATH-500 for evaluation and the MATH training split.

Usage:
    python -m dataset.math

Output:
    data/math.json, data/math_train.jsonl
"""
import json

from datasets import load_dataset

from dataset import data_path, write_jsonl

MATH500_FIELDS = ("problem", "solution", "answer", "subject", "level", "unique_id")
MATH_TRAIN_FIELDS = ("problem", "solution")


def main():
    test_rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
    records = [{field: row[field] for field in MATH500_FIELDS} for row in test_rows]
    output_path = data_path("math.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(records)} examples to {output_path}")

    train_rows = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    records = [{field: row[field] for field in MATH_TRAIN_FIELDS} for row in train_rows]
    write_jsonl(records, data_path("math_train.jsonl"))


if __name__ == "__main__":
    main()
