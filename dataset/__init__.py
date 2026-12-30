"""Dataset download scripts. Each module writes its files into `data/`."""
import json
import os
import urllib.request
from typing import Any, Dict, Iterable

from cd1.config import REPO_ROOT

DATA_DIR = os.path.join(REPO_ROOT, "data")


def data_path(file_name: str) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, file_name)


def write_jsonl(records: Iterable[Dict[str, Any]], path: str, ensure_ascii: bool = False) -> None:
    num_records = 0
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=ensure_ascii) + "\n")
            num_records += 1
    print(f"Saved {num_records} examples to {path}")


def download_file(url: str, path: str) -> None:
    print(f"Downloading {url}")
    part_path = path + ".part"
    urllib.request.urlretrieve(url, part_path)
    os.replace(part_path, path)
    print(f"Saved {path}")
