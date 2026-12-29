"""Download the complete public dataset (1095 traces, 14 floors, about 2.2 GB on disk).

    python scripts/download_full_data.py

It goes to `data/full`, apart from the 8 sample traces in `data/raw`. Files that are
already complete are skipped, so an interrupted download can simply be started again.
"""

from __future__ import annotations

import gzip
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple
from urllib.request import Request, urlopen

REPO = "location-competition/indoor-location-competition-20"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/master/data"
FULL_DIR = Path(__file__).resolve().parents[1] / "data" / "full"
WANTED = re.compile(
    r"data/(site\d+/[A-Z]\d+/"
    r"(?:floor_info\.json|geojson_map\.json|floor_image\.png|path_data_files/\w+\.txt))"
)


def is_complete(relative_path: str, size: int) -> bool:
    target = FULL_DIR / relative_path
    return target.exists() and target.stat().st_size == size


def fetch(item: Tuple[str, int]) -> bool:
    """Download one file unless it is complete; returns whether it is complete now."""
    relative_path, size = item
    target = FULL_DIR / relative_path
    request = Request(f"{RAW_URL}/{relative_path}", headers={"Accept-Encoding": "gzip"})
    for attempt in range(5):
        if is_complete(relative_path, size):
            return True
        try:
            with urlopen(request, timeout=120) as response:
                content = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    content = gzip.decompress(content)
        except OSError:
            time.sleep(2.0**attempt)
            continue
        if len(content) == size:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(content)
            partial.replace(target)
    return is_complete(relative_path, size)


def main() -> None:
    with urlopen(TREE_URL, timeout=120) as response:
        tree = json.load(response)["tree"]
    matches = ((WANTED.fullmatch(entry["path"]), entry) for entry in tree)
    files = [(match.group(1), entry["size"]) for match, entry in matches if match]
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for ok in pool.map(fetch, reversed(files)):
            done += ok
            if done % 100 == 0:
                print(f"{done}/{len(files)} files", flush=True)
    print(f"finished: {done}/{len(files)} files complete in {FULL_DIR}")


if __name__ == "__main__":
    main()
