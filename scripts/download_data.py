"""Download the sample traces and floor plans used in the experiments (about 11 MB).

    python scripts/download_data.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

BASE_URL = (
    "https://raw.githubusercontent.com/location-competition/"
    "indoor-location-competition-20/master/data"
)
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
FLOOR_FILES = ("floor_info.json", "geojson_map.json", "floor_image.png")
TRACES = {
    "site1/F1": (
        "5dd9e7c6c5b77e0006b17339",
        "5dd9e7c8c5b77e0006b1733b",
        "5dd9fd5b9191710006b570ea",
        "5dd9fd5ec5b77e0006b173da",
    ),
    "site2/F3": (
        "5dd3901744333f00067aa391",
        "5dd51864d48f840006f14961",
        "5dd51a70d48f840006f149bd",
        "5dd51a7850e04e0006f5642e",
    ),
}


def fetch(relative_path: str) -> str:
    """Download one file unless it already exists."""
    target = RAW_DIR / relative_path
    if target.exists():
        return f"exists      {relative_path}"
    with urlopen(f"{BASE_URL}/{relative_path}", timeout=120) as response:
        content = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return f"downloaded  {relative_path}"


def main() -> None:
    files = [f"{floor}/{name}" for floor in TRACES for name in FLOOR_FILES]
    files += [f"{f}/path_data_files/{t}.txt" for f, ids in TRACES.items() for t in ids]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for message in pool.map(fetch, files):
            print(message)


if __name__ == "__main__":
    main()
