"""Download a deterministic, country- and class-stratified RDD2022 YOLO subset.

Downloads publicly labeled images and YOLO annotations from ``dronefreak/RDD2022``
(CC BY-SA 4.0, derived from CRDDC'2022 / Sekilab) into ``data/raw/`` without altering
the downloaded label values or image pixels.

Run from ``pavement-distress-detection/`` via ``python -m src.download``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src.config import (
    CLASS_NAMES,
    DEFAULT_SUBSET_COUNTRIES,
    HF_BASE_URL,
    RANDOM_STATE,
    RAW_DIR,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_COUNTRY_TARGETS: dict[str, int] = {
    "Japan": 1200,
    "India": 1000,
    "United_States": 800,
    "China_Drone": 500,
    "China_MotorBike": 500,
    "Czech": 500,
}

SHARDS: tuple[tuple[str, str], ...] = (
    *[("train", f"shard_{i:03d}") for i in range(9)],
    *[("valid", f"shard_{i:03d}") for i in range(2)],
    *[("test", f"shard_{i:03d}") for i in range(2)],
)


def _extract_country(file_name: str) -> str:
    stem = Path(file_name).stem
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else "Unknown"


def _primary_bucket(categories: list[str]) -> str:
    """Assign a balanced stratification bucket prioritizing rarer distress types."""
    if not categories:
        return "empty"
    unique = set(categories)
    for priority_cls in ("pothole", "alligator_crack", "transverse_crack", "longitudinal_crack"):
        if priority_cls in unique:
            return priority_cls
    return "other"


def fetch_catalog(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch shard metadata catalogs for all 38,385 publicly labeled RDD2022 images."""
    records: list[dict[str, Any]] = []
    for split_name, shard_name in SHARDS:
        url = f"{HF_BASE_URL}/data/images/{split_name}/{shard_name}/metadata.jsonl"
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        for line in resp.text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            file_name = row["file_name"]
            cats = list(row.get("objects", {}).get("category", []))
            records.append(
                {
                    "file_name": file_name,
                    "source_split": split_name,
                    "source_shard": shard_name,
                    "country": _extract_country(file_name),
                    "bucket": _primary_bucket(cats),
                    "box_count": len(cats),
                }
            )
    return records


def select_stratified_subset(
    catalog: list[dict[str, Any]],
    country_targets: dict[str, int],
    max_empty_fraction: float = 0.20,
    seed: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Select a deterministic country- and distress-stratified subset of frames."""
    rng = random.Random(seed)
    by_country: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in catalog:
        if row["country"] in country_targets:
            by_country[row["country"]].append(row)

    selected: list[dict[str, Any]] = []
    for country, target_n in country_targets.items():
        pool = sorted(by_country.get(country, []), key=lambda r: r["file_name"])
        if len(pool) <= target_n:
            selected.extend(pool)
            continue

        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool:
            by_bucket[row["bucket"]].append(row)
        for rows in by_bucket.values():
            rng.shuffle(rows)

        chosen: list[dict[str, Any]] = []
        # Cap empty frames per country so background negatives remain balanced (~15-20%).
        empty_pool = by_bucket.pop("empty", [])
        empty_quota = min(len(empty_pool), round(target_n * max_empty_fraction))
        chosen.extend(empty_pool[:empty_quota])

        remaining_target = target_n - len(chosen)
        non_empty_buckets = sorted(by_bucket.keys())
        # Round-robin across non-empty distress buckets to boost minority classes (D40/D20/D10).
        idx = 0
        while len(chosen) < target_n and any(by_bucket.values()):
            bname = non_empty_buckets[idx % len(non_empty_buckets)]
            if by_bucket[bname]:
                chosen.append(by_bucket[bname].pop())
            idx += 1
            if idx > remaining_target * 10 and not any(by_bucket.values()):
                break

        if len(chosen) < target_n and len(empty_pool) > empty_quota:
            need = target_n - len(chosen)
            chosen.extend(empty_pool[empty_quota : empty_quota + need])

        selected.extend(chosen[:target_n])

    return sorted(selected, key=lambda r: r["file_name"])


_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _THREAD_LOCAL.session = session
    return session


def _download_pair(
    row: dict[str, Any],
    images_dir: Path,
    labels_dir: Path,
) -> tuple[str, bool, str]:
    file_name = row["file_name"]
    stem = Path(file_name).stem
    split_name = row["source_split"]
    shard_name = row["source_shard"]

    img_dest = images_dir / file_name
    lbl_dest = labels_dir / f"{stem}.txt"

    if img_dest.exists() and img_dest.stat().st_size > 0 and lbl_dest.exists():
        return file_name, True, "cached"

    img_url = f"{HF_BASE_URL}/data/images/{split_name}/{shard_name}/{file_name}"
    lbl_url = f"{HF_BASE_URL}/data/labels/{split_name}/{shard_name}/{stem}.txt"

    session = _get_session()
    img_resp = session.get(img_url, timeout=30)
    img_resp.raise_for_status()
    lbl_resp = session.get(lbl_url, timeout=30)
    lbl_resp.raise_for_status()

    img_dest.write_bytes(img_resp.content)
    lbl_dest.write_bytes(lbl_resp.content)
    return file_name, True, "downloaded"


def download_subset(
    raw_dir: Path = RAW_DIR,
    country_targets: dict[str, int] | None = None,
    max_workers: int = 12,
    seed: int = RANDOM_STATE,
) -> Path:
    """Download the stratified YOLO subset into ``data/raw/``."""
    targets = country_targets or DEFAULT_COUNTRY_TARGETS
    images_dir = raw_dir / "images"
    labels_dir = raw_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        LOGGER.info("Fetching RDD2022 shard metadata from Hugging Face (%s)...", HF_BASE_URL)
        catalog = fetch_catalog(session)
        LOGGER.info("Loaded metadata for %d publicly labeled images.", len(catalog))

    subset = select_stratified_subset(catalog, targets, seed=seed)
    country_counts = Counter(r["country"] for r in subset)
    bucket_counts = Counter(r["bucket"] for r in subset)
    LOGGER.info("Selected %d images across countries: %s", len(subset), dict(country_counts))
    LOGGER.info("Primary distress buckets before download: %s", dict(bucket_counts))

    manifest_path = raw_dir / "subset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["file_name", "source_split", "source_shard", "country", "bucket", "box_count"],
        )
        writer.writeheader()
        writer.writerows(subset)

    data_yaml_path = raw_dir / "data.yaml"
    yaml_lines = [
        "path: .",
        "images: images",
        "labels: labels",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)],
        "",
    ]
    data_yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")

    downloaded = 0
    cached = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_pair, row, images_dir, labels_dir) for row in subset]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading RDD2022 subset"):
            _, _, status = fut.result()
            if status == "downloaded":
                downloaded += 1
            else:
                cached += 1

    LOGGER.info(
        "Subset ready in %s (%d downloaded, %d already cached).",
        raw_dir,
        downloaded,
        cached,
    )
    return raw_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a stratified RDD2022 YOLO subset into data/raw/.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for default 4,500-image target.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    targets = {
        country: max(1, round(DEFAULT_COUNTRY_TARGETS[country] * args.scale))
        for country in DEFAULT_SUBSET_COUNTRIES
    }
    download_subset(raw_dir=args.raw_dir, country_targets=targets, max_workers=args.workers)


if __name__ == "__main__":
    main()
