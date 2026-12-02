"""Extract the May 2024 CESNET institution hourly byte series from the official Zenodo archive (§5.2)."""

from __future__ import annotations

import argparse
import io
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def prague_epoch(day_iso: str) -> int:
    """Convert an ISO date `YYYY-MM-DD` at 00:00 Europe/Prague local time to UTC epoch seconds."""
    return int(datetime.fromisoformat(day_iso).replace(tzinfo=ZoneInfo("Europe/Prague")).timestamp())


def parse_time_index(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Read `(id_time, utc_epoch_seconds)` from a CESNET time-index CSV table."""
    df = pd.read_csv(io.BytesIO(raw_bytes), usecols=["id_time", "time"])
    dt = pd.to_datetime(df.time, format="mixed", utc=True)
    return (
        df.id_time.to_numpy(dtype=np.int64),
        np.array([int(v.timestamp()) for v in dt], dtype=np.int64),
    )


def extract(archive: Path, output: Path) -> None:
    """Select institutions with zero missing hourly or 10-minute observations across the May 2024 replay."""
    output.parent.mkdir(parents=True, exist_ok=True)
    event_start = prague_epoch("2024-05-21")
    end_inclusive = prague_epoch("2024-06-05")
    limits = {
        "1_hour": (event_start - (64 + 168) * 3600, end_inclusive),
        "10_minutes": (event_start - 28 * 86400, end_inclusive),
    }

    clocks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    data: dict[str, dict[int, np.ndarray]] = {res: {} for res in limits}
    entity_ids: np.ndarray | None = None

    with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as tar:
        for member in tar:
            posix_path = PurePosixPath(member.name)
            if not member.isfile() or posix_path.name.startswith("._"):
                continue
            if posix_path.name == "identifiers.csv":
                raw = tar.extractfile(member).read()
                entity_ids = pd.read_csv(io.BytesIO(raw)).iloc[:, 0].to_numpy(dtype=np.int64)
                continue
            if posix_path.parent.name == "times":
                res_name = posix_path.stem.removeprefix("times_")
                if res_name not in limits:
                    continue
                raw = tar.extractfile(member).read()
                ids, when = parse_time_index(raw)
                left, right = limits[res_name]
                mask = (when >= left) & (when < right)
                clocks[res_name] = (ids[mask], when[mask])
                assert np.all(np.diff(ids[mask]) > 0) and np.all(np.diff(when[mask]) > 0)
                continue

            res_name = posix_path.parent.name.removeprefix("agg_")
            if res_name not in limits or not posix_path.stem.isdigit():
                continue
            wanted_ids, _ = clocks[res_name]
            series = np.full(len(wanted_ids), np.nan)
            raw = tar.extractfile(member).read()
            frame = pd.read_csv(io.BytesIO(raw), usecols=["id_time", "n_bytes"])
            index = frame.id_time.to_numpy(dtype=np.int64)
            assert np.all(np.diff(index) > 0)

            positions = np.searchsorted(index, wanted_ids)
            valid = positions < len(index)
            if valid.any():
                valid[valid] = index[positions[valid]] == wanted_ids[valid]
            values = frame.n_bytes.to_numpy()
            series[valid] = values[positions[valid]]
            assert np.all(np.isfinite(series[valid])) and np.all(series[valid] >= 0)
            data[res_name][int(posix_path.stem)] = series
            if len(data[res_name]) % 100 == 0:
                print(res_name, len(data[res_name]), "institution files", flush=True)

    sorted_ids = sorted(set(map(int, entity_ids)))
    assert len(sorted_ids) == 285 and all(set(values) == set(sorted_ids) for values in data.values())

    ten_min = np.stack([data["10_minutes"][inst_id] for inst_id in sorted_ids])
    hourly = np.stack([data["1_hour"][inst_id] for inst_id in sorted_ids])
    _, ten_epochs = clocks["10_minutes"]
    _, hour_epochs = clocks["1_hour"]
    assert np.all(np.diff(hour_epochs) == 3600)

    # Require every retained hourly observation to also have all six underlying 10-minute observations.
    lo = np.searchsorted(ten_epochs, hour_epochs)
    hi = np.searchsorted(ten_epochs, hour_epochs + 3600)
    eligible = np.isfinite(hourly)
    for col_idx, (left_idx, right_idx) in enumerate(zip(lo, hi, strict=True)):
        eligible[:, col_idx] &= (right_idx - left_idx == 6) & np.isfinite(
            ten_min[:, left_idx:right_idx]
        ).all(axis=1)

    idx_event_start = int(np.searchsorted(hour_epochs, event_start))
    idx_excl = int(np.searchsorted(hour_epochs, prague_epoch("2024-06-04")))
    idx_incl = len(hour_epochs)
    assert idx_event_start == 232 and len(hour_epochs) == 592

    packed: dict[str, np.ndarray] = {}
    for window_name, stop_idx in (("end_exclusive", idx_excl), ("end_inclusive", idx_incl)):
        complete_mask = eligible[:, :stop_idx].all(axis=1)
        packed[f"{window_name}_x"] = hourly[complete_mask, :stop_idx]
        packed[f"{window_name}_ids"] = np.asarray(sorted_ids, dtype=np.int64)[complete_mask]
        packed[f"{window_name}_utc"] = hour_epochs[:stop_idx]

    np.savez_compressed(output, **packed)
    print(
        "Complete hourly institution series:",
        len(packed["end_exclusive_ids"]),
        len(packed["end_inclusive_ids"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parsed = parser.parse_args()
    extract(parsed.archive, parsed.output)
