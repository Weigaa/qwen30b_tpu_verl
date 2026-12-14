#!/usr/bin/env python3
"""Sample aggregate HCCS endpoint bandwidth with npu-smi."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean


TOTAL_RE = re.compile(r"^total\s+([0-9.]+)\s+([0-9.]+)\s*$", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="hccs")
    parser.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--chips", default="0,1")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--duration", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.0)
    parser.add_argument("--watch-log", type=Path)
    parser.add_argument("--watch-regex")
    parser.add_argument("--watch-timeout", type=float, default=7200.0)
    parser.add_argument("--delay-after-marker", type=float, default=0.0)
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def count_marker(path: Path, pattern: re.Pattern[str]) -> int:
    if not path.is_file():
        return 0
    return len(pattern.findall(path.read_text(errors="replace")))


def wait_for_marker(path: Path, expression: str, timeout: float) -> dict:
    pattern = re.compile(expression)
    initial = count_marker(path, pattern)
    offset = path.stat().st_size if path.is_file() else 0
    pending = ""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if path.is_file():
            size = path.stat().st_size
            if size < offset:
                offset = 0
                pending = ""
            if size > offset:
                with path.open("rb") as handle:
                    handle.seek(offset)
                    chunk = handle.read().decode(errors="replace")
                    offset = handle.tell()
                pending += chunk
                if pattern.search(pending):
                    return {
                        "path": str(path),
                        "regex": expression,
                        "initial_count": initial,
                        "observed_count": initial + 1,
                        "wait_s": time.monotonic() - start,
                    }
                pending = pending[-4096:]
        time.sleep(0.2)
    raise TimeoutError(f"marker did not appear within {timeout}s: {expression} in {path}")


def sample_endpoint(card: int, chip: int, duration: int) -> dict:
    command = [
        "npu-smi",
        "info",
        "-t",
        "hccs-bw",
        "-i",
        str(card),
        "-c",
        str(chip),
        "-time",
        str(duration),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=duration + 30,
    )
    match = TOTAL_RE.search(completed.stdout)
    if completed.returncode != 0 or match is None:
        raise RuntimeError(
            f"hccs sample failed card={card} chip={chip} rc={completed.returncode} "
            f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
        )
    return {
        "card": card,
        "chip": chip,
        "tx_gbps": float(match.group(1)),
        "rx_gbps": float(match.group(2)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.samples < 1 or args.duration < 1:
        raise SystemExit("samples and duration must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    watch = None
    if args.watch_log or args.watch_regex:
        if not args.watch_log or not args.watch_regex:
            raise SystemExit("--watch-log and --watch-regex must be provided together")
        watch = wait_for_marker(args.watch_log, args.watch_regex, args.watch_timeout)
        time.sleep(args.delay_after_marker)

    endpoints = [
        (card, chip)
        for card in parse_int_list(args.cards)
        for chip in parse_int_list(args.chips)
    ]
    raw: list[dict] = []
    aggregate: list[dict] = []
    for sample_index in range(1, args.samples + 1):
        started = time.time()
        with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
            futures = {
                executor.submit(sample_endpoint, card, chip, args.duration): (card, chip)
                for card, chip in endpoints
            }
            values = [future.result() for future in as_completed(futures)]
        values.sort(key=lambda row: (row["card"], row["chip"]))
        for row in values:
            raw.append(
                {
                    "label": args.label,
                    "sample": sample_index,
                    "timestamp_unix": started,
                    **row,
                }
            )
        tx = sum(row["tx_gbps"] for row in values)
        rx = sum(row["rx_gbps"] for row in values)
        aggregate.append(
            {
                "label": args.label,
                "sample": sample_index,
                "timestamp_unix": started,
                "endpoint_count": len(values),
                "endpoint_tx_sum_gbps": tx,
                "endpoint_rx_sum_gbps": rx,
                "fabric_bidirectional_gbps": (tx + rx) / 2.0,
            }
        )
        if sample_index < args.samples and args.interval > 0:
            time.sleep(args.interval)

    write_csv(args.output_dir / "hccs_endpoints.csv", raw)
    write_csv(args.output_dir / "hccs_aggregate.csv", aggregate)
    fabric = [row["fabric_bidirectional_gbps"] for row in aggregate]
    summary = {
        "label": args.label,
        "samples": len(aggregate),
        "sample_duration_s": args.duration,
        "endpoint_count": len(endpoints),
        "watch": watch,
        "fabric_bidirectional_gbps_mean": mean(fabric),
        "fabric_bidirectional_gbps_min": min(fabric),
        "fabric_bidirectional_gbps_max": max(fabric),
        "interpretation": (
            "Sum TX and RX over all endpoints, then divide by two so each "
            "directed transfer is not counted once at the source and again at the destination."
        ),
    }
    (args.output_dir / "hccs_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
