#!/usr/bin/env python3
"""Build end-to-end evaluation artifacts from the retained final runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
INPUT_RE = re.compile(rb'^\{"input":\s*("(?:\\.|[^"\\])*")')
TIMESTAMP_RE = re.compile(
    r"(?:(2026)-)?(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:,(\d{3}))?"
)
RESPONSES_PER_STEP = 512
STEPS_PER_EPOCH = 5


@dataclass(frozen=True)
class StepMetric:
    rollout_s: float
    full_s: float
    response_mean: float
    reward: float
    aborted_ratio: float


@dataclass(frozen=True)
class ReleaseStepMetric:
    floor8_rank_s: float = 0.0
    floor4_rank_s: float = 0.0
    floor2_rank_s: float = 0.0

    @property
    def total_rank_s(self) -> float:
        return self.floor8_rank_s + self.floor4_rank_s + self.floor2_rank_s


@dataclass(frozen=True)
class EpochMetric:
    steps: tuple[StepMetric, ...]
    preemptions: int
    ooms: int
    release_steps: tuple[ReleaseStepMetric, ...]

    @property
    def rollout_s(self) -> float:
        return sum(step.rollout_s for step in self.steps)

    @property
    def full_s(self) -> float:
        return sum(step.full_s for step in self.steps)

    @property
    def response_tokens(self) -> float:
        return sum(step.response_mean * RESPONSES_PER_STEP for step in self.steps)

    @property
    def reward(self) -> float:
        return mean(step.reward for step in self.steps)

    @property
    def released_rank_time_s(self) -> float:
        return sum(step.total_rank_s for step in self.release_steps)

    def released_at_floor_s(self, floor: int) -> float:
        field = {
            8: "floor8_rank_s",
            4: "floor4_rank_s",
            2: "floor2_rank_s",
        }[floor]
        return sum(getattr(step, field) for step in self.release_steps)


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    mode: str
    minimum_floor: str
    epochs: tuple[EpochMetric, EpochMetric] | None
    floors: tuple[tuple[int, ...], tuple[int, ...]] | None
    status: str = "Complete"


def extract(pattern: str, line: str, field: str) -> float:
    match = re.search(pattern, line)
    if not match:
        raise ValueError(f"missing {field} in metric line: {line[:180]}")
    return float(match.group(1))


def parse_timestamp(line: str) -> float | None:
    match = TIMESTAMP_RE.search(line)
    if not match:
        return None
    return datetime(
        int(match.group(1) or 2026),
        int(match.group(2)),
        int(match.group(3)),
        int(match.group(4)),
        int(match.group(5)),
        int(match.group(6)),
        microsecond=int(match.group(7) or 0) * 1000,
    ).timestamp()


def parse_released_rank_time_by_step(text: str) -> list[ReleaseStepMetric]:
    rollout_ends = []
    exit_events = []
    for line in text.splitlines():
        timestamp = parse_timestamp(line)
        if timestamp is None:
            continue
        if "rollout_output_time_s:" in line:
            rollout_ends.append(timestamp)
        if "Elastic EP rank exit start:" in line:
            ranks_match = re.search(r"active_ranks=\[([^]]*)\]", line)
            if ranks_match:
                active_ranks = tuple(
                    int(value) for value in re.findall(r"\d+", ranks_match.group(1))
                )
                exit_events.append((timestamp, len(active_ranks), active_ranks))

    released_by_step: list[ReleaseStepMetric] = []
    previous_end = -float("inf")
    for rollout_end in rollout_ends:
        grouped_events: dict[tuple[int, tuple[int, ...]], list[float]] = {}
        for timestamp, width, active_ranks in exit_events:
            if previous_end < timestamp <= rollout_end and width < 16:
                grouped_events.setdefault((width, active_ranks), []).append(timestamp)

        transitions = sorted(
            (max(timestamps), width)
            for (width, _), timestamps in grouped_events.items()
        )
        previous_width = 16
        expected_floors = [8, 4, 2]
        components = {8: 0.0, 4: 0.0, 2: 0.0}
        for timestamp, width in transitions:
            if width >= previous_width:
                continue
            expected_width = expected_floors.pop(0)
            if width != expected_width:
                raise ValueError(
                    f"non-staged shrink transition {previous_width}->{width}; "
                    f"expected target floor {expected_width}"
                )
            components[width] += (previous_width - width) * (
                rollout_end - timestamp
            )
            previous_width = width
        released_by_step.append(
            ReleaseStepMetric(
                floor8_rank_s=components[8],
                floor4_rank_s=components[4],
                floor2_rank_s=components[2],
            )
        )
        previous_end = rollout_end
    return released_by_step


def parse_log(
    path: Path,
) -> tuple[list[StepMetric], int, int, list[ReleaseStepMetric]]:
    text = ANSI_RE.sub("", path.read_text(errors="replace")).replace("\r", "\n")
    rollout = [
        float(value)
        for value in re.findall(r"rollout_output_time_s:\s*(%s)" % FLOAT, text)
    ]
    lines = [line for line in text.splitlines() if re.search(r"(?:^|\s)step:\d+\s+-", line)]
    if len(rollout) != len(lines):
        raise ValueError(
            f"{path}: found {len(rollout)} rollout records and {len(lines)} metric lines"
        )
    steps = []
    for rollout_s, line in zip(rollout, lines, strict=True):
        steps.append(
            StepMetric(
                rollout_s=rollout_s,
                full_s=extract(r"timing_s/step:(%s)" % FLOAT, line, "timing_s/step"),
                response_mean=extract(
                    r"response_length/mean:(%s)" % FLOAT,
                    line,
                    "response_length/mean",
                ),
                reward=extract(r"critic/score/mean:(%s)" % FLOAT, line, "reward"),
                aborted_ratio=extract(
                    r"response/aborted_ratio:(%s)" % FLOAT,
                    line,
                    "response/aborted_ratio",
                ),
            )
        )
    preemptions = len(re.findall(r"Preempting request", text))
    # vLLM emits this advisory once per rank when graph mode starts. It names
    # OOM as a possible risk, but is not an observed allocation failure.
    fault_text = "\n".join(
        line
        for line in text.splitlines()
        if "capturing too many batch sizes can lead to OOM" not in line
    )
    ooms = len(
        re.findall(
            r"(?:Memory_Allocation_Failure|OutOfMemoryError|\bOOM\b)",
            fault_text,
            flags=re.IGNORECASE,
        )
    )
    released_by_step = parse_released_rank_time_by_step(text)
    if len(released_by_step) != len(steps):
        raise ValueError(
            f"{path}: found {len(released_by_step)} release records for {len(steps)} steps"
        )
    return steps, preemptions, ooms, released_by_step


def make_epoch(
    steps: list[StepMetric],
    released_by_step: list[ReleaseStepMetric],
    start: int,
    preemptions: int,
    ooms: int,
) -> EpochMetric:
    selected = tuple(steps[start : start + STEPS_PER_EPOCH])
    if len(selected) != STEPS_PER_EPOCH:
        raise ValueError(f"expected five steps at offset {start}")
    return EpochMetric(
        selected,
        preemptions,
        ooms,
        tuple(released_by_step[start : start + STEPS_PER_EPOCH]),
    )


def one_log_epoch(path: Path) -> EpochMetric:
    steps, preemptions, ooms, released_by_step = parse_log(path)
    if len(steps) != STEPS_PER_EPOCH:
        raise ValueError(f"{path}: expected five completed steps, found {len(steps)}")
    return make_epoch(steps, released_by_step, 0, preemptions, ooms)


def parse_floors(path: Path) -> tuple[int, ...]:
    plan = json.loads(path.read_text())
    if not isinstance(plan, list) or len(plan) != STEPS_PER_EPOCH:
        raise ValueError(f"{path}: expected a five-step plan")
    return tuple(int(step["selected_floor"]) for step in plan)


def load_variants(root: Path) -> list[Variant]:
    vanilla_log = root / (
        "mode0_no_shrink_baseline_full3_gpu_memory_09/logs/"
        "wjqwen30b-a3b-record_graph_save4eagle3_20260716095740.txt"
    )
    (
        vanilla_steps,
        vanilla_preemptions,
        vanilla_ooms,
        vanilla_released_by_step,
    ) = parse_log(vanilla_log)
    if len(vanilla_steps) != 15:
        raise ValueError(f"{vanilla_log}: expected 15 completed steps")

    variants = [
        Variant(
            key="vanilla",
            label="Vanilla",
            mode="Full world",
            minimum_floor="16",
            epochs=(
                make_epoch(
                    vanilla_steps,
                    vanilla_released_by_step,
                    5,
                    vanilla_preemptions,
                    vanilla_ooms,
                ),
                make_epoch(
                    vanilla_steps,
                    vanilla_released_by_step,
                    10,
                    vanilla_preemptions,
                    vanilla_ooms,
                ),
            ),
            floors=((16,) * 5, (16,) * 5),
        )
    ]

    specs = [
        (
            "lengthsort",
            "LengthSort",
            "Full world",
            "16",
            "baseline_lengthsort_noguard_reuse_epoch0_2epoch_20260717T012933Z",
            "mode0_lengthsort",
        ),
        (
            "fixed4",
            "FixedFloor",
            "Natural",
            "4",
            "baseline_kvsafe_fixed4_tailguard_reuse_epoch0_2epoch",
            "mode1_natural",
        ),
        (
            "minskew",
            "MinSkew",
            "Natural",
            "2",
            "baseline_minskew_floor2_tailguard_reuse_epoch0_2epoch",
            "mode1_natural",
        ),
        (
            "ada_n_f4",
            "AdaFloor-N F4",
            "Natural",
            "4",
            "mode1_dynamic_length_aware_adaptive_floor4_natural_tailguard_full3",
            "mode1_natural",
        ),
        (
            "ada_n_f2",
            "AdaFloor-N F2",
            "Natural",
            "2",
            "mode1_dynamic_length_aware_adaptive_floor2_natural_tailguard_reuse_epoch0_2epoch",
            "mode1_natural",
        ),
        (
            "ada_p_f4",
            "AdaFloor-P F4",
            "Planned",
            "4",
            "mode1_dynamic_length_aware_adaptive_floor4_planned_tailguard_full3",
            "mode1_planned",
        ),
    ]
    for key, label, mode_name, floor, directory, epoch_mode in specs:
        epochs = []
        floors = []
        for epoch in (1, 2):
            epoch_root = root / directory / f"epoch_{epoch:03d}_{epoch_mode}"
            logs = list((epoch_root / "logs").glob("*.txt"))
            if key == "ada_n_f2":
                timestamp = "20260708112959" if epoch == 1 else "20260708131212"
                logs = [path for path in logs if timestamp in path.name]
            if len(logs) != 1:
                raise ValueError(f"{epoch_root}: expected one selected log, found {len(logs)}")
            epochs.append(one_log_epoch(logs[0]))
            floors.append(
                parse_floors(epoch_root / "oracle/length_sorted_rank_plan_summary.json")
            )
        variants.append(
            Variant(
                key=key,
                label=label,
                mode=mode_name,
                minimum_floor=floor,
                epochs=(epochs[0], epochs[1]),
                floors=(floors[0], floors[1]),
            )
        )

    variants.append(
        Variant(
            key="ada_p_f2",
            label="AdaFloor-P F2",
            mode="Planned",
            minimum_floor="2",
            epochs=None,
            floors=None,
            status="Infeasible before KV allocation",
        )
    )
    return variants


def rollout_files(root: Path, variant: Variant, epoch: int) -> list[Path]:
    if variant.key == "vanilla":
        start = 6 if epoch == 1 else 11
        return [
            root / f"mode0_no_shrink_baseline_full3_gpu_memory_09/rollout_data/{step}.jsonl"
            for step in range(start, start + STEPS_PER_EPOCH)
        ]
    directory_and_mode = {
        "lengthsort": (
            "baseline_lengthsort_noguard_reuse_epoch0_2epoch_20260717T012933Z",
            "mode0_lengthsort",
        ),
        "fixed4": ("baseline_kvsafe_fixed4_tailguard_reuse_epoch0_2epoch", "mode1_natural"),
        "minskew": ("baseline_minskew_floor2_tailguard_reuse_epoch0_2epoch", "mode1_natural"),
        "ada_n_f4": (
            "mode1_dynamic_length_aware_adaptive_floor4_natural_tailguard_full3",
            "mode1_natural",
        ),
        "ada_n_f2": (
            "mode1_dynamic_length_aware_adaptive_floor2_natural_tailguard_reuse_epoch0_2epoch",
            "mode1_natural",
        ),
        "ada_p_f4": (
            "mode1_dynamic_length_aware_adaptive_floor4_planned_tailguard_full3",
            "mode1_planned",
        ),
    }
    directory, mode = directory_and_mode[variant.key]
    data_root = root / directory / f"epoch_{epoch:03d}_{mode}/rollout_data"
    return [data_root / f"{step}.jsonl" for step in range(1, STEPS_PER_EPOCH + 1)]


def prompt_hash(paths: list[Path]) -> str:
    prompts = []
    for path in paths:
        with path.open("rb") as handle:
            for line in handle:
                match = INPUT_RE.match(line)
                if not match:
                    raise ValueError(f"{path}: rollout record has no leading input field")
                prompts.append(match.group(1))
    if len(prompts) != 2560 or len(set(prompts)) != 160:
        raise ValueError(
            f"unexpected epoch workload: records={len(prompts)}, prompts={len(set(prompts))}"
        )
    return hashlib.sha256(b"\0".join(sorted(prompts))).hexdigest()


def validate_prompt_sets(root: Path, variants: list[Variant]) -> str:
    hashes = {
        prompt_hash(rollout_files(root, variant, epoch))
        for variant in variants
        if variant.epochs is not None
        for epoch in (1, 2)
    }
    if len(hashes) != 1:
        raise ValueError(f"policies use different prompt multisets: {sorted(hashes)}")
    return hashes.pop()


def aggregate(variant: Variant, vanilla_rollout: float, vanilla_full: float) -> dict[str, object]:
    if variant.epochs is None:
        return {
            "policy": variant.label,
            "mode": variant.mode,
            "minimum_floor": variant.minimum_floor,
            "status": variant.status,
            "epoch_1_floors": "N/A",
            "epoch_2_floors": "N/A",
        }
    rollout = mean(epoch.rollout_s for epoch in variant.epochs)
    full = mean(epoch.full_s for epoch in variant.epochs)
    tokens = mean(epoch.response_tokens for epoch in variant.epochs)
    return {
        "policy": variant.label,
        "mode": variant.mode,
        "minimum_floor": variant.minimum_floor,
        "status": variant.status,
        "epoch_1_floors": "/".join(str(value) for value in variant.floors[0]),
        "epoch_2_floors": "/".join(str(value) for value in variant.floors[1]),
        "epoch_1_rollout_s": variant.epochs[0].rollout_s,
        "epoch_2_rollout_s": variant.epochs[1].rollout_s,
        "mean_rollout_s": rollout,
        "rollout_reduction_vs_vanilla_pct": 100.0 * (vanilla_rollout - rollout) / vanilla_rollout,
        "rollout_speedup_vs_vanilla": vanilla_rollout / rollout,
        "mean_full_step_time_s": full,
        "full_step_reduction_vs_vanilla_pct": 100.0 * (vanilla_full - full) / vanilla_full,
        "mean_response_tokens_per_epoch": tokens,
        "output_throughput_tokens_s": tokens / rollout,
        "epoch_1_released_rank_time_s": variant.epochs[0].released_rank_time_s,
        "epoch_2_released_rank_time_s": variant.epochs[1].released_rank_time_s,
        "mean_released_rank_time_s": mean(
            epoch.released_rank_time_s for epoch in variant.epochs
        ),
        "mean_floor8_release_rank_time_s": mean(
            epoch.released_at_floor_s(8) for epoch in variant.epochs
        ),
        "mean_floor4_release_rank_time_s": mean(
            epoch.released_at_floor_s(4) for epoch in variant.epochs
        ),
        "mean_floor2_release_rank_time_s": mean(
            epoch.released_at_floor_s(2) for epoch in variant.epochs
        ),
        "mean_reward": mean(epoch.reward for epoch in variant.epochs),
        "logged_preemptions": sum(epoch.preemptions for epoch in variant.epochs),
        "logged_ooms": sum(epoch.ooms for epoch in variant.epochs),
        "max_aborted_ratio": max(
            step.aborted_ratio for epoch in variant.epochs for step in epoch.steps
        ),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0])
    for row in rows[1:]:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_release_breakdown(path: Path, variants: list[Variant]) -> None:
    rows = []
    for variant in variants:
        if variant.epochs is None:
            continue
        assert variant.floors is not None
        for epoch_index, epoch in enumerate(variant.epochs, start=1):
            for step_index, release in enumerate(epoch.release_steps, start=1):
                total = release.total_rank_s
                selected_floor = variant.floors[epoch_index - 1][step_index - 1]
                component_sum = (
                    release.floor8_rank_s
                    + release.floor4_rank_s
                    + release.floor2_rank_s
                )
                if abs(total - component_sum) > 1e-6:
                    raise ValueError(
                        f"release component mismatch for {variant.label} "
                        f"epoch={epoch_index} step={step_index}"
                    )
                if selected_floor == 16 and total > 0:
                    raise ValueError(
                        f"release recorded for full-world step in {variant.label} "
                        f"epoch={epoch_index} step={step_index}"
                    )
                if selected_floor >= 8 and (
                    release.floor4_rank_s > 0 or release.floor2_rank_s > 0
                ):
                    raise ValueError(
                        f"release exceeds selected floor for {variant.label} "
                        f"epoch={epoch_index} step={step_index} floor={selected_floor}"
                    )
                if selected_floor >= 4 and release.floor2_rank_s > 0:
                    raise ValueError(
                        f"floor2 release exceeds selected floor for {variant.label} "
                        f"epoch={epoch_index} step={step_index} floor={selected_floor}"
                    )
                rows.append(
                    {
                        "policy": variant.label,
                        "epoch": epoch_index,
                        "step": step_index,
                        "selected_floor": selected_floor,
                        "floor8_remaining_rollout_s": release.floor8_rank_s / 8.0,
                        "floor4_remaining_rollout_s": release.floor4_rank_s / 4.0,
                        "floor2_remaining_rollout_s": release.floor2_rank_s / 2.0,
                        "floor8_release_rank_time_s": release.floor8_rank_s,
                        "floor4_release_rank_time_s": release.floor4_rank_s,
                        "floor2_release_rank_time_s": release.floor2_rank_s,
                        "total_released_rank_time_s": total,
                    }
                )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def floor_text(row: dict[str, object]) -> str:
    if row["status"] != "Complete":
        return "N/A"
    first = str(row["epoch_1_floors"])
    second = str(row["epoch_2_floors"])
    if first == second:
        return first
    first_values = first.split("/")
    second_values = second.split("/")
    if len(first_values) == len(second_values):
        changed = [index for index, values in enumerate(zip(first_values, second_values)) if values[0] != values[1]]
        if len(changed) == 1:
            index = changed[0]
            first_values[index] = f"({first_values[index]},{second_values[index]})"
            return "/".join(first_values)
    return f"{first} / {second}"


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{End-to-end results over epochs 1 and 2. Times and output statistics are arithmetic means over the two sequential epochs. Released rank-time is reconstructed from observed rank exits. Parenthesized floor values report the epoch 1 and epoch 2 choices when they differ.}",
        r"  \label{tab:e2e_headline}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.2pt}",
        r"  \begin{tabular}{llrrrrrrr}",
        r"    \toprule",
        r"    Policy & Floors & Rollout & Reduction & Resp. Tok. & Throughput & Released & Reward & Preempt. \\",
        r"           &        & (s)     & vs. Vanilla & (M/epoch) & (tok./s)   & (rank-s) &        &          \\",
        r"    \midrule",
    ]
    for row in rows:
        if row["status"] != "Complete":
            lines.append(
                f"    {row['policy']} & N/A & N/A & N/A & N/A & N/A & N/A & N/A & N/A \\\\"
            )
            continue
        reduction = float(row["rollout_reduction_vs_vanilla_pct"])
        reduction_text = "--" if row["policy"] == "Vanilla" else f"{reduction:.2f}\\%"
        lines.append(
            "    {} & {} & {:.1f} & {} & {:.3f} & {:.1f} & {:.1f} & {:.4f} & {} \\\\".format(
                row["policy"],
                floor_text(row),
                float(row["mean_rollout_s"]),
                reduction_text,
                float(row["mean_response_tokens_per_epoch"]) / 1e6,
                float(row["output_throughput_tokens_s"]),
                float(row["mean_released_rank_time_s"]),
                float(row["mean_reward"]),
                int(row["logged_preemptions"]),
            )
        )
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"  \vspace{2pt}",
            r"  \parbox{0.98\textwidth}{\scriptsize AdaFloor-N and AdaFloor-P denote Natural and Planned group lifecycles. Planner floor2 is omitted from the numerical comparison because full group precreation and dispatcher warmup exhaust HBM before KV-cache allocation. All completed runs have zero aborted responses and zero OOMs.}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def load_repetition_plot_rows(repetition_dir: Path) -> list[dict[str, object]]:
    policy_order = (
        "vanilla",
        "lengthsort",
        "lengthsort_guard",
        "fixed4",
        "minskew",
        "natural_f4",
        "natural_f2",
        "planned_f4",
    )
    aggregate_rows: dict[tuple[str, str], dict[str, str]] = {}
    with (repetition_dir / "aggregate.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            aggregate_rows[(row["policy"], row["metric"])] = row
    with (repetition_dir / "raw_trials.csv").open(newline="") as handle:
        trial_rows = list(csv.DictReader(handle))

    stage_samples: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    with (repetition_dir / "raw_epochs.csv").open(newline="") as handle:
        raw_epochs = list(csv.DictReader(handle))
    for row in raw_epochs:
        policy = row["policy"]
        if policy not in policy_order:
            continue
        log_paths = sorted((Path(row["epoch_dir"]) / "logs").glob("*.txt"))
        if len(log_paths) != 1:
            raise ValueError(
                f"{row['epoch_dir']}: expected one retained log, found {len(log_paths)}"
            )
        _steps, _preemptions, _ooms, release_steps = parse_log(log_paths[0])
        stage_samples.setdefault((row["trial_seed"], policy), []).append(
            (
                sum(step.floor8_rank_s for step in release_steps),
                sum(step.floor4_rank_s for step in release_steps),
                sum(step.floor2_rank_s for step in release_steps),
            )
        )

    rows: list[dict[str, object]] = []
    labels = {
        "vanilla": "Vanilla",
        "lengthsort": "LengthSort",
        "lengthsort_guard": "LengthSort + TailGuard",
        "fixed4": "FixedFloor",
        "minskew": "MinSkew",
        "natural_f4": "AdaFloor-N F4",
        "natural_f2": "AdaFloor-N F2",
        "planned_f4": "AdaFloor-P F4",
    }
    floor_texts = {
        "vanilla": "16/16/16/16/16",
        "lengthsort": "16/16/16/16/16",
        "lengthsort_guard": "16/16/16/16/16",
        "fixed4": "4/4/4/4/4",
        "minskew": "2/2/4/4/(8,16)",
        "natural_f4": "4/4/4/4/16",
        "natural_f2": "2/2/4/4/16",
        "planned_f4": "4/4/8/8/16",
    }
    for policy in policy_order:
        rollout = aggregate_rows[(policy, "mean_epoch_rollout_s")]
        released = aggregate_rows[(policy, "mean_released_rank_s")]
        if int(rollout["n"]) != 3 or int(released["n"]) != 3:
            raise ValueError(f"{policy}: expected three independent repetitions")

        per_seed_stages = []
        for trial_seed in ("0", "2", "3"):
            epoch_stages = stage_samples.get((trial_seed, policy), [])
            if len(epoch_stages) != 2:
                raise ValueError(
                    f"{policy} seed={trial_seed}: expected two completed epochs, "
                    f"found {len(epoch_stages)}"
                )
            per_seed_stages.append(
                tuple(mean(epoch[index] for epoch in epoch_stages) for index in range(3))
            )
        stage_means = tuple(
            mean(seed_stages[index] for seed_stages in per_seed_stages)
            for index in range(3)
        )
        expected_release = float(released["mean"])
        if abs(sum(stage_means) - expected_release) > 1e-5:
            raise ValueError(
                f"{policy}: release breakdown {sum(stage_means)} does not match "
                f"aggregate {expected_release}"
            )
        rows.append(
            {
                "policy": policy,
                "label": labels[policy],
                "floors": floor_texts[policy],
                "mean_rollout_s": float(rollout["mean"]),
                "std_rollout_s": float(rollout["std"]),
                "mean_generated_tokens": float(
                    aggregate_rows[(policy, "mean_generated_tokens")]["mean"]
                ),
                "mean_throughput_tokens_s": float(
                    aggregate_rows[(policy, "work_normalized_tokens_s")]["mean"]
                ),
                "mean_reward": float(
                    aggregate_rows[(policy, "mean_reward")]["mean"]
                ),
                "mean_released_rank_time_s": expected_release,
                "std_released_rank_time_s": float(released["std"]),
                "mean_floor8_release_rank_time_s": stage_means[0],
                "mean_floor4_release_rank_time_s": stage_means[1],
                "mean_floor2_release_rank_time_s": stage_means[2],
                "preemptions": sum(
                    int(row["preemptions"])
                    for row in trial_rows
                    if row["policy"] == policy
                ),
            }
        )
    vanilla_rollout = float(rows[0]["mean_rollout_s"])
    for row in rows:
        rollout_value = float(row["mean_rollout_s"])
        row["reduction_vs_vanilla_pct"] = (
            100.0 * (vanilla_rollout - rollout_value) / vanilla_rollout
        )
    return rows


def write_repetition_plot_csv(
    path: Path, rows: list[dict[str, object]]
) -> None:
    write_csv(path, rows)


def write_repetition_table(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{End-to-end results over three independent seeds. Each seed first averages epochs 1 and 2. Released rank-time is reconstructed from observed coordinated rank exits.}",
        r"  \label{tab:e2e_headline}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.2pt}",
        r"  \begin{tabular}{llrrrrrrr}",
        r"    \toprule",
        r"    Policy & Floors & Rollout & Reduction & Resp. Tok. & Throughput & Released & Reward & Preempt. \\",
        r"           &        & (s)     & vs. Vanilla & (M/epoch) & (tok./s)   & (rank-s) &        &          \\",
        r"    \midrule",
    ]
    for row in rows:
        reduction = float(row["reduction_vs_vanilla_pct"])
        reduction_text = "--" if row["policy"] == "vanilla" else f"{reduction:.2f}\\%"
        lines.append(
            "    {} & {} & {:.1f} & {} & {:.3f} & {:.1f} & {:.1f} & {:.4f} & {} \\\\".format(
                row["label"],
                row["floors"],
                float(row["mean_rollout_s"]),
                reduction_text,
                float(row["mean_generated_tokens"]) / 1e6,
                float(row["mean_throughput_tokens_s"]),
                float(row["mean_released_rank_time_s"]),
                float(row["mean_reward"]),
                int(row["preemptions"]),
            )
        )
    lines.extend(
        [
            r"    AdaFloor-P F2 & N/A & N/A & N/A & N/A & N/A & N/A & N/A & N/A \\",
            r"    \bottomrule",
            r"  \end{tabular}",
            r"  \vspace{2pt}",
            r"  \parbox{0.98\textwidth}{\scriptsize AdaFloor-N and AdaFloor-P denote Natural and Planned group lifecycles. Planned floor2 is omitted because group precreation and dispatcher warmup exhaust HBM before KV-cache allocation. All completed runs have zero aborted responses and zero OOMs.}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def plot(path_pdf: Path, path_png: Path, measured_rows: list[dict[str, object]]) -> None:
    labels = [
        "Vanilla\nF16",
        "LS\nF16",
        "LS\n+TG",
        "Fixed\nF4",
        "Min\nSkew",
        "Ada-N\nF4",
        "Ada-N\nF2",
        "Ada-P\nF4",
        "Ada-P\nF2",
    ]
    colors = [
        "#666666",
        "#4C78A8",
        "#7A6BB1",
        "#F2A541",
        "#2A9D8F",
        "#59A14F",
        "#20732A",
        "#8E6C8A",
        "#D8D8D8",
    ]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (ax_time, ax_throughput) = plt.subplots(1, 2, figsize=(7.05, 2.62))
    x = np.arange(len(labels))
    measured_count = len(measured_rows)
    infeasible_index = measured_count
    if len(labels) != measured_count + 1:
        raise ValueError(
            f"expected one infeasible label after {measured_count} measured policies"
        )
    width = 0.68
    rollout = [float(row["mean_rollout_s"]) for row in measured_rows]
    rollout_std = [float(row["std_rollout_s"]) for row in measured_rows]
    vanilla_rollout = rollout[0]
    released = [float(row["mean_released_rank_time_s"]) for row in measured_rows]
    released_std = [
        float(row["std_released_rank_time_s"]) for row in measured_rows
    ]
    released_floor8 = [
        float(row["mean_floor8_release_rank_time_s"]) for row in measured_rows
    ]
    released_floor4 = [
        float(row["mean_floor4_release_rank_time_s"]) for row in measured_rows
    ]
    released_floor2 = [
        float(row["mean_floor2_release_rank_time_s"]) for row in measured_rows
    ]
    rollout_by_policy = {
        str(row["policy"]): float(row["mean_rollout_s"])
        for row in measured_rows
    }
    ax_time.bar(
        x[:measured_count],
        rollout,
        width=width,
        color=colors[:measured_count],
        edgecolor="white",
        linewidth=0.5,
        yerr=rollout_std,
        capsize=2.8,
        error_kw={"ecolor": "#222222", "elinewidth": 0.8, "capthick": 0.8},
    )
    ax_throughput.bar(
        x[:measured_count],
        released_floor8,
        width=width,
        color="#4C78A8",
        edgecolor="#303030",
        linewidth=0.45,
        hatch="//",
        label=r"$16\rightarrow8$",
    )
    ax_throughput.bar(
        x[:measured_count],
        released_floor4,
        width=width,
        bottom=released_floor8,
        color="#F2A541",
        edgecolor="#303030",
        linewidth=0.45,
        hatch="..",
        label=r"$8\rightarrow4$",
    )
    ax_throughput.bar(
        x[:measured_count],
        released_floor2,
        width=width,
        bottom=np.array(released_floor8) + np.array(released_floor4),
        color="#2A9D8F",
        edgecolor="#303030",
        linewidth=0.45,
        hatch="xx",
        label=r"$4\rightarrow2$",
    )
    ax_throughput.errorbar(
        x[:measured_count],
        released,
        yerr=released_std,
        fmt="none",
        ecolor="#222222",
        elinewidth=0.8,
        capsize=2.8,
        capthick=0.8,
        zorder=4,
    )
    for axis in (ax_time, ax_throughput):
        axis.bar(
            x[infeasible_index],
            0,
            width=width,
            color=colors[infeasible_index],
            edgecolor="#888888",
            hatch="///",
            linewidth=0.7,
        )
        axis.plot(
            x[infeasible_index],
            axis.get_ylim()[1] * 0.04,
            marker="x",
            color="#9E2A2B",
            markersize=5,
        )
        axis.text(
            x[infeasible_index],
            axis.get_ylim()[1] * 0.11,
            "Infeasible",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=6.5,
            color="#9E2A2B",
        )
        axis.set_xticks(x, labels)
        axis.grid(axis="y", color="#d0d0d0", linewidth=0.45, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    for index, row in enumerate(measured_rows):
        if index > 0:
            reduction = 100.0 * (vanilla_rollout - rollout[index]) / vanilla_rollout
            annotation = f"-{reduction:.1f}%"
            ax_time.text(
                index,
                rollout[index] + rollout_std[index] + 90,
                annotation,
                ha="center",
                va="bottom",
                fontsize=6.1,
            )
            if float(row["mean_released_rank_time_s"]) > 0:
                ax_throughput.text(
                    index,
                    released[index] + released_std[index] + 210,
                    f"{float(row['mean_released_rank_time_s']) / 1000.0:.2f}k",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )

    policy_index = {
        str(row["policy"]): index for index, row in enumerate(measured_rows)
    }
    guard_index = policy_index["lengthsort_guard"]
    planned_index = policy_index["planned_f4"]
    guard_rollout = rollout_by_policy["lengthsort_guard"]
    guard_reduction = 100.0 * (
        guard_rollout - rollout[planned_index]
    ) / guard_rollout
    comparison_y = 5450
    ax_time.plot(
        [guard_index, guard_index, planned_index, planned_index],
        [comparison_y - 70, comparison_y, comparison_y, comparison_y - 70],
        color="#222222",
        linewidth=0.65,
    )
    ax_time.text(
        (guard_index + planned_index) / 2.0,
        comparison_y + 35,
        f"{guard_reduction:.2f}% vs TG",
        ha="center",
        va="bottom",
        fontsize=6.0,
    )

    ax_time.set_ylim(0, 6800)
    ax_time.set_ylabel("Epoch Rollout Time (s)")
    ax_time.set_title("(a) Rollout Critical Path", loc="left", fontweight="bold")
    ax_throughput.set_ylim(0, 12000)
    ax_throughput.set_ylabel("Released Rank-Time (rank-s)")
    ax_throughput.set_title("(b) Released Rank-Time", loc="left", fontweight="bold")
    ax_throughput.legend(
        loc="upper left",
        ncol=1,
        frameon=False,
        fontsize=6.8,
        handlelength=1.1,
        borderaxespad=0.7,
        labelspacing=0.35,
    )
    fig.tight_layout(w_pad=1.7, pad=0.45)
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="qwen3_shrink_aware result root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--repetition-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "existing_e2e_repetitions_20260729"
        ),
        help="three-seed repetition summary used by the headline figure",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    variants = load_variants(args.root)
    prompt_set = validate_prompt_sets(args.root, variants)
    (args.output_dir / "e2e_prompt_set.sha256").write_text(
        f"{prompt_set}  matched_epoch_prompt_multiset\n"
    )
    repetition_rows = load_repetition_plot_rows(args.repetition_dir)
    write_repetition_plot_csv(
        args.output_dir / "e2e_performance_metrics.csv", repetition_rows
    )
    write_repetition_plot_csv(
        args.output_dir / "e2e_release_area_breakdown.csv", repetition_rows
    )
    write_repetition_table(
        args.output_dir / "e2e_performance_table.tex", repetition_rows
    )
    write_repetition_plot_csv(
        args.output_dir / "e2e_repetition_plot_metrics.csv", repetition_rows
    )
    plot(
        figure_dir / "fig_e2e.pdf",
        figure_dir / "fig_e2e.png",
        repetition_rows,
    )


if __name__ == "__main__":
    main()
