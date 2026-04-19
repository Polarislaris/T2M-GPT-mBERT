#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def classify_regime(mbert_row: Dict[str, str], run_name: str) -> str:
    tokens = " ".join([
        str(mbert_row.get("proj_ckpt", "")),
        str(mbert_row.get("out_dir", "")),
        run_name,
    ]).lower()

    if "last2" in tokens or "mbert_last2" in tokens:
        return "mBERT+projection"
    if "mbert_proj" in tokens:
        return "projection-only"
    return "unknown"


def parse_summary_csv(path: str) -> Optional[Dict[str, object]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_method: Dict[str, Dict[str, str]] = {}
    for row in rows:
        method = str(row.get("method", "")).strip().lower()
        status = str(row.get("status", "")).strip().lower()
        if method in {"clip", "mbert"} and status == "ok":
            by_method[method] = row

    if "clip" not in by_method or "mbert" not in by_method:
        return None

    clip_row = by_method["clip"]
    mbert_row = by_method["mbert"]

    run_name = os.path.basename(os.path.dirname(path))
    regime = classify_regime(mbert_row, run_name)

    rec: Dict[str, object] = {
        "run_name": run_name,
        "summary_csv": path,
        "dataset_csv": mbert_row.get("dataset_csv", ""),
        "regime": regime,
        "num_pairs_success": int(to_float(mbert_row.get("num_pairs_success", 0))),
        "num_pairs_failed": int(to_float(mbert_row.get("num_pairs_failed", 0))),
        "text_pair_cos_clip": to_float(clip_row.get("text_pair_cos_mean", 0.0)),
        "text_pair_cos_mbert": to_float(mbert_row.get("text_pair_cos_mean", 0.0)),
        "motion_pair_cos_clip": to_float(clip_row.get("motion_pair_cos_mean", 0.0)),
        "motion_pair_cos_mbert": to_float(mbert_row.get("motion_pair_cos_mean", 0.0)),
        "motion_pair_mse_clip": to_float(clip_row.get("motion_pair_mse_mean", 0.0)),
        "motion_pair_mse_mbert": to_float(mbert_row.get("motion_pair_mse_mean", 0.0)),
        "frame_gap_clip": to_float(clip_row.get("frame_gap_mean", 0.0)),
        "frame_gap_mbert": to_float(mbert_row.get("frame_gap_mean", 0.0)),
    }

    rec["delta_text_cos"] = rec["text_pair_cos_mbert"] - rec["text_pair_cos_clip"]
    rec["delta_motion_cos"] = rec["motion_pair_cos_mbert"] - rec["motion_pair_cos_clip"]
    rec["delta_motion_mse_improve"] = rec["motion_pair_mse_clip"] - rec["motion_pair_mse_mbert"]
    rec["delta_frame_gap_improve"] = rec["frame_gap_clip"] - rec["frame_gap_mbert"]

    rec["en_xyz_cos_clip"] = to_float(mbert_row.get("gt_ref_clip_en_xyz_cos_mean", 0.0))
    rec["en_xyz_cos_mbert"] = to_float(mbert_row.get("gt_ref_mbert_en_xyz_cos_mean", 0.0))
    rec["en_xyz_mse_clip"] = to_float(mbert_row.get("gt_ref_clip_en_xyz_mse_mean", 0.0))
    rec["en_xyz_mse_mbert"] = to_float(mbert_row.get("gt_ref_mbert_en_xyz_mse_mean", 0.0))
    rec["en_gap_clip"] = to_float(mbert_row.get("gt_ref_clip_en_frame_gap_mean", 0.0))
    rec["en_gap_mbert"] = to_float(mbert_row.get("gt_ref_mbert_en_frame_gap_mean", 0.0))

    rec["zh_xyz_cos_clip"] = to_float(mbert_row.get("gt_ref_clip_zh_xyz_cos_mean", 0.0))
    rec["zh_xyz_cos_mbert"] = to_float(mbert_row.get("gt_ref_mbert_zh_xyz_cos_mean", 0.0))
    rec["zh_xyz_mse_clip"] = to_float(mbert_row.get("gt_ref_clip_zh_xyz_mse_mean", 0.0))
    rec["zh_xyz_mse_mbert"] = to_float(mbert_row.get("gt_ref_mbert_zh_xyz_mse_mean", 0.0))
    rec["zh_gap_clip"] = to_float(mbert_row.get("gt_ref_clip_zh_frame_gap_mean", 0.0))
    rec["zh_gap_mbert"] = to_float(mbert_row.get("gt_ref_mbert_zh_frame_gap_mean", 0.0))

    rec["delta_en_cos"] = rec["en_xyz_cos_mbert"] - rec["en_xyz_cos_clip"]
    rec["delta_en_mse_improve"] = rec["en_xyz_mse_clip"] - rec["en_xyz_mse_mbert"]
    rec["delta_en_gap_improve"] = rec["en_gap_clip"] - rec["en_gap_mbert"]

    rec["delta_zh_cos"] = rec["zh_xyz_cos_mbert"] - rec["zh_xyz_cos_clip"]
    rec["delta_zh_mse_improve"] = rec["zh_xyz_mse_clip"] - rec["zh_xyz_mse_mbert"]
    rec["delta_zh_gap_improve"] = rec["zh_gap_clip"] - rec["zh_gap_mbert"]

    return rec


def collect_records(eval_root: str) -> Dict[str, object]:
    all_csv = sorted(glob.glob(os.path.join(eval_root, "**", "*.csv"), recursive=True))
    summary_csv = [p for p in all_csv if os.path.basename(p) == "evaluation_summary.csv"]

    records: List[Dict[str, object]] = []
    for path in summary_csv:
        rec = parse_summary_csv(path)
        if rec is not None:
            records.append(rec)

    records.sort(key=lambda x: str(x["run_name"]))
    return {
        "all_csv": all_csv,
        "summary_csv": summary_csv,
        "records": records,
    }


def write_detail_csv(records: List[Dict[str, object]], out_path: str) -> None:
    if not records:
        return

    fieldnames = [
        "run_name",
        "regime",
        "summary_csv",
        "dataset_csv",
        "num_pairs_success",
        "num_pairs_failed",
        "delta_text_cos",
        "delta_motion_cos",
        "delta_motion_mse_improve",
        "delta_frame_gap_improve",
        "delta_en_cos",
        "delta_en_mse_improve",
        "delta_en_gap_improve",
        "delta_zh_cos",
        "delta_zh_mse_improve",
        "delta_zh_gap_improve",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_regime_summary_csv(records: List[Dict[str, object]], out_path: str) -> None:
    if not records:
        return

    metrics = [
        "delta_text_cos",
        "delta_motion_cos",
        "delta_motion_mse_improve",
        "delta_frame_gap_improve",
        "delta_en_cos",
        "delta_en_mse_improve",
        "delta_en_gap_improve",
        "delta_zh_cos",
        "delta_zh_mse_improve",
        "delta_zh_gap_improve",
    ]

    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in records:
        grouped[str(row["regime"])].append(row)

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["regime", "run_count"] + metrics
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for regime in sorted(grouped.keys()):
            runs = grouped[regime]
            row = {"regime": regime, "run_count": len(runs)}
            for m in metrics:
                row[m] = mean([float(r[m]) for r in runs])
            writer.writerow(row)


def save_overall_by_run_plot(records: List[Dict[str, object]], out_path: str) -> None:
    if not records:
        return

    labels = [str(r["run_name"]) for r in records]
    x = np.arange(len(records))
    width = 0.2

    metrics = [
        ("delta_text_cos", "Text cos (mBERT-CLIP)"),
        ("delta_motion_cos", "Motion cos (mBERT-CLIP)"),
        ("delta_motion_mse_improve", "Motion MSE improve (CLIP-mBERT)"),
        ("delta_frame_gap_improve", "Frame gap improve (CLIP-mBERT)"),
    ]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (key, title) in enumerate(metrics):
        values = [float(r[key]) for r in records]
        ax.bar(x + (i - 1.5) * width, values, width=width, label=title)

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Delta / Improvement")
    ax.set_title("mBERT vs CLIP Overall Delta By Run")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_language_regime_plot(records: List[Dict[str, object]], lang: str, out_path: str) -> None:
    if not records:
        return

    if lang == "en":
        metrics = [
            ("delta_en_cos", "Cos delta (mBERT-CLIP)"),
            ("delta_en_mse_improve", "MSE improve (CLIP-mBERT)"),
            ("delta_en_gap_improve", "Frame gap improve (CLIP-mBERT)"),
        ]
        title = "English GT Metrics Delta By Regime"
    else:
        metrics = [
            ("delta_zh_cos", "Cos delta (mBERT-CLIP)"),
            ("delta_zh_mse_improve", "MSE improve (CLIP-mBERT)"),
            ("delta_zh_gap_improve", "Frame gap improve (CLIP-mBERT)"),
        ]
        title = "Chinese GT Metrics Delta By Regime"

    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in records:
        grouped[str(row["regime"])].append(row)

    regime_order = ["projection-only", "mBERT+projection", "unknown"]
    regimes = [r for r in regime_order if r in grouped]
    if not regimes:
        return

    x = np.arange(len(regimes))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (key, label) in enumerate(metrics):
        values = [mean([float(row[key]) for row in grouped[regime]]) for regime in regimes]
        ax.bar(x + (i - 1) * width, values, width=width, label=label)

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Mean Delta / Improvement")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_report(
    out_path: str,
    eval_root: str,
    all_csv: List[str],
    summary_csv: List[str],
    records: List[Dict[str, object]],
) -> None:
    lines = []
    lines.append(f"eval_root: {eval_root}")
    lines.append(f"all_csv_count: {len(all_csv)}")
    lines.append(f"summary_csv_count: {len(summary_csv)}")
    lines.append(f"valid_run_count: {len(records)}")
    lines.append("")
    lines.append("summary_csv_files:")
    for p in summary_csv:
        lines.append(f"- {p}")
    lines.append("")
    lines.append("valid_runs:")
    for row in records:
        lines.append(
            "- "
            f"{row['run_name']} | regime={row['regime']} | "
            f"pairs_success={row['num_pairs_success']} | "
            f"delta_zh_cos={float(row['delta_zh_cos']):.6f} | "
            f"delta_zh_mse_improve={float(row['delta_zh_mse_improve']):.6f}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze all CSV files under output_eval_bilingual and compare "
            "projection-only / mBERT+projection against CLIP baseline."
        )
    )
    parser.add_argument("--eval-root", type=str, default="output_eval_bilingual")
    parser.add_argument("--out-dir", type=str, default="img")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = collect_records(args.eval_root)
    all_csv = data["all_csv"]
    summary_csv = data["summary_csv"]
    records = data["records"]

    if not records:
        raise RuntimeError(
            "No valid run found. Need evaluation_summary.csv containing both method=clip and method=mbert with status=ok."
        )

    write_detail_csv(records, os.path.join(args.out_dir, "bilingual_eval_run_detail.csv"))
    write_regime_summary_csv(records, os.path.join(args.out_dir, "bilingual_eval_regime_summary.csv"))
    write_report(
        os.path.join(args.out_dir, "bilingual_eval_report.txt"),
        args.eval_root,
        all_csv,
        summary_csv,
        records,
    )

    save_overall_by_run_plot(records, os.path.join(args.out_dir, "bilingual_overall_delta_by_run.png"))
    save_language_regime_plot(records, lang="en", out_path=os.path.join(args.out_dir, "bilingual_en_delta_by_regime.png"))
    save_language_regime_plot(records, lang="zh", out_path=os.path.join(args.out_dir, "bilingual_zh_delta_by_regime.png"))

    print("BILINGUAL_ANALYSIS_DONE")
    print("eval_root:", args.eval_root)
    print("all_csv_count:", len(all_csv))
    print("summary_csv_count:", len(summary_csv))
    print("valid_run_count:", len(records))
    print("detail_csv:", os.path.join(args.out_dir, "bilingual_eval_run_detail.csv"))
    print("summary_csv:", os.path.join(args.out_dir, "bilingual_eval_regime_summary.csv"))
    print("report_txt:", os.path.join(args.out_dir, "bilingual_eval_report.txt"))
    print("plot_overall:", os.path.join(args.out_dir, "bilingual_overall_delta_by_run.png"))
    print("plot_en:", os.path.join(args.out_dir, "bilingual_en_delta_by_regime.png"))
    print("plot_zh:", os.path.join(args.out_dir, "bilingual_zh_delta_by_regime.png"))


if __name__ == "__main__":
    main()
