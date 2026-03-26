"""
Tf vs UV irradiation duration for pristine (58850) and final battery (58852).

Pristine: seg 9 from each aging file, ordered chronologically by the date
in the filename (higher Ta first within the same day).

Final battery: standalone start ref → all multirefs → standalone end ref,
ordered chronologically within each condition.

Colourbar shows measurement order (first → last).
"""

import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codebase"))

from ref_tf_analysis import (
    PRISTINE_CFG, UV_DATASETS, FINAL_BATTERY_ALL_REFS,
    prepare_background, load_processed_data, load_ref_file,
    compute_Tf_safe, get_aging_files, parse_Ta, get_T1_T2, tf_in_range,
)

SAVE_DIR = Path(__file__).resolve().parent


def parse_date(file_path):
    """Extract YYYYMMDD date string from a pristine aging filename."""
    m = re.search(r"(\d{8})\.txt$", Path(file_path).name)
    return m.group(1) if m else "00000000"


def main():
    fb_cfgs = [d for d in UV_DATASETS if "start_ref_file" in d]

    points = []  # (x_months, Tf, order_frac)

    # ── Pristine: seg 9, ordered by date then descending Ta ──────────
    bg = prepare_background(PRISTINE_CFG)

    # Collect (fpath, Ta, date) then sort chronologically
    pris_entries = []
    for fpath in get_aging_files(PRISTINE_CFG):
        try:
            Ta = parse_Ta(fpath, PRISTINE_CFG)
        except (ValueError, IndexError):
            continue
        if Ta not in PRISTINE_CFG["refs"]:
            continue
        pris_entries.append((fpath, Ta, parse_date(fpath)))

    # Sort by date ascending, then higher Ta first within same day
    pris_entries.sort(key=lambda x: (x[2], -x[1]))

    n_pris = len(pris_entries)
    for i, (fpath, Ta, date) in enumerate(pris_entries):
        T1, T2 = get_T1_T2(PRISTINE_CFG, Ta)
        data = load_processed_data(fpath, bg, PRISTINE_CFG["temp_poly"])
        if 9 not in data:
            continue
        tf = compute_Tf_safe(data[9], T1, T2)
        if tf_in_range(tf, T1, T2):
            order_frac = i / max(n_pris - 1, 1)
            points.append((0.0, tf, order_frac))
            print(f"  Pristine  Ta={Ta:5.1f}  {date}  seg 9: Tf={tf:.2f}  (order={order_frac:.2f})")

    # ── Final battery: start ref → multirefs → end ref ───────────────
    for cfg in fb_cfgs:
        bg = prepare_background(cfg)
        months = cfg["uv_months"]
        Ta = cfg["Ta_ref"]
        T1, T2 = get_T1_T2(cfg, Ta)

        n_total = 2 + len(FINAL_BATTERY_ALL_REFS)
        order_idx = 0

        # Start ref
        curve = load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
        if curve is not None:
            tf = compute_Tf_safe(curve, T1, T2)
            if tf_in_range(tf, T1, T2):
                points.append((months, tf, order_idx / (n_total - 1)))
                print(f"  {cfg['label']:<30s} start ref:  Tf={tf:.2f}")
        order_idx += 1

        # Multirefs
        for fpath in get_aging_files(cfg):
            try:
                fTa = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            if fTa not in cfg.get("all_ref_segs", {}):
                continue
            data = load_processed_data(fpath, bg, cfg["temp_poly"])
            for seg in FINAL_BATTERY_ALL_REFS:
                if seg not in data:
                    order_idx += 1
                    continue
                tf = compute_Tf_safe(data[seg], T1, T2)
                if tf_in_range(tf, T1, T2):
                    points.append((months, tf, order_idx / (n_total - 1)))
                    print(f"  {cfg['label']:<30s} seg {seg:3d}:    Tf={tf:.2f}")
                order_idx += 1
            break

        # End ref
        curve = load_ref_file(cfg["end_ref_file"], bg, cfg["temp_poly"])
        if curve is not None:
            tf = compute_Tf_safe(curve, T1, T2)
            if tf_in_range(tf, T1, T2):
                points.append((months, tf, 1.0))
                print(f"  {cfg['label']:<30s} end ref:    Tf={tf:.2f}")

    # ── Plot ──────────────────────────────────────────────────────────
    order_cmap = cm.viridis
    order_norm = Normalize(vmin=0, vmax=1)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    x_arr = np.array([p[0] for p in points])
    y_arr = np.array([p[1] for p in points])
    c_arr = np.array([p[2] for p in points])

    ax.scatter(x_arr, y_arr, c=c_arr, cmap=order_cmap, norm=order_norm,
               s=35, alpha=0.7, edgecolors="k", linewidths=0.3, zorder=3)

    ax.set_xlabel("UV irradiation duration / months")
    ax.set_ylabel("$T_f$ of quenched glass / °C")
    ax.set_title("Pristine + final battery references (coloured by measurement order)")

    sm = cm.ScalarMappable(cmap=order_cmap, norm=order_norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, label="Measurement order", shrink=0.8, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["First", "Last"])

    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig_tf_vs_exposure.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig_tf_vs_exposure.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
