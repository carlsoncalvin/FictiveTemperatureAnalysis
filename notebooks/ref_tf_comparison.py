"""
Compare Tf of quenched glass (reference scans) before and after aging experiments.

Tests the hypothesis that UV-irradiated PET undergoes crosslinking during
calorimetric analysis: reactive species frozen in the glass gain mobility
upon heating and react, raising Tg and therefore Tf.

Datasets
--------
Pristine: 58850 5D_conH
UV final battery (58852): conA (1 wk), conC (1 mo), conF (3 mo), conH (5 mo), conK (8 mo)
UV earlier campaign (58851): 5U_conH (5 mo)
UV conK separate (58852_5U_conK): 8 months

Generates four figures:
  fig1 — ΔTf per experiment (pristine vs UV, coloured by irradiation duration)
  fig2 — Multiref Tf trajectory within individual experiments
  fig3 — Start Tf vs irradiation duration; repetition trend for 58851_5U
  fig4 — Heating curve overlays (raw data)

Notes
-----
No baseline correction is applied. We are analysing only reference
(quenched-glass) scans, so there is no aging curve to correct against.
Tf is computed directly via equal-area construction on the bg-subtracted
reference curve.
"""

import glob
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codebase"))

from data_parser import parse_mettler_dsc_txt_file, extract_T_and_dsc
from fictive_temp_functions import fictive_temperature
from utils import average_curves, subtract_background, slice_curve_idx

SAVE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/home/crc/Documents/PhD/Delta Env/experiments/FlashDSC/Data")
CUT_IDX = 200

# ── Reference-segment constants ───────────────────────────────────────
# Final battery (all conditions) + 58852_5U_conK (separate) share this pattern.
FINAL_BATTERY_ALL_REFS = [5, 9] + [19 + n * 10 for n in range(9)] + [109, 113]
# → [5, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99, 109, 113]

_5U_58851_ALL_REFS = {
    70:   [5, 9] + [73 + n * 10 for n in range(13)] + [197],
    72.5: [5, 9] + [73 + n * 10 for n in range(13)] + [197],
    75:   [5, 9] + [73 + n * 10 for n in range(13)] + [197],
    77.5: [5, 9, 25] + [34 + n * 10 for n in range(17)] + [198],
    90:   [5, 9] + [73 + n * 10 for n in range(13)] + [197],
    92.5: [5, 9] + [73 + n * 10 for n in range(13)] + [197],
    95:   [5, 9, 25] + [34 + n * 10 for n in range(17)] + [198],
    97.5: [5, 9, 25] + [34 + n * 10 for n in range(17)] + [198],
}


def _fb_refs(Ta, start=(5, 9), end=(109, 113)):
    """Build refs dict for a single-Ta final-battery condition (embedded in aging file)."""
    return {Ta: {"start": list(start), "end": list(end)}}


# ── Helpers for computing Tf from a standalone reference file ──────────
def _load_ref_file(file_path, bg_curve, temp_poly):
    """Parse a standalone reference file and return the corrected heating segment."""
    results = parse_mettler_dsc_txt_file(str(file_path))
    data = extract_T_and_dsc(results)
    a, b = temp_poly
    for curve in data.values():
        curve["T"] = a + b * curve["T"] + curve["T"]
    data = subtract_background(data, bg_curve)
    # heating segment is the last odd index present (5 or 9)
    for seg in [9, 5]:
        if seg in data:
            return data[seg]
    return None


# ── Per-Ta T1/T2 lookup ───────────────────────────────────────────────
def get_T1_T2(cfg, Ta):
    """Return (T1, T2) for a given Ta, using per-Ta dicts if available."""
    T1 = cfg.get("T1_by_Ta", {}).get(Ta, cfg["T1"])
    T2 = cfg.get("T2_by_Ta", {}).get(Ta, cfg["T2"])
    return T1, T2


# ── Dataset configurations ────────────────────────────────────────────

PRISTINE_CFG = {
    "label": "58850 5D (Pristine)",
    "path": DATA_ROOT / "58850_5D_conH",
    "file_glob": "XENE19 58850 calvin PET isotherm aging *.txt",
    "bg_files": [DATA_ROOT / "58850_5D_conH" /
                 "XENE19 58850 background -90,300C 1k Ks-1 20251112 n2 and n3.txt"],
    "temp_poly": (156.6 - 145.6 - 3, 0),   # dynamic correction for Tf analysis
    "T1": (0, 50),    # default fallback
    "T2": (140, 190),  # default fallback
    "T1_by_Ta": {
        77.5: (0, 60),
        75:   (0, 60),
        72.5: (0, 60),
        70:   (0, 50),
        67.5: (0, 50),
        65:   (0, 50),
        62.5: (0, 50),
        39:   (0, 50),
    },
    "T2_by_Ta": {
        77.5: (130, 180),
        75:   (140, 190),
        72.5: (140, 190),
        70:   (140, 190),
        67.5: (145, 190),
        65:   (140, 190),
        62.5: (140, 190),
        39:   (140, 190),
    },
    "color": "C0",
    "uv_months": None,
    "refs": {
        77.5: {"start": [5, 9], "end": [127, 131]},
        75:   {"start": [5, 9], "end": [145, 149]},
        72.5: {"start": [5, 9], "end": [145, 149]},
        70:   {"start": [5, 9], "end": [145, 149]},
        67.5: {"start": [5, 9], "end": []},
        65:   {"start": [5, 9], "end": [163, 167]},
        62.5: {"start": [5, 9], "end": [163, 167]},
        39:   {"start": [5, 9], "end": [163, 167]},
    },
    # Ta=39 end file: separate measurement at very long aging times
    "extra_aging_files": [
        {
            "path": str(DATA_ROOT / "58850_5D_conH" /
                        "XENE19 58850 PET isotherm 39, 90k s end 20251121.txt"),
            "Ta": 39,
            "refs": {"start": [9], "end": [13]},
        },
    ],
    "all_ref_segs": None,   # no multiref structure for pristine
    "Ta_parser": lambda f: float(Path(f).name.split()[6].strip(",")),
}

_fb_root = DATA_ROOT / "58852 final battery"
_fb_temp_poly = (156.6 - 145.72, 0)

UV_DATASETS = [
    # ── Final battery (single aging experiment per condition) ──────────
    # Each condition has:
    #   • standalone "conX start.txt" / "conX end.txt" reference files
    #   • one multiref aging file with embedded refs at FINAL_BATTERY_ALL_REFS
    # "refs" (embedded segs) are used by the multiref trajectory (Analysis 2).
    # Analysis 1 uses the standalone start/end files via "start_ref_file" / "end_ref_file".
    {
        "label": "5U conA (1 wk)",
        "path": _fb_root / "5U_conA",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
        "bg_files": [_fb_root / "5U_conA" /
                     "XENE19 58852 background -90,300C 1k Ks-1 w oil 20260126 pre conA.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (120, 160),
        "uv_months": 0.25,
        "refs": _fb_refs(75),
        "all_ref_segs": {75: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
        # standalone reference files (bracket the full session)
        "start_ref_file": _fb_root / "5U_conA" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conA start (post bad dyn, no Tg shift).txt",
        "end_ref_file":   _fb_root / "5U_conA" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conA end.txt",
        "Ta_ref": 75,
    },
    {
        "label": "5U conC (1 mo)",
        "path": _fb_root / "5U_conC",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
        "bg_files": [_fb_root / "5U_conC" /
                     "XENE19 58852 background -90,300C 1k Ks-1 20260126 pre conC.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (130, 180),
        "uv_months": 1,
        "refs": _fb_refs(80),
        "all_ref_segs": {80: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
        "start_ref_file": _fb_root / "5U_conC" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conC start.txt",
        "end_ref_file":   _fb_root / "5U_conC" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conC end.txt",
        "Ta_ref": 80,
    },
    {
        "label": "5U conF (3 mo)",
        "path": _fb_root / "5U_conF",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
        # conF has no dedicated bg — average conC and conH backgrounds
        "bg_files": [
            _fb_root / "5U_conC" /
            "XENE19 58852 background -90,300C 1k Ks-1 20260126 pre conC.txt",
            _fb_root / "5U_conH" /
            "XENE19 58852 background -90,300C 1k Ks-1 20260126 pre conH.txt",
        ],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (150, 200),
        "uv_months": 3,
        "refs": _fb_refs(90),
        "all_ref_segs": {90: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
        "start_ref_file": _fb_root / "5U_conF" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conF start.txt",
        "end_ref_file":   _fb_root / "5U_conF" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conF end.txt",
        "Ta_ref": 90,
    },
    {
        "label": "5U conH (5 mo) [58852]",
        "path": _fb_root / "5U_conH",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
        "bg_files": [_fb_root / "5U_conH" /
                     "XENE19 58852 background -90,300C 1k Ks-1 20260126 pre conH.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (170, 210),
        "uv_months": 5,
        "refs": _fb_refs(92.5),
        "all_ref_segs": {92.5: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
        "start_ref_file": _fb_root / "5U_conH" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conH start.txt",
        "end_ref_file":   _fb_root / "5U_conH" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conH end.txt",
        "Ta_ref": 92.5,
    },
    {
        "label": "5U conK (8 mo) [58852 fb]",
        "path": _fb_root / "5U_conK",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
        "bg_files": [_fb_root / "5U_conK" /
                     "XENE19 58852 background -90,300C 1k Ks-1 28012025 pre conK.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (180, 230),
        "uv_months": 8,
        "refs": _fb_refs(110),
        "all_ref_segs": {110: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
        "start_ref_file": _fb_root / "5U_conK" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 28012025 conK start.txt",
        "end_ref_file":   _fb_root / "5U_conK" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 28012025 conK end.txt",
        "Ta_ref": 110,
    },
    # ── 58852_5U_conK (separate conK dataset, 8 months) ────────────────
    # Two files (Ta=110 and Ta=95), each following FINAL_BATTERY_ALL_REFS.
    # Per-Ta T2 because the glass transition region differs.
    {
        "label": "5U conK (8 mo) [58852_conK]",
        "path": DATA_ROOT / "58852_5U_conK",
        "file_glob": "XENE19 58852 calvin PET isotherm aging *.txt",
        "bg_files": [DATA_ROOT / "58852_5U_conK" /
                     "XENE19 58852 background with oil -90,300C 1k Ks-1 20260119 1 and 2.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50),
        "T2": (180, 250),   # default (Ta=110)
        "T2_by_Ta": {
            110: (180, 250),
            95:  (165, 200),
        },
        "uv_months": 8,
        "refs": {
            110: {"start": [5, 9], "end": [109, 113]},
            95:  {"start": [5, 9], "end": [109, 113]},
        },
        "all_ref_segs": {
            110: FINAL_BATTERY_ALL_REFS,
            95:  FINAL_BATTERY_ALL_REFS,
        },
        "Ta_parser": lambda f: float(Path(f).name.split()[6].strip(",")),
    },
    # ── 58851_5U (earlier campaign, 5 months, many repetitions) ────────
    # Per-Ta T1/T2 — ranges vary significantly across aging temperatures.
    {
        "label": "5U conH (5 mo) [58851]",
        "path": DATA_ROOT / "58851_5U_conH",
        "file_glob": "XENE19 58851 calvin PET aging *.txt",
        "bg_files": [DATA_ROOT / "58851_5U_conH" /
                     "XENE19 58851 background with oil -90,300C 1k Ks-1 20251202 n1-5.txt"],
        "temp_poly": (156.6 - 147.395, 0),
        "T1": (0, 50),    # default fallback
        "T2": (180, 220),  # default fallback
        "T1_by_Ta": {
            97.5: (20, 60),
            95:   (20, 60),
            92.5: (20, 60),
            90:   (0, 50),
            77.5: (0, 60),
            75:   (0, 60),
            72.5: (0, 60),
            70:   (0, 60),
        },
        "T2_by_Ta": {
            97.5: (190, 230),
            95:   (180, 210),
            92.5: (190, 240),
            90:   (180, 210),
            77.5: (170, 220),
            75:   (180, 220),
            72.5: (180, 220),
            70:   (150, 200),
        },
        "uv_months": 5,
        "refs": {
            97.5: {"start": [5, 9], "end": [194, 198]},
            95:   {"start": [5, 9], "end": [194, 198]},
            92.5: {"start": [5, 9], "end": [193, 197]},
            90:   {"start": [5, 9], "end": [193, 197]},
            77.5: {"start": [5, 9], "end": [194, 198]},
            75:   {"start": [5, 9], "end": [193, 197]},
            72.5: {"start": [5, 9], "end": [193, 197]},
            70:   {"start": [5, 9], "end": [193, 197]},
        },
        "all_ref_segs": _5U_58851_ALL_REFS,
        "Ta_parser": lambda f: float(Path(f).name.split()[5].strip(",")),
    },
]

# Colour map for irradiation durations (used across plots)
_UV_MONTHS = sorted({d["uv_months"] for d in UV_DATASETS})
_UV_CMAP = cm.plasma
_UV_NORM = Normalize(vmin=0, vmax=max(_UV_MONTHS))


def uv_color(months):
    return _UV_CMAP(_UV_NORM(months))


# ── Helper functions ────────────────────────────────────────────────────

def prepare_background(cfg):
    """Load (and average if multiple), then temperature-correct background(s)."""
    curves = {}
    for i, bg_path in enumerate(cfg["bg_files"]):
        bg_results = parse_mettler_dsc_txt_file(str(bg_path))
        bg_data = extract_T_and_dsc(bg_results)
        curves[i] = average_curves(bg_data)
    bg_curve = average_curves(curves) if len(curves) > 1 else curves[0]
    a, b = cfg["temp_poly"]
    bg_curve["T"] = a + b * bg_curve["T"] + bg_curve["T"]
    return bg_curve


def load_processed_data(file_path, bg_curve, temp_poly, cut_idx=CUT_IDX):
    """Parse, temp-correct, clip, bg-subtract. Returns all segments."""
    results = parse_mettler_dsc_txt_file(str(file_path))
    data = extract_T_and_dsc(results)
    a, b = temp_poly
    for curve in data.values():
        curve["T"] = a + b * curve["T"] + curve["T"]
    for key in data:
        data[key] = slice_curve_idx(data[key], i_start=cut_idx)
    data = subtract_background(data, bg_curve)
    return data


def compute_Tf_safe(curve, T1, T2):
    """Compute Tf, returning NaN on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fictive_temperature(curve, T1, T2)["Tf"]
    except Exception:
        return np.nan


def get_aging_files(cfg):
    return sorted(glob.glob(str(cfg["path"] / cfg["file_glob"])))


def parse_Ta(file_path, cfg):
    return cfg["Ta_parser"](file_path)


def parse_rep(file_path):
    m = re.search(r"n(\d+)\.txt$", Path(file_path).name)
    return int(m.group(1)) if m else 0


# ═══════════════════════════════════════════════════════════════════════
# Analysis 1:  ΔTf = Tf_end − Tf_start
# ═══════════════════════════════════════════════════════════════════════

def analysis_delta_tf():
    print("\n" + "=" * 70)
    print("Analysis 1: ΔTf comparison")
    print("=" * 70)

    all_results = {}

    for cfg in [PRISTINE_CFG] + UV_DATASETS:
        label = cfg["label"]
        bg = prepare_background(cfg)
        entries = []

        has_standalone = "start_ref_file" in cfg and "end_ref_file" in cfg

        if has_standalone:
            # ── Final battery: use dedicated start/end reference files ──
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]

            start_curve = _load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
            end_curve   = _load_ref_file(cfg["end_ref_file"],   bg, cfg["temp_poly"])
            if start_curve is None or end_curve is None:
                print(f"  {label:<40s}  WARNING: could not load standalone ref file(s)")
            else:
                tf_s = compute_Tf_safe(start_curve, T1, T2)
                tf_e = compute_Tf_safe(end_curve,   T1, T2)
                if Tf_lo < tf_s < Tf_hi and Tf_lo < tf_e < Tf_hi:
                    delta = tf_e - tf_s
                    entries.append({"Ta": Ta, "rep": 0, "delta": delta,
                                    "start": tf_s, "end": tf_e})
                    print(f"  {label:<40s}  Ta={Ta:5.1f} (standalone): "
                          f"Tf_s={tf_s:.2f}  Tf_e={tf_e:.2f}  ΔTf={delta:+.2f}")
                else:
                    print(f"  {label:<40s}  Ta={Ta:5.1f}: Tf out of range "
                          f"(Tf_s={tf_s:.2f}, Tf_e={tf_e:.2f}, "
                          f"range={Tf_lo:.0f}–{Tf_hi:.0f})")
        else:
            # ── Pristine / 58851: use embedded start/end segments in aging file ──
            for fpath in get_aging_files(cfg):
                try:
                    Ta = parse_Ta(fpath, cfg)
                except (ValueError, IndexError):
                    continue
                if Ta not in cfg["refs"]:
                    continue
                ref_info = cfg["refs"][Ta]
                if not ref_info["start"] or not ref_info["end"]:
                    continue

                T1, T2 = get_T1_T2(cfg, Ta)
                Tf_lo, Tf_hi = T1[1], T2[0]

                data = load_processed_data(fpath, bg, cfg["temp_poly"])
                rep = parse_rep(fpath)

                start_Tfs = [compute_Tf_safe(data[s], T1, T2)
                             for s in ref_info["start"] if s in data]
                start_Tfs = [t for t in start_Tfs if Tf_lo < t < Tf_hi]

                end_Tfs = [compute_Tf_safe(data[s], T1, T2)
                           for s in ref_info["end"] if s in data]
                end_Tfs = [t for t in end_Tfs if Tf_lo < t < Tf_hi]

                if not start_Tfs or not end_Tfs:
                    continue

                mean_s = np.mean(start_Tfs)
                mean_e = np.mean(end_Tfs)
                delta = mean_e - mean_s
                entries.append({"Ta": Ta, "rep": rep, "delta": delta,
                                "start": mean_s, "end": mean_e})
                print(f"  {label:<40s}  Ta={Ta:5.1f} n{rep}: "
                      f"Tf_s={mean_s:.2f}  Tf_e={mean_e:.2f}  ΔTf={delta:+.2f}")

            # ── Extra aging files (e.g. Ta=39 end file) ────────────────
            for extra in cfg.get("extra_aging_files", []):
                Ta = extra["Ta"]
                ref_info = extra["refs"]
                if not ref_info.get("start") or not ref_info.get("end"):
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                Tf_lo, Tf_hi = T1[1], T2[0]
                data = load_processed_data(extra["path"], bg, cfg["temp_poly"])

                start_Tfs = [compute_Tf_safe(data[s], T1, T2)
                             for s in ref_info["start"] if s in data]
                start_Tfs = [t for t in start_Tfs if Tf_lo < t < Tf_hi]

                end_Tfs = [compute_Tf_safe(data[s], T1, T2)
                           for s in ref_info["end"] if s in data]
                end_Tfs = [t for t in end_Tfs if Tf_lo < t < Tf_hi]

                if not start_Tfs or not end_Tfs:
                    continue

                mean_s = np.mean(start_Tfs)
                mean_e = np.mean(end_Tfs)
                delta = mean_e - mean_s
                entries.append({"Ta": Ta, "rep": -1, "delta": delta,
                                "start": mean_s, "end": mean_e})
                print(f"  {label:<40s}  Ta={Ta:5.1f} (extra): "
                      f"Tf_s={mean_s:.2f}  Tf_e={mean_e:.2f}  ΔTf={delta:+.2f}")

        all_results[label] = {"entries": entries, "cfg": cfg}

    # ── Plot ────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # left: ΔTf vs Ta, coloured by UV duration
    for label, res in all_results.items():
        cfg = res["cfg"]
        ee = res["entries"]
        if not ee:
            continue
        is_pristine = cfg["uv_months"] is None
        color = "C0" if is_pristine else uv_color(cfg["uv_months"])
        marker = "o" if is_pristine else "^"
        ms = 50 if is_pristine else 60
        ax1.scatter([e["Ta"] for e in ee], [e["delta"] for e in ee],
                    label=label, color=color, marker=marker, s=ms,
                    alpha=0.8, edgecolors="k", linewidths=0.4, zorder=3)

    ax1.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax1.set_xlabel("Aging temperature / °C")
    ax1.set_ylabel("$\\Delta T_f$ = $T_{f,\\mathrm{end}}$ − $T_{f,\\mathrm{start}}$ / °C")
    ax1.set_title("Reference $T_f$ shift per experiment")
    ax1.legend(fontsize=7, ncol=1)

    # right: distribution by group (pristine vs UV)
    pris_deltas = [e["delta"] for r in all_results.values()
                   for e in r["entries"] if r["cfg"]["uv_months"] is None]
    uv_deltas   = [e["delta"] for r in all_results.values()
                   for e in r["entries"] if r["cfg"]["uv_months"] is not None]

    for x_pos, deltas, color, lbl in [
        (1, pris_deltas, "C0", f"Pristine (n={len(pris_deltas)})"),
        (2, uv_deltas,   "C3", f"UV (n={len(uv_deltas)})"),
    ]:
        if not deltas:
            continue
        jitter = np.random.default_rng(42 + x_pos).uniform(-0.15, 0.15, len(deltas))
        ax2.scatter(np.full(len(deltas), x_pos) + jitter, deltas,
                    color=color, alpha=0.55, s=28, edgecolors="k",
                    linewidths=0.3, zorder=3)
        ax2.errorbar(x_pos, np.mean(deltas), yerr=np.std(deltas),
                     fmt="D", color=color, markersize=8, capsize=5,
                     zorder=4, label=lbl)

    ax2.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["Pristine\n(5D)", "UV\n(all durations)"])
    ax2.set_ylabel("$\\Delta T_f$ / °C")
    ax2.set_title("Distribution of $\\Delta T_f$")
    ax2.legend(fontsize=8)
    ax2.set_xlim(0.4, 2.6)

    # colorbar for UV duration
    sm = cm.ScalarMappable(cmap=_UV_CMAP, norm=_UV_NORM)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax1, label="UV irradiation / months",
                      shrink=0.7, pad=0.02)
    cb.set_ticks(_UV_MONTHS)
    cb.set_ticklabels([f"{m:.2g}" for m in _UV_MONTHS])

    fig.suptitle("Quenched glass $T_f$ drift: evidence for crosslinking in UV-PET?",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig1_delta_tf.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig1_delta_tf.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 2:  Multiref Tf trajectory within experiments
# ═══════════════════════════════════════════════════════════════════════

def analysis_multiref_trajectory():
    print("\n" + "=" * 70)
    print("Analysis 2: Multiref Tf trajectory")
    print("=" * 70)

    # Collect one representative file per condition (prefer n1 or only file)
    targets = []

    for cfg in UV_DATASETS:
        all_files = get_aging_files(cfg)
        if not all_files:
            continue
        if cfg["all_ref_segs"] is None:
            continue
        bg = prepare_background(cfg)

        # Group by Ta, pick rep=1 (or rep=0 for single-file conditions)
        seen_Ta = set()
        for fpath in all_files:
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            if Ta not in cfg["all_ref_segs"]:
                continue
            rep = parse_rep(fpath)
            if Ta in seen_Ta:
                continue
            # prefer rep=1; for final battery (rep=0) take the only file
            if rep in (0, 1):
                T1, T2 = get_T1_T2(cfg, Ta)
                targets.append({
                    "label": cfg["label"],
                    "uv_months": cfg["uv_months"],
                    "Ta": Ta,
                    "fpath": fpath,
                    "all_segs": cfg["all_ref_segs"][Ta],
                    "T1": T1, "T2": T2,
                    "bg": bg, "temp_poly": cfg["temp_poly"],
                })
                seen_Ta.add(Ta)

    n = len(targets)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows),
                             sharey=False)
    axes = np.array(axes).flatten()

    for idx, t in enumerate(targets):
        data = load_processed_data(t["fpath"], t["bg"], t["temp_poly"])
        all_segs = t["all_segs"]
        T1, T2 = t["T1"], t["T2"]
        Tf_lo, Tf_hi = T1[1], T2[0]

        Tfs, seg_idx = [], []
        for i, seg in enumerate(all_segs):
            if seg not in data:
                continue
            tf = compute_Tf_safe(data[seg], T1, T2)
            if Tf_lo < tf < Tf_hi:
                Tfs.append(tf)
                seg_idx.append(i)

        ax = axes[idx]
        colors = cm.viridis(np.linspace(0, 1, max(len(Tfs), 1)))
        ax.scatter(seg_idx, Tfs, c=colors, s=28, edgecolors="k",
                   linewidths=0.25, zorder=3)
        ax.plot(seg_idx, Tfs, color="gray", alpha=0.35, lw=0.8, zorder=2)

        if len(Tfs) > 2:
            coeffs = np.polyfit(seg_idx, Tfs, 1)
            x0, x1 = seg_idx[0], seg_idx[-1]
            ax.plot([x0, x1], np.polyval(coeffs, [x0, x1]),
                    "--", color=uv_color(t["uv_months"]), lw=1.5, alpha=0.85,
                    label=f"slope = {coeffs[0]:+.3f} °C/ref")
            ax.legend(fontsize=6.5, loc="lower right")

        title = f"{t['label']}\n$T_a$ = {t['Ta']} °C"
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Reference index", fontsize=7)
        ax.set_ylabel("$T_f$ / °C", fontsize=7)
        ax.tick_params(labelsize=7)

        drift = Tfs[-1] - Tfs[0] if len(Tfs) >= 2 else float("nan")
        print(f"  {t['label']:<42s}  Ta={t['Ta']:5.1f}: "
              f"{len(Tfs)} refs, drift = {drift:+.2f} °C")

    for i in range(idx + 1, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("Progressive $T_f$ drift within individual experiments\n"
                 "(each point = one quenched-glass reference scan; "
                 "coloured line = linear trend)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig2_multiref_trajectory.png",
                dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig2_multiref_trajectory.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 3:
#   Left  — Start Tf vs UV irradiation duration (all conditions)
#   Right — Start Tf by repetition for 58851_5U (within-sample cumulative)
# ═══════════════════════════════════════════════════════════════════════

def analysis_cumulative_tf():
    print("\n" + "=" * 70)
    print("Analysis 3: All reference Tf vs irradiation duration")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # Colormap for measurement order within each file
    order_cmap = cm.viridis
    order_norm = Normalize(vmin=0, vmax=1)

    all_points = []  # (x_months, Tf, order_frac)

    for cfg in [PRISTINE_CFG] + UV_DATASETS:
        bg = prepare_background(cfg)
        months = cfg["uv_months"]
        x_val = months if months is not None else 0

        for fpath in get_aging_files(cfg):
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue

            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]

            data = load_processed_data(fpath, bg, cfg["temp_poly"])

            # Full ref segment list for this file
            if cfg.get("all_ref_segs") and Ta in cfg["all_ref_segs"]:
                ref_list = cfg["all_ref_segs"][Ta]
            elif Ta in cfg.get("refs", {}):
                ref_info = cfg["refs"][Ta]
                ref_list = ref_info.get("start", []) + ref_info.get("end", [])
            else:
                continue

            n_refs = len(ref_list)
            for i, seg in enumerate(ref_list):
                if seg not in data:
                    continue
                tf = compute_Tf_safe(data[seg], T1, T2)
                if Tf_lo < tf < Tf_hi:
                    order_frac = i / max(n_refs - 1, 1)
                    all_points.append((x_val, tf, order_frac))
                    print(f"  {cfg['label']:<42s}  Ta={Ta:5.1f} seg={seg:3d}: "
                          f"Tf={tf:.2f}  (order={order_frac:.2f})")

        # Standalone reference files (final battery start/end)
        if "start_ref_file" in cfg and "end_ref_file" in cfg:
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]

            start_curve = _load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
            end_curve = _load_ref_file(cfg["end_ref_file"], bg, cfg["temp_poly"])
            if start_curve is not None:
                tf = compute_Tf_safe(start_curve, T1, T2)
                if Tf_lo < tf < Tf_hi:
                    all_points.append((x_val, tf, 0.0))
                    print(f"  {cfg['label']:<42s}  standalone start: Tf={tf:.2f}")
            if end_curve is not None:
                tf = compute_Tf_safe(end_curve, T1, T2)
                if Tf_lo < tf < Tf_hi:
                    all_points.append((x_val, tf, 1.0))
                    print(f"  {cfg['label']:<42s}  standalone end:   Tf={tf:.2f}")

        # Extra aging files (e.g. Ta=39 end file)
        for extra in cfg.get("extra_aging_files", []):
            Ta = extra["Ta"]
            ref_info = extra["refs"]
            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]
            data = load_processed_data(extra["path"], bg, cfg["temp_poly"])
            ref_list = ref_info.get("start", []) + ref_info.get("end", [])
            n_refs = len(ref_list)
            for i, seg in enumerate(ref_list):
                if seg not in data:
                    continue
                tf = compute_Tf_safe(data[seg], T1, T2)
                if Tf_lo < tf < Tf_hi:
                    order_frac = i / max(n_refs - 1, 1)
                    all_points.append((x_val, tf, order_frac))
                    print(f"  {cfg['label']:<42s}  Ta={Ta:5.1f} extra seg={seg:3d}: "
                          f"Tf={tf:.2f}")

    # Scatter plot with jitter
    if all_points:
        x_arr = np.array([p[0] for p in all_points])
        y_arr = np.array([p[1] for p in all_points])
        c_arr = np.array([p[2] for p in all_points])

        rng = np.random.default_rng(42)
        jitter = rng.uniform(-0.15, 0.15, len(x_arr))

        ax.scatter(x_arr + jitter, y_arr,
                   c=c_arr, cmap=order_cmap, norm=order_norm,
                   s=30, alpha=0.7, edgecolors="k", linewidths=0.3, zorder=3)

    ax.set_xlabel("UV irradiation duration / months")
    ax.set_ylabel("$T_f$ of quenched glass / °C")
    ax.set_title("All reference $T_f$ vs irradiation duration")

    # Colorbar for measurement order
    sm = cm.ScalarMappable(cmap=order_cmap, norm=order_norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, label="Measurement order", shrink=0.8, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["First", "Last"])

    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig3_cumulative_tf.png",
                dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig3_cumulative_tf.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 3b:  Seg-9 Tf vs irradiation duration + 58851 repetition trend
# ═══════════════════════════════════════════════════════════════════════

def analysis_cumulative_tf_seg9():
    print("\n" + "=" * 70)
    print("Analysis 3b: Start Tf (seg 9) vs irradiation duration")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    dur_points = {}  # uv_months (float) → list of Tf values

    for cfg in [PRISTINE_CFG] + UV_DATASETS:
        bg = prepare_background(cfg)
        months = cfg["uv_months"]
        x_val = months if months is not None else 0.0

        for fpath in get_aging_files(cfg):
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            if Ta not in cfg["refs"]:
                continue

            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]

            data = load_processed_data(fpath, bg, cfg["temp_poly"])
            if 9 not in data:
                continue
            tf = compute_Tf_safe(data[9], T1, T2)
            if Tf_lo < tf < Tf_hi:
                dur_points.setdefault(x_val, []).append(tf)
                print(f"  {cfg['label']:<42s}  Ta={Ta:5.1f}: Tf(seg9) = {tf:.2f}")

    # Plot
    for x_val in sorted(dur_points):
        tfs = dur_points[x_val]
        is_pristine = (x_val == 0.0)
        color = "C0" if is_pristine else uv_color(x_val)
        label = "Pristine (5D)" if is_pristine else None
        jitter = np.random.default_rng(int(x_val * 100)).uniform(
            -0.05, 0.05, len(tfs))
        ax.scatter(np.full(len(tfs), x_val) + jitter, tfs,
                   color=color, s=35, alpha=0.7,
                   edgecolors="k", linewidths=0.3, zorder=3)
        ax.errorbar(x_val, np.mean(tfs), yerr=np.std(tfs),
                    fmt="D", color=color, markersize=7,
                    capsize=4, zorder=4, label=label)

    ax.set_xlabel("UV irradiation duration / months")
    ax.set_ylabel("$T_f$ of quenched glass (segment 9) / °C")
    ax.set_title("Quenched-glass $T_f$ vs irradiation duration")
    ax.legend(fontsize=8)

    sm = cm.ScalarMappable(cmap=_UV_CMAP, norm=_UV_NORM)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="UV irradiation / months",
                 shrink=0.7, pad=0.02)

    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig3b_cumulative_tf_seg9.png",
                dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig3b_cumulative_tf_seg9.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 4:  Top 5 Tf shifts — raw & normalised reference curves
# ═══════════════════════════════════════════════════════════════════════

def analysis_heating_curves():
    """Find the 5 largest |ΔTf| shifts and show raw + normalised curves."""
    print("\n" + "=" * 70)
    print("Analysis 4: Top 5 Tf shifts — raw & normalised heating curves")
    print("=" * 70)

    # ── Step 1: collect every shift example with its actual curves ──────
    examples = []

    for cfg in [PRISTINE_CFG] + UV_DATASETS:
        bg = prepare_background(cfg)
        has_standalone = "start_ref_file" in cfg and "end_ref_file" in cfg

        if has_standalone:
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            Tf_lo, Tf_hi = T1[1], T2[0]

            start_curve = _load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
            end_curve   = _load_ref_file(cfg["end_ref_file"],   bg, cfg["temp_poly"])
            if start_curve is None or end_curve is None:
                continue

            tf_s = compute_Tf_safe(start_curve, T1, T2)
            tf_e = compute_Tf_safe(end_curve,   T1, T2)
            if not (Tf_lo < tf_s < Tf_hi and Tf_lo < tf_e < Tf_hi):
                continue

            examples.append({
                "label": cfg["label"], "Ta": Ta,
                "delta_tf": tf_e - tf_s,
                "tf_start": tf_s, "tf_end": tf_e,
                "start_curve": start_curve, "end_curve": end_curve,
                "T1": T1, "T2": T2,
            })
        else:
            for fpath in get_aging_files(cfg):
                try:
                    Ta = parse_Ta(fpath, cfg)
                except (ValueError, IndexError):
                    continue
                if Ta not in cfg["refs"]:
                    continue
                ref_info = cfg["refs"][Ta]
                if not ref_info["start"] or not ref_info["end"]:
                    continue

                T1, T2 = get_T1_T2(cfg, Ta)
                Tf_lo, Tf_hi = T1[1], T2[0]
                data = load_processed_data(fpath, bg, cfg["temp_poly"])
                rep = parse_rep(fpath)

                start_segs = [s for s in ref_info["start"] if s in data]
                end_segs   = [s for s in ref_info["end"]   if s in data]
                if not start_segs or not end_segs:
                    continue

                # Use last available start seg and last available end seg
                start_curve = data[start_segs[-1]]
                end_curve   = data[end_segs[-1]]

                tf_s = compute_Tf_safe(start_curve, T1, T2)
                tf_e = compute_Tf_safe(end_curve,   T1, T2)
                if not (Tf_lo < tf_s < Tf_hi and Tf_lo < tf_e < Tf_hi):
                    continue

                rep_str = f" n{rep}" if rep > 0 else ""
                examples.append({
                    "label": f"{cfg['label']}{rep_str}", "Ta": Ta,
                    "delta_tf": tf_e - tf_s,
                    "tf_start": tf_s, "tf_end": tf_e,
                    "start_curve": start_curve, "end_curve": end_curve,
                    "T1": T1, "T2": T2,
                })

            # extra aging files (e.g. Ta=39 end)
            for extra in cfg.get("extra_aging_files", []):
                Ta = extra["Ta"]
                ref_info = extra["refs"]
                if not ref_info.get("start") or not ref_info.get("end"):
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                Tf_lo, Tf_hi = T1[1], T2[0]
                data = load_processed_data(extra["path"], bg, cfg["temp_poly"])

                start_segs = [s for s in ref_info["start"] if s in data]
                end_segs   = [s for s in ref_info["end"]   if s in data]
                if not start_segs or not end_segs:
                    continue

                start_curve = data[start_segs[-1]]
                end_curve   = data[end_segs[-1]]

                tf_s = compute_Tf_safe(start_curve, T1, T2)
                tf_e = compute_Tf_safe(end_curve,   T1, T2)
                if not (Tf_lo < tf_s < Tf_hi and Tf_lo < tf_e < Tf_hi):
                    continue

                examples.append({
                    "label": f"{cfg['label']} (extra)", "Ta": Ta,
                    "delta_tf": tf_e - tf_s,
                    "tf_start": tf_s, "tf_end": tf_e,
                    "start_curve": start_curve, "end_curve": end_curve,
                    "T1": T1, "T2": T2,
                })

    # ── Step 2: rank by |ΔTf| and take the top 5 ──────────────────────
    examples.sort(key=lambda x: abs(x["delta_tf"]), reverse=True)
    top5 = examples[:5]

    print("\n  Top 5 shifts:")
    for rank, ex in enumerate(top5, 1):
        print(f"    {rank}. {ex['label']:<40s} Ta={ex['Ta']:5.1f}  "
              f"ΔTf={ex['delta_tf']:+.2f}°C  "
              f"(Tf: {ex['tf_start']:.1f} → {ex['tf_end']:.1f})")

    # ── Step 3: plot — 2 rows × 5 cols (top=raw, bottom=normalised) ───
    fig, axes = plt.subplots(2, 5, figsize=(25, 8))

    for i, ex in enumerate(top5):
        ax_raw  = axes[0, i]
        ax_norm = axes[1, i]

        T_s, dsc_s = ex["start_curve"]["T"], ex["start_curve"]["dsc"]
        T_e, dsc_e = ex["end_curve"]["T"],   ex["end_curve"]["dsc"]
        T1, T2 = ex["T1"], ex["T2"]

        # ── raw ──
        ax_raw.plot(T_s, dsc_s, lw=1.2, label="Start ref")
        ax_raw.plot(T_e, dsc_e, lw=1.2, label="End ref")
        ax_raw.set_xlim(T1[0], T2[1])
        ax_raw.set_title(
            f"{ex['label']}\n$T_a$={ex['Ta']}°C, "
            f"$\\Delta T_f$={ex['delta_tf']:+.2f}°C",
            fontsize=8)
        ax_raw.legend(fontsize=7)
        ax_raw.tick_params(labelsize=7)
        if i == 0:
            ax_raw.set_ylabel("Heat flow / mW", fontsize=9)

        # ── normalised (divide by peak) ──
        peak_s = np.max(dsc_s)
        peak_e = np.max(dsc_e)
        if peak_s > 0 and peak_e > 0:
            ax_norm.plot(T_s, dsc_s / peak_s, lw=1.2, label="Start ref")
            ax_norm.plot(T_e, dsc_e / peak_e, lw=1.2, label="End ref")
        ax_norm.set_xlim(T1[0], T2[1])
        ax_norm.set_title("Normalised", fontsize=8)
        ax_norm.legend(fontsize=7)
        ax_norm.set_xlabel("T / °C", fontsize=8)
        ax_norm.tick_params(labelsize=7)
        if i == 0:
            ax_norm.set_ylabel("Normalised heat flow", fontsize=9)

    fig.suptitle(
        "Top 5 largest reference $T_f$ shifts: raw and normalised heating curves",
        fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig4_heating_curves.png",
                dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig4_heating_curves.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 5:  Final-battery start refs vs pristine 75°C seg 9
# ═══════════════════════════════════════════════════════════════════════

def analysis_start_refs_vs_pristine():
    """Raw heating curves: each final-battery start ref alongside the
    earliest pristine 75°C experiment (seg 9, chip 58850)."""
    print("\n" + "=" * 70)
    print("Analysis 5: Final-battery start refs vs pristine 75°C seg 9")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    # ── Final-battery start references (chip 58852) ─────────────────────
    fb_cfgs = [d for d in UV_DATASETS if "start_ref_file" in d]
    for cfg in fb_cfgs:
        bg = prepare_background(cfg)
        curve = _load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
        if curve is None:
            continue
        ax.plot(curve["T"], curve["dsc"], lw=1.2, alpha=0.85,
                label=f'{cfg["label"]} start ref')
        print(f"  {cfg['label']:<42s}  start ref loaded")

    # ── Pristine 75°C seg 9 (chip 58850, earliest file) ────────────────
    pris_file = (DATA_ROOT / "58850_5D_conH" /
                 "XENE19 58850 calvin PET isotherm aging 75, 0.001 to 10k s 20251112.txt")
    pris_bg = prepare_background(PRISTINE_CFG)
    pris_data = load_processed_data(pris_file, pris_bg, PRISTINE_CFG["temp_poly"])
    if 9 in pris_data:
        ax.plot(pris_data[9]["T"], pris_data[9]["dsc"], lw=1.4, alpha=0.9,
                color="k", linestyle="--", label="Pristine 75°C seg 9 (58850)")
        print(f"  {'Pristine 58850 75°C (20251112)':<42s}  seg 9 loaded")

    ax.set_xlabel("Temperature / °C")
    ax.set_ylabel("Heat flow / mW")
    ax.set_title("Final-battery start references (58852) vs pristine 75°C (58850)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig5_start_refs_vs_pristine.png",
                dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig5_start_refs_vs_pristine.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    analysis_delta_tf()
    analysis_multiref_trajectory()
    analysis_cumulative_tf()
    analysis_cumulative_tf_seg9()
    analysis_heating_curves()
    analysis_start_refs_vs_pristine()
    print("\n✓ All analyses complete.")
