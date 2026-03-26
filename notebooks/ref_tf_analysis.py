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

Generates six figures:
  fig1  — ΔTf per experiment (pristine vs UV, coloured by irradiation duration)
  fig2  — Multiref Tf trajectory within individual experiments
  fig3  — All reference Tf vs irradiation duration (coloured by measurement order)
  fig3b — Seg-9 Tf vs irradiation duration (coloured by UV dose)
  fig4  — Top 5 Tf shifts: raw & normalised heating curves
  fig5  — Final-battery start refs vs pristine 75°C seg 9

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

FINAL_BATTERY_ALL_REFS = [5, 9] + [19 + n * 10 for n in range(9)] + [109, 113]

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


# ── Dataset configurations ────────────────────────────────────────────

def _fb_refs(Ta, start=(5, 9), end=(109, 113)):
    return {Ta: {"start": list(start), "end": list(end)}}


_fb_root = DATA_ROOT / "58852 final battery"
_fb_temp_poly = (156.6 - 145.72, 0)

PRISTINE_CFG = {
    "label": "58850 5D (Pristine)",
    "path": DATA_ROOT / "58850_5D_conH",
    "file_glob": "XENE19 58850 calvin PET isotherm aging *.txt",
    "bg_files": [DATA_ROOT / "58850_5D_conH" /
                 "XENE19 58850 background -90,300C 1k Ks-1 20251112 n2 and n3.txt"],
    "temp_poly": (156.6 - 145.6 - 3, 0),
    "T1": (0, 50), "T2": (140, 190),
    "T1_by_Ta": {
        77.5: (0, 60), 75: (0, 60), 72.5: (0, 60), 70: (0, 50),
        67.5: (0, 50), 65: (0, 50), 62.5: (0, 50), 39: (0, 50),
    },
    "T2_by_Ta": {
        77.5: (130, 180), 75: (140, 190), 72.5: (140, 190), 70: (140, 190),
        67.5: (145, 190), 65: (140, 190), 62.5: (140, 190), 39: (140, 190),
    },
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
    "extra_aging_files": [{
        "path": str(DATA_ROOT / "58850_5D_conH" /
                    "XENE19 58850 PET isotherm 39, 90k s end 20251121.txt"),
        "Ta": 39, "refs": {"start": [9], "end": [13]},
    }],
    "all_ref_segs": None,
    "Ta_parser": lambda f: float(Path(f).name.split()[6].strip(",")),
}

UV_DATASETS = [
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
        "start_ref_file": _fb_root / "5U_conA" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conA start (post bad dyn, no Tg shift).txt",
        "end_ref_file": _fb_root / "5U_conA" /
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
        "end_ref_file": _fb_root / "5U_conC" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 20260126 conC end.txt",
        "Ta_ref": 80,
    },
    {
        "label": "5U conF (3 mo)",
        "path": _fb_root / "5U_conF",
        "file_glob": "XENE19 58852 calvin PET aging *.txt",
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
        "end_ref_file": _fb_root / "5U_conF" /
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
        "end_ref_file": _fb_root / "5U_conH" /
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
        "end_ref_file": _fb_root / "5U_conK" /
            "XENE19 58852 calvin PET ref -90, 280 1000Ks-1 28012025 conK end.txt",
        "Ta_ref": 110,
    },
    {
        "label": "5U conK (8 mo) [58852_conK]",
        "path": DATA_ROOT / "58852_5U_conK",
        "file_glob": "XENE19 58852 calvin PET isotherm aging *.txt",
        "bg_files": [DATA_ROOT / "58852_5U_conK" /
                     "XENE19 58852 background with oil -90,300C 1k Ks-1 20260119 1 and 2.txt"],
        "temp_poly": _fb_temp_poly,
        "T1": (0, 50), "T2": (180, 250),
        "T2_by_Ta": {110: (180, 250), 95: (165, 200)},
        "uv_months": 8,
        "refs": {
            110: {"start": [5, 9], "end": [109, 113]},
            95:  {"start": [5, 9], "end": [109, 113]},
        },
        "all_ref_segs": {110: FINAL_BATTERY_ALL_REFS, 95: FINAL_BATTERY_ALL_REFS},
        "Ta_parser": lambda f: float(Path(f).name.split()[6].strip(",")),
    },
    {
        "label": "5U conH (5 mo) [58851]",
        "path": DATA_ROOT / "58851_5U_conH",
        "file_glob": "XENE19 58851 calvin PET aging *.txt",
        "bg_files": [DATA_ROOT / "58851_5U_conH" /
                     "XENE19 58851 background with oil -90,300C 1k Ks-1 20251202 n1-5.txt"],
        "temp_poly": (156.6 - 147.395, 0),
        "T1": (0, 50), "T2": (180, 220),
        "T1_by_Ta": {
            97.5: (20, 60), 95: (20, 60), 92.5: (20, 60), 90: (0, 50),
            77.5: (0, 60), 75: (0, 60), 72.5: (0, 60), 70: (0, 60),
        },
        "T2_by_Ta": {
            97.5: (190, 230), 95: (180, 210), 92.5: (190, 240), 90: (180, 210),
            77.5: (170, 220), 75: (180, 220), 72.5: (180, 220), 70: (150, 200),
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

ALL_CFGS = [PRISTINE_CFG] + UV_DATASETS

_UV_MONTHS = sorted({d["uv_months"] for d in UV_DATASETS})
_UV_CMAP = cm.plasma
_UV_NORM = Normalize(vmin=0, vmax=max(_UV_MONTHS))


def uv_color(months):
    return _UV_CMAP(_UV_NORM(months))


# ── Helpers ────────────────────────────────────────────────────────────

def get_T1_T2(cfg, Ta):
    T1 = cfg.get("T1_by_Ta", {}).get(Ta, cfg["T1"])
    T2 = cfg.get("T2_by_Ta", {}).get(Ta, cfg["T2"])
    return T1, T2


def prepare_background(cfg):
    curves = {}
    for i, bg_path in enumerate(cfg["bg_files"]):
        bg_data = extract_T_and_dsc(parse_mettler_dsc_txt_file(str(bg_path)))
        curves[i] = average_curves(bg_data)
    bg_curve = average_curves(curves) if len(curves) > 1 else curves[0]
    a, b = cfg["temp_poly"]
    bg_curve["T"] = a + b * bg_curve["T"] + bg_curve["T"]
    return bg_curve


def load_processed_data(file_path, bg_curve, temp_poly, cut_idx=CUT_IDX):
    data = extract_T_and_dsc(parse_mettler_dsc_txt_file(str(file_path)))
    a, b = temp_poly
    for curve in data.values():
        curve["T"] = a + b * curve["T"] + curve["T"]
    for key in data:
        data[key] = slice_curve_idx(data[key], i_start=cut_idx)
    return subtract_background(data, bg_curve)


def load_ref_file(file_path, bg_curve, temp_poly):
    data = extract_T_and_dsc(parse_mettler_dsc_txt_file(str(file_path)))
    a, b = temp_poly
    for curve in data.values():
        curve["T"] = a + b * curve["T"] + curve["T"]
    data = subtract_background(data, bg_curve)
    for seg in [9, 5]:
        if seg in data:
            return data[seg]
    return None


def compute_Tf_safe(curve, T1, T2):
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


def get_ref_list(cfg, Ta):
    """Full ordered list of ref segments for a file at the given Ta."""
    if cfg.get("all_ref_segs") and Ta in cfg["all_ref_segs"]:
        return cfg["all_ref_segs"][Ta]
    if Ta in cfg.get("refs", {}):
        r = cfg["refs"][Ta]
        return r.get("start", []) + r.get("end", [])
    return []


def tf_in_range(tf, T1, T2):
    return T1[1] < tf < T2[0]


# ═══════════════════════════════════════════════════════════════════════
# Analysis 1:  ΔTf = Tf_end − Tf_start
# ═══════════════════════════════════════════════════════════════════════

def analysis_delta_tf():
    print("\n" + "=" * 70)
    print("Analysis 1: ΔTf comparison")
    print("=" * 70)

    all_results = {}

    for cfg in ALL_CFGS:
        label = cfg["label"]
        bg = prepare_background(cfg)
        entries = []
        has_standalone = "start_ref_file" in cfg and "end_ref_file" in cfg

        if has_standalone:
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            s = load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
            e = load_ref_file(cfg["end_ref_file"],   bg, cfg["temp_poly"])
            if s is None or e is None:
                print(f"  {label:<40s}  WARNING: missing standalone ref file(s)")
                continue
            tf_s, tf_e = compute_Tf_safe(s, T1, T2), compute_Tf_safe(e, T1, T2)
            if tf_in_range(tf_s, T1, T2) and tf_in_range(tf_e, T1, T2):
                d = tf_e - tf_s
                entries.append({"Ta": Ta, "rep": 0, "delta": d, "start": tf_s, "end": tf_e})
                print(f"  {label:<40s}  Ta={Ta:5.1f}: Tf_s={tf_s:.2f}  Tf_e={tf_e:.2f}  ΔTf={d:+.2f}")
        else:
            for fpath in get_aging_files(cfg):
                try:
                    Ta = parse_Ta(fpath, cfg)
                except (ValueError, IndexError):
                    continue
                if Ta not in cfg["refs"]:
                    continue
                ri = cfg["refs"][Ta]
                if not ri["start"] or not ri["end"]:
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                data = load_processed_data(fpath, bg, cfg["temp_poly"])
                rep = parse_rep(fpath)

                s_tfs = [compute_Tf_safe(data[s], T1, T2) for s in ri["start"] if s in data]
                s_tfs = [t for t in s_tfs if tf_in_range(t, T1, T2)]
                e_tfs = [compute_Tf_safe(data[s], T1, T2) for s in ri["end"] if s in data]
                e_tfs = [t for t in e_tfs if tf_in_range(t, T1, T2)]
                if not s_tfs or not e_tfs:
                    continue

                ms, me = np.mean(s_tfs), np.mean(e_tfs)
                d = me - ms
                entries.append({"Ta": Ta, "rep": rep, "delta": d, "start": ms, "end": me})
                print(f"  {label:<40s}  Ta={Ta:5.1f} n{rep}: Tf_s={ms:.2f}  Tf_e={me:.2f}  ΔTf={d:+.2f}")

            for extra in cfg.get("extra_aging_files", []):
                Ta, ri = extra["Ta"], extra["refs"]
                if not ri.get("start") or not ri.get("end"):
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                data = load_processed_data(extra["path"], bg, cfg["temp_poly"])
                s_tfs = [compute_Tf_safe(data[s], T1, T2) for s in ri["start"] if s in data]
                s_tfs = [t for t in s_tfs if tf_in_range(t, T1, T2)]
                e_tfs = [compute_Tf_safe(data[s], T1, T2) for s in ri["end"] if s in data]
                e_tfs = [t for t in e_tfs if tf_in_range(t, T1, T2)]
                if not s_tfs or not e_tfs:
                    continue
                ms, me = np.mean(s_tfs), np.mean(e_tfs)
                d = me - ms
                entries.append({"Ta": Ta, "rep": -1, "delta": d, "start": ms, "end": me})
                print(f"  {label:<40s}  Ta={Ta:5.1f} (extra): Tf_s={ms:.2f}  Tf_e={me:.2f}  ΔTf={d:+.2f}")

        all_results[label] = {"entries": entries, "cfg": cfg}

    # ── Plot ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for label, res in all_results.items():
        cfg, ee = res["cfg"], res["entries"]
        if not ee:
            continue
        is_pris = cfg["uv_months"] is None
        color = "C0" if is_pris else uv_color(cfg["uv_months"])
        ax1.scatter([e["Ta"] for e in ee], [e["delta"] for e in ee],
                    label=label, color=color,
                    marker="o" if is_pris else "^",
                    s=50 if is_pris else 60,
                    alpha=0.8, edgecolors="k", linewidths=0.4, zorder=3)

    ax1.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax1.set_xlabel("Aging temperature / °C")
    ax1.set_ylabel("$\\Delta T_f$ = $T_{f,\\mathrm{end}}$ − $T_{f,\\mathrm{start}}$ / °C")
    ax1.set_title("Reference $T_f$ shift per experiment")
    ax1.legend(fontsize=7, ncol=1)

    pris_d = [e["delta"] for r in all_results.values() for e in r["entries"] if r["cfg"]["uv_months"] is None]
    uv_d   = [e["delta"] for r in all_results.values() for e in r["entries"] if r["cfg"]["uv_months"] is not None]

    for xp, deltas, col, lbl in [(1, pris_d, "C0", f"Pristine (n={len(pris_d)})"),
                                  (2, uv_d, "C3", f"UV (n={len(uv_d)})")]:
        if not deltas:
            continue
        j = np.random.default_rng(42 + xp).uniform(-0.15, 0.15, len(deltas))
        ax2.scatter(np.full(len(deltas), xp) + j, deltas,
                    color=col, alpha=0.55, s=28, edgecolors="k", linewidths=0.3, zorder=3)
        ax2.errorbar(xp, np.mean(deltas), yerr=np.std(deltas),
                     fmt="D", color=col, markersize=8, capsize=5, zorder=4, label=lbl)

    ax2.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax2.set_xticks([1, 2]); ax2.set_xticklabels(["Pristine\n(5D)", "UV\n(all durations)"])
    ax2.set_ylabel("$\\Delta T_f$ / °C"); ax2.set_title("Distribution of $\\Delta T_f$")
    ax2.legend(fontsize=8); ax2.set_xlim(0.4, 2.6)

    sm = cm.ScalarMappable(cmap=_UV_CMAP, norm=_UV_NORM); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax1, label="UV irradiation / months", shrink=0.7, pad=0.02)
    cb.set_ticks(_UV_MONTHS); cb.set_ticklabels([f"{m:.2g}" for m in _UV_MONTHS])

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

    targets = []
    for cfg in UV_DATASETS:
        if cfg["all_ref_segs"] is None:
            continue
        bg = prepare_background(cfg)
        seen_Ta = set()
        for fpath in get_aging_files(cfg):
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            if Ta not in cfg["all_ref_segs"] or Ta in seen_Ta:
                continue
            if parse_rep(fpath) in (0, 1):
                T1, T2 = get_T1_T2(cfg, Ta)
                targets.append({"label": cfg["label"], "uv_months": cfg["uv_months"],
                                "Ta": Ta, "fpath": fpath,
                                "all_segs": cfg["all_ref_segs"][Ta],
                                "T1": T1, "T2": T2, "bg": bg, "temp_poly": cfg["temp_poly"]})
                seen_Ta.add(Ta)

    n = len(targets)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), sharey=False)
    axes = np.array(axes).flatten()

    for idx, t in enumerate(targets):
        data = load_processed_data(t["fpath"], t["bg"], t["temp_poly"])
        T1, T2 = t["T1"], t["T2"]

        Tfs, seg_idx = [], []
        for i, seg in enumerate(t["all_segs"]):
            if seg not in data:
                continue
            tf = compute_Tf_safe(data[seg], T1, T2)
            if tf_in_range(tf, T1, T2):
                Tfs.append(tf); seg_idx.append(i)

        ax = axes[idx]
        colors = cm.viridis(np.linspace(0, 1, max(len(Tfs), 1)))
        ax.scatter(seg_idx, Tfs, c=colors, s=28, edgecolors="k", linewidths=0.25, zorder=3)
        ax.plot(seg_idx, Tfs, color="gray", alpha=0.35, lw=0.8, zorder=2)

        if len(Tfs) > 2:
            c = np.polyfit(seg_idx, Tfs, 1)
            x0, x1 = seg_idx[0], seg_idx[-1]
            ax.plot([x0, x1], np.polyval(c, [x0, x1]), "--",
                    color=uv_color(t["uv_months"]), lw=1.5, alpha=0.85,
                    label=f"slope = {c[0]:+.3f} °C/ref")
            ax.legend(fontsize=6.5, loc="lower right")

        ax.set_title(f"{t['label']}\n$T_a$ = {t['Ta']} °C", fontsize=8)
        ax.set_xlabel("Reference index", fontsize=7)
        ax.set_ylabel("$T_f$ / °C", fontsize=7)
        ax.tick_params(labelsize=7)

        drift = Tfs[-1] - Tfs[0] if len(Tfs) >= 2 else float("nan")
        print(f"  {t['label']:<42s}  Ta={t['Ta']:5.1f}: {len(Tfs)} refs, drift = {drift:+.2f} °C")

    for i in range(idx + 1, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("Progressive $T_f$ drift within individual experiments\n"
                 "(each point = one quenched-glass reference scan; coloured line = linear trend)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig2_multiref_trajectory.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig2_multiref_trajectory.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 3:  All reference Tf vs irradiation duration
# ═══════════════════════════════════════════════════════════════════════

def analysis_all_ref_tf():
    print("\n" + "=" * 70)
    print("Analysis 3: All reference Tf vs irradiation duration")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    order_cmap = cm.viridis
    order_norm = Normalize(vmin=0, vmax=1)
    pts = []  # (x, tf, order_frac)

    for cfg in ALL_CFGS:
        bg = prepare_background(cfg)
        x_val = cfg["uv_months"] if cfg["uv_months"] is not None else 0

        for fpath in get_aging_files(cfg):
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            T1, T2 = get_T1_T2(cfg, Ta)
            data = load_processed_data(fpath, bg, cfg["temp_poly"])
            ref_list = get_ref_list(cfg, Ta)
            if not ref_list:
                continue
            n = len(ref_list)
            for i, seg in enumerate(ref_list):
                if seg not in data:
                    continue
                tf = compute_Tf_safe(data[seg], T1, T2)
                if tf_in_range(tf, T1, T2):
                    pts.append((x_val, tf, i / max(n - 1, 1)))
                    print(f"  {cfg['label']:<42s}  Ta={Ta:5.1f} seg={seg:3d}: Tf={tf:.2f}")

        if "start_ref_file" in cfg and "end_ref_file" in cfg:
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            for frac, key in [(0.0, "start_ref_file"), (1.0, "end_ref_file")]:
                curve = load_ref_file(cfg[key], bg, cfg["temp_poly"])
                if curve is not None:
                    tf = compute_Tf_safe(curve, T1, T2)
                    if tf_in_range(tf, T1, T2):
                        pts.append((x_val, tf, frac))

        for extra in cfg.get("extra_aging_files", []):
            Ta = extra["Ta"]
            T1, T2 = get_T1_T2(cfg, Ta)
            data = load_processed_data(extra["path"], bg, cfg["temp_poly"])
            ref_list = extra["refs"].get("start", []) + extra["refs"].get("end", [])
            n = len(ref_list)
            for i, seg in enumerate(ref_list):
                if seg not in data:
                    continue
                tf = compute_Tf_safe(data[seg], T1, T2)
                if tf_in_range(tf, T1, T2):
                    pts.append((x_val, tf, i / max(n - 1, 1)))

    if pts:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        c = np.array([p[2] for p in pts])
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(x))
        ax.scatter(x + jitter, y, c=c, cmap=order_cmap, norm=order_norm,
                   s=30, alpha=0.7, edgecolors="k", linewidths=0.3, zorder=3)

    ax.set_xlabel("UV irradiation duration / months")
    ax.set_ylabel("$T_f$ of quenched glass / °C")
    ax.set_title("All reference $T_f$ vs irradiation duration")
    sm = cm.ScalarMappable(cmap=order_cmap, norm=order_norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, label="Measurement order", shrink=0.8, pad=0.02)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["First", "Last"])
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig3_cumulative_tf.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig3_cumulative_tf.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 3b:  Seg-9 Tf vs irradiation duration
# ═══════════════════════════════════════════════════════════════════════

def analysis_seg9_tf():
    print("\n" + "=" * 70)
    print("Analysis 3b: Seg-9 Tf vs irradiation duration")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    dur_points = {}

    for cfg in ALL_CFGS:
        bg = prepare_background(cfg)
        x_val = cfg["uv_months"] if cfg["uv_months"] is not None else 0.0

        for fpath in get_aging_files(cfg):
            try:
                Ta = parse_Ta(fpath, cfg)
            except (ValueError, IndexError):
                continue
            if Ta not in cfg["refs"]:
                continue
            T1, T2 = get_T1_T2(cfg, Ta)
            data = load_processed_data(fpath, bg, cfg["temp_poly"])
            if 9 not in data:
                continue
            tf = compute_Tf_safe(data[9], T1, T2)
            if tf_in_range(tf, T1, T2):
                dur_points.setdefault(x_val, []).append(tf)
                print(f"  {cfg['label']:<42s}  Ta={Ta:5.1f}: Tf(seg9) = {tf:.2f}")

    for x_val in sorted(dur_points):
        tfs = dur_points[x_val]
        is_pris = (x_val == 0.0)
        color = "C0" if is_pris else uv_color(x_val)
        j = np.random.default_rng(int(x_val * 100)).uniform(-0.05, 0.05, len(tfs))
        ax.scatter(np.full(len(tfs), x_val) + j, tfs,
                   color=color, s=35, alpha=0.7, edgecolors="k", linewidths=0.3, zorder=3)
        ax.errorbar(x_val, np.mean(tfs), yerr=np.std(tfs), fmt="D", color=color,
                    markersize=7, capsize=4, zorder=4,
                    label="Pristine (5D)" if is_pris else None)

    ax.set_xlabel("UV irradiation duration / months")
    ax.set_ylabel("$T_f$ of quenched glass (segment 9) / °C")
    ax.set_title("Quenched-glass $T_f$ vs irradiation duration")
    ax.legend(fontsize=8)
    sm = cm.ScalarMappable(cmap=_UV_CMAP, norm=_UV_NORM); sm.set_array([])
    fig.colorbar(sm, ax=ax, label="UV irradiation / months", shrink=0.7, pad=0.02)
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig3b_cumulative_tf_seg9.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig3b_cumulative_tf_seg9.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 4:  Top 5 Tf shifts — raw & normalised reference curves
# ═══════════════════════════════════════════════════════════════════════

def analysis_top_shifts():
    print("\n" + "=" * 70)
    print("Analysis 4: Top 5 Tf shifts — raw & normalised heating curves")
    print("=" * 70)

    examples = []

    for cfg in ALL_CFGS:
        bg = prepare_background(cfg)

        if "start_ref_file" in cfg and "end_ref_file" in cfg:
            Ta = cfg.get("Ta_ref", list(cfg["refs"].keys())[0])
            T1, T2 = get_T1_T2(cfg, Ta)
            sc = load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
            ec = load_ref_file(cfg["end_ref_file"],   bg, cfg["temp_poly"])
            if sc is None or ec is None:
                continue
            tf_s, tf_e = compute_Tf_safe(sc, T1, T2), compute_Tf_safe(ec, T1, T2)
            if tf_in_range(tf_s, T1, T2) and tf_in_range(tf_e, T1, T2):
                examples.append({"label": cfg["label"], "Ta": Ta, "delta_tf": tf_e - tf_s,
                                 "tf_start": tf_s, "tf_end": tf_e,
                                 "start_curve": sc, "end_curve": ec, "T1": T1, "T2": T2})
        else:
            for fpath in get_aging_files(cfg):
                try:
                    Ta = parse_Ta(fpath, cfg)
                except (ValueError, IndexError):
                    continue
                if Ta not in cfg["refs"]:
                    continue
                ri = cfg["refs"][Ta]
                if not ri["start"] or not ri["end"]:
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                data = load_processed_data(fpath, bg, cfg["temp_poly"])
                rep = parse_rep(fpath)

                ss = [s for s in ri["start"] if s in data]
                es = [s for s in ri["end"]   if s in data]
                if not ss or not es:
                    continue
                sc, ec = data[ss[-1]], data[es[-1]]
                tf_s, tf_e = compute_Tf_safe(sc, T1, T2), compute_Tf_safe(ec, T1, T2)
                if not (tf_in_range(tf_s, T1, T2) and tf_in_range(tf_e, T1, T2)):
                    continue
                rep_str = f" n{rep}" if rep > 0 else ""
                examples.append({"label": f"{cfg['label']}{rep_str}", "Ta": Ta,
                                 "delta_tf": tf_e - tf_s, "tf_start": tf_s, "tf_end": tf_e,
                                 "start_curve": sc, "end_curve": ec, "T1": T1, "T2": T2})

            for extra in cfg.get("extra_aging_files", []):
                Ta, ri = extra["Ta"], extra["refs"]
                if not ri.get("start") or not ri.get("end"):
                    continue
                T1, T2 = get_T1_T2(cfg, Ta)
                data = load_processed_data(extra["path"], bg, cfg["temp_poly"])
                ss = [s for s in ri["start"] if s in data]
                es = [s for s in ri["end"]   if s in data]
                if not ss or not es:
                    continue
                sc, ec = data[ss[-1]], data[es[-1]]
                tf_s, tf_e = compute_Tf_safe(sc, T1, T2), compute_Tf_safe(ec, T1, T2)
                if not (tf_in_range(tf_s, T1, T2) and tf_in_range(tf_e, T1, T2)):
                    continue
                examples.append({"label": f"{cfg['label']} (extra)", "Ta": Ta,
                                 "delta_tf": tf_e - tf_s, "tf_start": tf_s, "tf_end": tf_e,
                                 "start_curve": sc, "end_curve": ec, "T1": T1, "T2": T2})

    examples.sort(key=lambda x: abs(x["delta_tf"]), reverse=True)
    top5 = examples[:5]

    print("\n  Top 5 shifts:")
    for rank, ex in enumerate(top5, 1):
        print(f"    {rank}. {ex['label']:<40s} Ta={ex['Ta']:5.1f}  "
              f"ΔTf={ex['delta_tf']:+.2f}°C  (Tf: {ex['tf_start']:.1f} → {ex['tf_end']:.1f})")

    fig, axes = plt.subplots(2, 5, figsize=(25, 8))

    for i, ex in enumerate(top5):
        T_s, dsc_s = ex["start_curve"]["T"], ex["start_curve"]["dsc"]
        T_e, dsc_e = ex["end_curve"]["T"],   ex["end_curve"]["dsc"]
        T1, T2 = ex["T1"], ex["T2"]

        ax_raw = axes[0, i]
        ax_raw.plot(T_s, dsc_s, lw=1.2, label="Start ref")
        ax_raw.plot(T_e, dsc_e, lw=1.2, label="End ref")
        ax_raw.set_xlim(T1[0], T2[1])
        ax_raw.set_title(f"{ex['label']}\n$T_a$={ex['Ta']}°C, $\\Delta T_f$={ex['delta_tf']:+.2f}°C", fontsize=8)
        ax_raw.legend(fontsize=7); ax_raw.tick_params(labelsize=7)
        if i == 0:
            ax_raw.set_ylabel("Heat flow / mW", fontsize=9)

        ax_norm = axes[1, i]
        pk_s, pk_e = np.max(dsc_s), np.max(dsc_e)
        if pk_s > 0 and pk_e > 0:
            ax_norm.plot(T_s, dsc_s / pk_s, lw=1.2, label="Start ref")
            ax_norm.plot(T_e, dsc_e / pk_e, lw=1.2, label="End ref")
        ax_norm.set_xlim(T1[0], T2[1])
        ax_norm.set_title("Normalised", fontsize=8)
        ax_norm.legend(fontsize=7); ax_norm.set_xlabel("T / °C", fontsize=8); ax_norm.tick_params(labelsize=7)
        if i == 0:
            ax_norm.set_ylabel("Normalised heat flow", fontsize=9)

    fig.suptitle("Top 5 largest reference $T_f$ shifts: raw and normalised heating curves",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "fig4_heating_curves.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig4_heating_curves.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Analysis 5:  Final-battery start refs vs pristine 75°C seg 9
# ═══════════════════════════════════════════════════════════════════════

def analysis_start_refs_vs_pristine():
    print("\n" + "=" * 70)
    print("Analysis 5: Final-battery start refs vs pristine 75°C seg 9")
    print("=" * 70)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    for cfg in UV_DATASETS:
        if "start_ref_file" not in cfg:
            continue
        bg = prepare_background(cfg)
        curve = load_ref_file(cfg["start_ref_file"], bg, cfg["temp_poly"])
        if curve is not None:
            ax.plot(curve["T"], curve["dsc"], lw=1.2, alpha=0.85,
                    label=f'{cfg["label"]} start ref')
            print(f"  {cfg['label']:<42s}  start ref loaded")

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
    fig.savefig(SAVE_DIR / "fig5_start_refs_vs_pristine.png", dpi=150, bbox_inches="tight")
    print(f"\n  → Saved fig5_start_refs_vs_pristine.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    analysis_delta_tf()
    analysis_multiref_trajectory()
    analysis_all_ref_tf()
    analysis_seg9_tf()
    analysis_top_shifts()
    analysis_start_refs_vs_pristine()
    print("\n✓ All analyses complete.")
