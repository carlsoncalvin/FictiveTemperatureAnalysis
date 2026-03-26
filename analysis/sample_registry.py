"""
Dataset configurations for UV-irradiated PET calorimetry study.

Centralises all sample metadata, file paths, temperature corrections,
reference-segment maps, and baseline-range parameters.

Naming conventions
------------------
- 5U = UV-irradiated, 5D = dark control (pristine)
- conA/C/F/H/K = irradiation duration (1 wk / 1 mo / 3 mo / 5 mo / 8 mo)
- 58850 / 58851 / 58852 = flash chip identifiers

Chip temperature corrections
-----------------------------
- 58850 (pristine):  static = 156.6 − 145.6 − 3 = 8.0 °C
- 58851 (5U, 5 mo):  static = 156.6 − 147.395 = 9.205 °C
- 58852 (final bat.): static = 156.6 − 145.72 = 10.88 °C
"""

from pathlib import Path

import matplotlib.cm as cm
from matplotlib.colors import Normalize

# ── Paths & constants ─────────────────────────────────────────────────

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


def _fb_refs(Ta, start=(5, 9), end=(109, 113)):
    """Build refs dict for a single-Ta final-battery condition."""
    return {Ta: {"start": list(start), "end": list(end)}}


# ── Dataset configurations ────────────────────────────────────────────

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

# ── UV colormap helpers ───────────────────────────────────────────────

_UV_MONTHS = sorted({d["uv_months"] for d in UV_DATASETS})
_UV_CMAP = cm.plasma
_UV_NORM = Normalize(vmin=0, vmax=max(_UV_MONTHS))


def uv_color(months):
    """Map irradiation duration (months) to a colour via the plasma cmap."""
    return _UV_CMAP(_UV_NORM(months))
