"""
Shared data-loading and Tf-computation pipeline for the reference Tf analysis.

All functions here operate on the dataset configuration dicts defined in
sample_registry.py and delegate to the general-purpose routines in codebase/.
"""

import glob
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codebase"))

from data_parser import parse_mettler_dsc_txt_file, extract_T_and_dsc
from fictive_temp_functions import fictive_temperature
from utils import average_curves, subtract_background, slice_curve_idx

from .sample_registry import CUT_IDX


def get_T1_T2(cfg, Ta):
    """Return (T1, T2) baseline ranges for a given Ta, using per-Ta overrides if available."""
    T1 = cfg.get("T1_by_Ta", {}).get(Ta, cfg["T1"])
    T2 = cfg.get("T2_by_Ta", {}).get(Ta, cfg["T2"])
    return T1, T2


def prepare_background(cfg):
    """Load (and average if multiple), then temperature-correct background(s)."""
    curves = {}
    for i, bg_path in enumerate(cfg["bg_files"]):
        bg_data = extract_T_and_dsc(parse_mettler_dsc_txt_file(str(bg_path)))
        curves[i] = average_curves(bg_data)
    bg_curve = average_curves(curves) if len(curves) > 1 else curves[0]
    a, b = cfg["temp_poly"]
    bg_curve["T"] = a + b * bg_curve["T"] + bg_curve["T"]
    return bg_curve


def load_processed_data(file_path, bg_curve, temp_poly, cut_idx=CUT_IDX):
    """Parse, temperature-correct, clip leading points, background-subtract."""
    data = extract_T_and_dsc(parse_mettler_dsc_txt_file(str(file_path)))
    a, b = temp_poly
    for curve in data.values():
        curve["T"] = a + b * curve["T"] + curve["T"]
    for key in data:
        data[key] = slice_curve_idx(data[key], i_start=cut_idx)
    return subtract_background(data, bg_curve)


def load_ref_file(file_path, bg_curve, temp_poly):
    """Parse a standalone reference file and return the corrected heating segment."""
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
    """Compute fictive temperature, returning NaN on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fictive_temperature(curve, T1, T2)["Tf"]
    except Exception:
        return np.nan


def get_aging_files(cfg):
    """Return sorted list of aging data files matching the config glob."""
    return sorted(glob.glob(str(cfg["path"] / cfg["file_glob"])))


def parse_Ta(file_path, cfg):
    """Extract annealing temperature from a filename using the config's parser."""
    return cfg["Ta_parser"](file_path)


def parse_rep(file_path):
    """Extract repetition number (nX) from the end of a filename."""
    m = re.search(r"n(\d+)\.txt$", Path(file_path).name)
    return int(m.group(1)) if m else 0


def get_ref_list(cfg, Ta):
    """Full ordered list of reference segments for a file at the given Ta."""
    if cfg.get("all_ref_segs") and Ta in cfg["all_ref_segs"]:
        return cfg["all_ref_segs"][Ta]
    if Ta in cfg.get("refs", {}):
        r = cfg["refs"][Ta]
        return r.get("start", []) + r.get("end", [])
    return []


def tf_in_range(tf, T1, T2):
    """Check whether Tf falls between the glass and liquid baseline regions."""
    return T1[1] < tf < T2[0]
