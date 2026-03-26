# Flash DSC — UV-PET Crosslinking Study

## Project overview

This project analyses calorimetry data from a Mettler FlashDSC 1 to test the
hypothesis that **UV-irradiated PET undergoes crosslinking during calorimetric
analysis**.  Radical or other reactive species frozen in the glass gain mobility
upon heating and react, causing the glass transition temperature (as represented
by the fictive temperature, Tf) to increase with time/aging/number of heating
cycles.  This phenomenon is the subject of a planned publication.

## Key scientific concepts

- **Fictive temperature (Tf):** the temperature at which a supercooled liquid
  would have the same enthalpy as the glass.  Computed via the equal-area
  method in the DSC transition region.
- **Glass transition (Tg):** temperature region where an amorphous material
  transitions from glassy to liquid-like behaviour.
- **Reference scan:** a heating curve from the quenched glass with no prior
  aging.  Experiments typically include multiple references at the start and
  end.  Changes in Tf between start and end references are evidence of sample
  degradation during the measurement.
- **Isothermal aging:** the sample is held at a given annealing temperature
  (Ta), then a full heating scan is taken, then the sample is quenched back
  into the glass and brought up to Ta again.  Repeated for different aging
  times.  Tf is extracted from each heating curve.
- **Step response (dynamics):** the heating programme steps down in temperature
  2 °C at a time through the glass transition; a complex Cp can be extracted.

## Sample naming conventions

| Code   | Meaning                        |
|--------|--------------------------------|
| `5U`   | UV-irradiated                  |
| `5D`   | Dark control (pristine)        |
| `conA` | 1 week UV exposure             |
| `conC` | 1 month UV exposure            |
| `conF` | 3 months UV exposure           |
| `conH` | 5 months UV exposure           |
| `conK` | 8 months UV exposure           |

## Flash chip identifiers and temperature corrections

Each chip has its own temperature correction polynomial applied as
`T_corrected = a + b * T_raw + T_raw`, where `(a, b)` is the `temp_poly`
tuple stored in the dataset config.

| Chip  | Material          | Static correction (a) | Dynamic (b) |
|-------|-------------------|-----------------------|-------------|
| 58850 | Pristine (5D)     | 8.0 °C                | 0           |
| 58851 | UV 5 mo (5U conH) | 9.205 °C              | 0           |
| 58852 | UV final battery  | 10.88 °C              | 0           |

## Data characteristics and known issues

- Flash DSC uses **nanograms** of sample; results are highly dependent on
  sampling location.
- Later experiments (final battery on chip 58852) show less Tg shift —
  likely because sampling was more careful, taking only from the UV-exposed
  surface where reactive species may already be consumed.
- Earliest measurements (58851 campaign) sometimes show **two glass
  transitions**, likely from scraping too deep and sampling both the
  UV-degraded surface and the pristine interior.
- The **chemical gradient** in the sample is believed to be very steep
  (UV damage concentrated at the surface), but this has not yet been
  confirmed experimentally.
- Data files are messy: it is not always clear which files correspond to
  one sample vs another from the same piece of plastic.  The source piece
  is always clear.

## Repository structure

```
FlashDSC/
├── codebase/                  # General-purpose DSC library (reusable)
│   ├── data_parser.py         #   Mettler .txt file parser
│   ├── fictive_temp_functions.py  # Tf calculation & baseline correction
│   ├── step_response.py       #   Complex Cp from step-response data
│   ├── utils.py               #   Curve averaging, bg subtraction, slicing
│   ├── data_saver.py          #   CSV export
│   └── analysis_summary.py    #   14-step interactive analysis pipeline
│
├── analysis/                  # This study's analysis pipeline
│   ├── sample_registry.py     #   All dataset configs, ref-segment maps,
│   │                          #   chip corrections, UV colour helpers
│   ├── helpers.py             #   Data-loading pipeline (imports codebase/)
│   ├── ref_tf_figures.py      #   6 figures for the crosslinking paper
│   ├── tf_vs_exposure.py      #   Tf vs irradiation duration figure
│   └── figs/                  #   Generated figure output
│
├── notebooks/                 # Jupyter notebooks for exploration
├── Data/                      # Raw Mettler DSC .txt exports + pickles
└── README.md
```

### analysis/ module details

- **sample_registry.py** — Single source of truth for all dataset
  configurations.  Each config dict contains: file paths, background files,
  temperature correction polynomial, T1/T2 baseline ranges (with per-Ta
  overrides), reference segment numbers, UV exposure duration, and a
  filename parser for extracting Ta.  Modify this file when adding new
  datasets.

- **helpers.py** — Shared data-loading functions that combine parsing
  (from `codebase/data_parser`), temperature correction, leading-point
  trimming, and background subtraction into a single pipeline.  Also
  contains `compute_Tf_safe()` for robust Tf extraction.

- **ref_tf_figures.py** — Generates all 6 figures for the crosslinking
  paper.  Run with `python3 -m analysis.ref_tf_figures` from the repo root.

- **tf_vs_exposure.py** — Generates the Tf vs irradiation duration figure.
  Run with `python3 -m analysis.tf_vs_exposure` from the repo root.

### codebase/ module details

- **data_parser.py** — Parses multi-segment Mettler DSC .txt exports into
  nested dicts keyed by segment number.  Each segment contains T, dsc
  arrays plus metadata.  `extract_T_and_dsc()` pulls out just the
  temperature and heat-flow signal.

- **fictive_temp_functions.py** — Core Tf math: `fictive_temperature()`
  implements equal-area construction; `baseline_correction()` does
  piecewise linear correction using reference curves.

- **analysis_summary.py** — 14-step interactive pipeline from raw file
  to Tf results.  Saves summary dicts to pickle.  Used by the aging
  notebooks.

## Data format

Mettler DSC .txt exports contain multiple segments per file.  The parser
returns a nested dict:

```python
{
    segment_number: {
        "segment_number": int,
        "raw_curve_name": str,
        "units": {"Ts": "°C", "Value": "mW", ...},
        "data": {"Ts": ndarray, "Value": ndarray, ...},
        "sample": str,
        "method": str,
        "dTs(T)": str,  # temperature calibration polynomial
    }
}
```

After `extract_T_and_dsc()`:
```python
{segment_number: {"T": ndarray, "dsc": ndarray}}
```

## Data directory layout

```
Data/
├── 58850_5D_conH/             # Pristine: 8 aging temps (39–77.5 °C)
├── 58851_5U_conH/             # UV 5 mo, early campaign: 8 aging temps
│   ├── new_sample/
│   └── test/
├── 58852 final battery/       # UV final battery
│   ├── 5U_conA/               #   1 week, Ta=75 °C
│   ├── 5U_conC/               #   1 month, Ta=80 °C
│   ├── 5U_conF/               #   3 months, Ta=90 °C
│   ├── 5U_conH/               #   5 months, Ta=92.5 °C
│   └── 5U_conK/               #   8 months, Ta=110 °C
├── 58852_5U_conH/             # Separate conH (step response + aging)
├── 58852_5U_conK/             # Separate conK: Ta=110, Ta=95
└── 5D_conH/                   # Alternate pristine dataset
```

## Running analyses

All scripts should be run from the **repo root** using module syntax:

```bash
python3 -m analysis.ref_tf_figures    # generates 6 PNGs in analysis/figs/
python3 -m analysis.tf_vs_exposure    # generates 1 PNG in analysis/figs/
```

## Reference-segment conventions

- **Final battery** experiments embed references within the aging file at
  segments `[5, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99, 109, 113]`.
  They also have standalone start/end reference files.
- **58851 campaign** has per-Ta reference segment lists (see
  `_5U_58851_ALL_REFS` in `sample_registry.py`).
- **Pristine** experiments use only start (`[5, 9]`) and end references
  embedded in the aging file.  Ta=39 has a separate end-of-aging file.

## Figures produced

| Figure | Filename | Description |
|--------|----------|-------------|
| 1 | `fig1_delta_tf.png` | ΔTf per experiment; pristine vs UV coloured by dose |
| 2 | `fig2_multiref_trajectory.png` | Tf drift within individual experiments |
| 3 | `fig3_cumulative_tf.png` | All ref Tf vs irradiation duration |
| 3b | `fig3b_cumulative_tf_seg9.png` | Seg-9 Tf vs irradiation duration |
| 4 | `fig4_heating_curves.png` | Top 5 Tf shifts: raw & normalised curves |
| 5 | `fig5_start_refs_vs_pristine.png` | Final-battery start refs vs pristine |
| 6 | `fig_tf_vs_exposure.png` | Chronologically ordered Tf vs exposure |
