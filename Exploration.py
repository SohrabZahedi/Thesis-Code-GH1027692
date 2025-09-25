import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch

#  Paths
FILE_PATH = Path(r"C:/Users/Desktop/Projects/sohrab/Final Model/Extracted Data.xlsx")
OUT_DIR   = Path(r"C:/Users/Desktop/Projects/sohrab/Final Model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Typography
def set_preferred_font():
    """
    Pick a sensible sans-serif font if available.
    We keep unicode-minus disabled so negative signs render cleanly across fonts.
    """
    preferred = ["Tahoma", "DejaVu Sans", "Arial", "Calibri"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10

set_preferred_font()

# Number normalizer
# Map Persian/Arabic Indic to ASCII
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC  = "٠١٢٣٤٥٦٧٨٩"
_ASCII   = "0123456789"
_DIGIT_TRANS = str.maketrans((_PERSIAN + _ARABIC), (_ASCII * 2))

# Strings that should be treated as missing
_MISSING_TOKENS = {"", "none", "nan", "null", "بدون", "نامشخص"}

def normalize_number(value):

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    s = str(value).strip()
    if s.lower() in _MISSING_TOKENS:
        return np.nan

    # Translate non-ASCII digits
    s = s.translate(_DIGIT_TRANS)

    # Remove percent signs and Persian comma variations
    s = s.replace("%", "").replace("٪", "").replace("،", ",")

    # Keep only digits, dot, minus, comma
    s = re.sub(r"[^0-9\.\-,]", "", s)

    # Drop thousands separators
    s = s.replace(",", "")

    # If multiple dots exist, merge all but the last into the integer part
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]

    # Guard against empty/invalid leftovers like ".", "-", "-.", etc.
    if s in {"", ".", "-", "-.", ".-"}:
        return np.nan

    try:
        return float(s)
    except Exception:
        return np.nan

#  I/O 
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return pd.read_excel(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read Excel: {e}")

#  Preparation 
REQUIRED_COLS = ["IRR", "NPV", "DiscountRate"]

def prepare_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate columns, normalize numeric fields, derive helper columns,
    and return cleaned dataframes for charting.
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df.copy()

    # Keep raw values and normalize numerics
    for col in REQUIRED_COLS:
        df[f"{col}_raw"] = df[col]
        df[col] = df[col].apply(normalize_number)

    if "file" in df.columns:
        df["Company"] = (
            df["file"].astype(str)
            .str.replace(".docx", "", case=False, regex=False)
            .str.strip()
        )
    else:
        df["Company"] = df.index.astype(str)

    # Industry column fallback
    if "Industry" in df.columns:
        df["Industry"] = df["Industry"].astype(str).str.strip().replace({"": "Unknown"})
    else:
        df["Industry"] = "Unknown"

    # Key metric: spread between IRR and discount rate
    df["IRR_minus_Discount"] = df["IRR"] - df["DiscountRate"]

    # Filter rows needed for charts
    chart1 = df.dropna(subset=["IRR", "DiscountRate", "IRR_minus_Discount"]).copy()
    chart2 = df.dropna(subset=["NPV", "DiscountRate", "IRR"]).copy()  # kept for future use

    # Sort by industry then company for grouped plotting
    industry_order = list(chart1["Industry"].dropna().unique())
    chart1["Industry"] = pd.Categorical(chart1["Industry"], categories=industry_order, ordered=True)
    chart1 = chart1.sort_values(["Industry", "Company"]).reset_index(drop=True)

    return chart1, chart2

# Plotting
def plot_irr_minus_discount(chart1: pd.DataFrame, out_dir: Path) -> Path:

    if chart1.empty:
        raise ValueError("No data available to plot IRR − DiscountRate.")

    plt.close("all")
    fig, ax = plt.subplots(figsize=(20, 8))

    positions, labels = [], []
    current = 0
    gap = 1                 # visual gap between industries
    bar_width = 0.85
    legend_handles = []

    # One color per industry using Matplotlib's default color cycle
    for industry in chart1["Industry"].cat.categories:
        subset = chart1[chart1["Industry"] == industry]
        if subset.empty:
            continue

        x = np.arange(current, current + len(subset))
        positions.extend(x.tolist())
        labels.extend(subset["Company"].tolist())

        bars = ax.bar(x, subset["IRR_minus_Discount"].to_numpy(), width=bar_width)
        color = bars[0].get_facecolor()
        legend_handles.append(Patch(facecolor=color, label=str(industry)))

        current += len(subset) + gap

    # Baseline at zero to quickly spot negative spreads
    ax.axhline(0, color="black", linewidth=0.8)

    # Axes & labels
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("IRR − Discount Rate")
    ax.set_title(
        "IRR minus Discount Rate by Company (grouped by Industry)\n"
    )

    # Legend docked outside for readability
    ax.legend(handles=legend_handles, title="Industry", bbox_to_anchor=(1.02, 1), loc="upper left")

    # Layout tuning
    plt.subplots_adjust(bottom=0.28, right=0.78)
    plt.tight_layout()

    out_path = out_dir / "IRR-Discount by company and grouped by industry.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    print("Reading Excel…")
    df = load_data(FILE_PATH)

    print("Cleaning & preparing data…")
    chart1, _ = prepare_dataframe(df)

    print("Plotting IRR − Discount Rate chart…")
    out_path = plot_irr_minus_discount(chart1, OUT_DIR)

    print(f"Done. Saved figure to: {out_path}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error:", e)
