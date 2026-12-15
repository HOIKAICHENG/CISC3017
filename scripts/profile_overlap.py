from pathlib import Path  # [FIXED] Removed unused json import
import pandas as pd

# [FIXED] Updated path to shared data/ folder at repository root
base = Path(__file__).resolve().parent.parent / "data"
a = pd.read_excel(base / "inclass_dataset.xlsx", sheet_name="Sheet1")
b = pd.read_excel(base / "out-of-class dataset.xlsx", sheet_name="Sheet1")

def keyframe(df):
    # [FIXED] Fill NaN before string concatenation to avoid Pandas StringDtype NaN propagation
    cols = ["Gene", "CDR3", "V", "J", "Epitope", "MHC A"]
    parts = [df[c].fillna("MISSING").astype(str).str.strip() for c in cols]
    return parts[0] + "|" + parts[1] + "|" + parts[2] + "|" + parts[3] + "|" + parts[4] + "|" + parts[5]

ka, kb = set(keyframe(a)), set(keyframe(b))
print("unique keys in", len(ka), "out", len(kb), "intersection", len(ka & kb))
# [FIXED] Corrected misleading label ('unique' -> 'dup rows')
print("in rows", len(a), "dup rows", a.duplicated().sum())
print("out rows", len(b), "dup rows", b.duplicated().sum())

for name, df in [("in", a), ("out", b)]:
    df = df.copy()
    df["cdr3_len"] = df["CDR3"].astype(str).str.len()
    print("\n", name, "length by gene")
    print(df.groupby("Gene")["cdr3_len"].agg(["count", "mean", "std", "median"]))
    print(name, "score>=1 rate by gene")
    df["high"] = (df["Score"] >= 1).astype(int)
    print(df.groupby("Gene")["high"].mean())
    print(name, "score>=1 by mhc")
    print(df.groupby("MHC class")["high"].mean())
    print(name, "length by mhc")
    print(df.groupby("MHC class")["cdr3_len"].agg(["count", "mean", "std"]))
