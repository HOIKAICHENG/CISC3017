import json
from pathlib import Path  # [FIXED] Removed unused Counter import

import pandas as pd

# [FIXED] Updated path to shared data/ folder at repository root
base = Path(__file__).resolve().parent.parent / "data"
files = {
    "inclass": base / "inclass_dataset.xlsx",
    "outof": base / "out-of-class dataset.xlsx",
}

def load(p):
    df = pd.read_excel(p, sheet_name="Sheet1")
    return df

for name, path in files.items():
    df = load(path)
    print("\n========", name, df.shape)
    print("columns", list(df.columns))
    print("nulls\n", df.isna().sum().to_string())
    for col in ["Gene", "Species", "MHC class", "Epitope gene", "Epitope species", "Score"]:
        vc = df[col].astype(str).value_counts(dropna=False)
        print(f"\n-- {col} nunique={df[col].nunique(dropna=False)} --")
        print(vc.head(15).to_string())
    df["cdr3_len"] = df["CDR3"].astype(str).str.len()
    print("\nCDR3 length describe\n", df["cdr3_len"].describe().to_string())
    # parse a few meta fields
    def grab(s, key):
        try:
            return json.loads(s).get(key, "")
        except Exception:
            return ""
    meta = df["Meta"].map(lambda s: grab(s, "subject.cohort"))
    tissue = df["Meta"].map(lambda s: grab(s, "tissue"))
    subset = df["Meta"].map(lambda s: grab(s, "cell.subset"))
    method = df["Method"].map(lambda s: grab(s, "identification"))
    seq = df["Method"].map(lambda s: grab(s, "sequencing"))
    print("\ncohort top", meta.value_counts().head(8).to_string())
    print("tissue top", tissue.value_counts().head(8).to_string())
    print("subset top", subset.value_counts().head(8).to_string())
    print("identification top", method.value_counts().head(8).to_string())
    print("sequencing top", seq.value_counts().head(8).to_string())
    print("MHC A top", df["MHC A"].astype(str).value_counts().head(8).to_string())
    print("score x mhc\n", pd.crosstab(df["Score"], df["MHC class"]))
    print("gene x mhc\n", pd.crosstab(df["Gene"], df["MHC class"]))
