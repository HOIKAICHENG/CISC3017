import json
from pathlib import Path
import pandas as pd

# [FIXED] Updated path to shared data/ folder at repository root
base = Path(__file__).resolve().parent.parent / "data"
df = pd.read_excel(base / "inclass_dataset.xlsx", sheet_name="Sheet1")

def grab(s, key):
    try:
        return json.loads(s).get(key, "") or ""
    except Exception:
        return ""

df["seq"] = df["Method"].map(lambda s: grab(s, "sequencing"))
df["ident"] = df["Method"].map(lambda s: grab(s, "identification"))
df["ver"] = df["Method"].map(lambda s: grab(s, "verification"))
df["sc"] = df["Method"].map(lambda s: grab(s, "singlecell"))
df["high"] = (df["Score"] >= 1).astype(int)
print("score x sequencing\n", pd.crosstab(df["seq"], df["Score"]))
print("high rate seq\n", df.groupby("seq")["high"].agg(["mean", "count"]))
print("high rate verification nonempty", df.assign(v=df["ver"].ne("")).groupby("v")["high"].mean())
print("high rate singlecell\n", df.groupby(df["sc"].replace("", "blank"))["high"].agg(["mean", "count"]))
print("mean score by mhc gene\n", df.groupby(["MHC class", "Gene"])["Score"].agg(["mean", "count"]))
