import pandas as pd
import os

BASE = os.path.join(os.path.dirname(__file__), "..")

# --- English SMS dataset ---
sms_path = os.path.join(BASE, "data", "raw", "sms_spam.tsv")
df_en = pd.read_csv(sms_path, sep="\t", header=None, names=["label", "text"],
                    encoding="utf-8")
df_en = df_en[["text", "label"]].copy()
df_en["language"] = "en"

# --- Albanian dataset ---
al_path = os.path.join(BASE, "data", "albanian_scams.csv")
df_al = pd.read_csv(al_path, encoding="utf-8")
df_al["language"] = "sq"

# --- Merge ---
df_combined = pd.concat([df_en, df_al], ignore_index=True)
df_combined = df_combined[["text", "label", "language"]]

out_path = os.path.join(BASE, "data", "combined.csv")
df_combined.to_csv(out_path, index=False, encoding="utf-8")

print(f"Combined dataset: {len(df_combined)} rows")
print(f"  English rows : {len(df_en)}")
print(f"  Albanian rows: {len(df_al)}")
print(f"\nLabel distribution:\n{df_combined.groupby(['language','label']).size().to_string()}")
print(f"\nFirst 10 rows:\n{df_combined.head(10).to_string(index=False)}")
