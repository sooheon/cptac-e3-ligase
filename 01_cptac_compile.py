"""
Download all CPTAC cancer proteomics matrices and combine into one DataFrame.
"""

import pandas as pd
import cptac


# All available cancer datasets in CPTAC
CANCER_DATASETS = {
    "brca": cptac.Brca,
    "ccrcc": cptac.Ccrcc,
    "coad": cptac.Coad,
    "gbm": cptac.Gbm,
    "hnscc": cptac.Hnscc,
    "lscc": cptac.Lscc,
    "luad": cptac.Luad,
    "ov": cptac.Ov,
    "pdac": cptac.Pdac,
    "ucec": cptac.Ucec,
}

#%%
def get_all_proteomics(source="bcm"):
    all_proteomics = []

    for cancer_name, dataset_class in CANCER_DATASETS.items():
        print(f"Loading {cancer_name.upper()}...")
        try:
            dataset = dataset_class()
            proteomics_sources = dataset.list_data_sources()
            proteomics = dataset.get_proteomics(source)

            # Flatten multi-level columns if present
            if isinstance(proteomics.columns, pd.MultiIndex):
                proteomics.columns = [
                    "_".join(str(c) for c in col).strip("_")
                    for col in proteomics.columns.values
                ]

            # Add cancer type identifier
            proteomics = proteomics.copy()
            proteomics["cancer_type"] = cancer_name.upper()

            all_proteomics.append(proteomics)
            print(f"  -> {len(proteomics)} samples, {len(proteomics.columns) - 1} proteins")

        except Exception as e:
            print(f"  -> Error loading {cancer_name}: {e}")

    return all_proteomics


#%%
print("\nCombining all datasets...")
all_proteomics = get_all_proteomics("bcm")
all_proteomics_umich = get_all_proteomics("umich")

combined = pd.concat(all_proteomics, axis=0, join="outer")

# Move cancer_type to first column
cols = ["cancer_type"] + [c for c in combined.columns if c != "cancer_type"]
combined = combined[cols]

print(f"\nFinal combined dataset: {len(combined)} samples, {len(combined.columns) - 1} proteins")

#%%
# Drop proteins missing in >50% of samples
missing_frac = combined.drop(columns=["cancer_type"]).isna().mean(axis=0)

keep_proteins = missing_frac[missing_frac <= 0.50].index
dropped_proteins = missing_frac[missing_frac > 0.50].index

combined_filt = pd.concat(
    [combined[["cancer_type"]], combined[keep_proteins]],
    axis=1
)

print(f"Kept proteins: {len(keep_proteins)}")
print(f"Dropped proteins: {len(dropped_proteins)}")
print(f"Filtered dataset: {combined_filt.shape[0]} samples, {combined_filt.shape[1] - 1} proteins")


#%%
import numpy as np
import matplotlib.pyplot as plt

# Missingness per protein (exclude cancer_type)
miss = combined.drop(columns=["cancer_type"]).isna().mean(axis=0)

fig, ax = plt.subplots(figsize=(8, 5))

# Smooth "curve" via sorted values (empirical CDF-style)
x = np.sort(miss.values)
y = np.arange(1, len(x) + 1) / len(x)
ax.plot(x, y, lw=2)
ax.set_xlabel("Missing fraction per protein")
ax.set_ylabel("Fraction of proteins (ECDF)")
ax.set_title("Missingness distribution (proteins)")
ax.grid(True, alpha=0.3)

# Optional reference lines (edit/remove)
for thr in [0.1, 0.2, 0.3, 0.5]:
    ax.axvline(thr, color="k", ls="--", lw=1, alpha=0.4)
    ax.text(thr, 0.02, f"{thr:.1f}", rotation=90, va="bottom", ha="right", fontsize=9)

plt.tight_layout()
plt.show()


#%%
df1 = combined_filt.iloc[:, 0]
df2 = combined_filt.iloc[:, 1:]


df2.T.to_csv("out/abundance_nafilt50.csv")
df1.to_csv("out/samples_nafilt50.csv")

#%%
# Annotate samples as normal or tumor based on .N suffix
samples_df = pd.DataFrame({
    "cancer_type": df1,
    "sample_type": ["normal" if idx.endswith(".N") else "tumor" for idx in df1.index]
})
samples_df.to_csv("out/samples_annotated.csv")

# Also save annotated version of nafilt50 samples
samples_df.to_csv("out/samples_nafilt50_annotated.csv")

print(f"\nSample type counts:")
print(samples_df["sample_type"].value_counts())