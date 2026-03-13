#!/usr/bin/env python3
"""
E3 Ligase Expression Analysis in CPTAC Cancer Proteomics Data

Analyzes expression of E3 ubiquitin ligase components (targets for molecular glue degraders
and PROTACs) across normal and tumor samples from 10 CPTAC cancer types.

Outputs:
- Hierarchical clustermap of E3 ligase expression
- Differential expression analysis (tumor vs normal)
- Cancer/tissue selectivity heatmaps
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Output directory
OUT_DIR = Path("out/e3_analysis")
OUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# E3 LIGASE GENE LISTS
# =============================================================================

# Core E3 ligase components targeted by molecular glue degraders and PROTACs
E3_LIGASE_GENES = {
    # CRL4-CRBN complex (IMiD targets)
    "CRL4_CRBN": [
        "CRBN",      # Cereblon - direct IMiD target
        "DDB1",      # DNA damage-binding protein 1
        "CUL4A",     # Cullin 4A
        "CUL4B",     # Cullin 4B
        "RBX1",      # RING-box protein 1
    ],

    # CRL4-DCAF substrate receptors
    "DCAF_RECEPTORS": [
        "DCAF1", "DCAF2", "DCAF3", "DCAF4", "DCAF5", "DCAF6", "DCAF7",
        "DCAF8", "DCAF10", "DCAF11", "DCAF12", "DCAF13", "DCAF15", "DCAF16", "DCAF17",
        "DDA1",      # DDB1 and CUL4-associated factor
    ],

    # CRL2-VHL complex (HIF degradation, PROTAC target)
    "CRL2_VHL": [
        "VHL",       # Von Hippel-Lindau - major PROTAC E3 ligase
        "ELOB",      # Elongin B (TCEB2)
        "ELOC",      # Elongin C (TCEB1)
        "CUL2",      # Cullin 2
        "CUL5",      # Cullin 5
    ],

    # SCF complex components
    "SCF_COMPLEX": [
        "SKP1",      # S-phase kinase-associated protein 1
        "SKP2",      # S-phase kinase-associated protein 2 (F-box)
        "CUL1",      # Cullin 1
        "FBXW7",     # F-box/WD repeat protein 7
        "FBXW11",    # F-box/WD repeat protein 11 (beta-TrCP2)
        "BTRC",      # Beta-transducin repeat containing (beta-TrCP1)
        "FBXO2", "FBXO3", "FBXO4", "FBXO5", "FBXO6", "FBXO7", "FBXO9",
        "FBXO10", "FBXO11", "FBXO17", "FBXO21", "FBXO22", "FBXO25", "FBXO28",
        "FBXO30", "FBXO31", "FBXO32", "FBXO33", "FBXO38", "FBXO42", "FBXO44",
    ],

    # IAP family (SMAC mimetic targets)
    "IAP_FAMILY": [
        "BIRC2",     # cIAP1
        "BIRC3",     # cIAP2
        "BIRC5",     # Survivin
        "BIRC6",     # BRUCE/Apollon
        "BIRC7",     # ML-IAP
        "XIAP",      # X-linked IAP
    ],

    # MDM2/MDMX (p53 regulation, PROTAC targets)
    "MDM_FAMILY": [
        "MDM2",      # Mouse double minute 2
        "MDM4",      # MDMX
    ],

    # KEAP1-NRF2 (oxidative stress response)
    "KEAP1_NRF2": [
        "KEAP1",     # Kelch-like ECH-associated protein 1
        "NFE2L2",    # NRF2
        "CUL3",      # Cullin 3
    ],

    # APC/C complex (cell cycle regulation)
    "APC_COMPLEX": [
        "ANAPC1", "ANAPC2", "ANAPC4", "ANAPC5", "ANAPC7", "ANAPC10",
        "ANAPC11", "ANAPC13", "ANAPC15", "ANAPC16",
        "CDC20",     # Cell division cycle 20
        "FZR1",      # CDH1/Fizzy-related protein 1
    ],

    # HECT domain E3 ligases
    "HECT_LIGASES": [
        "NEDD4", "NEDD4L",   # NEDD4 family
        "WWP1", "WWP2",       # WW domain-containing
        "ITCH",               # Itchy E3 ubiquitin protein ligase
        "SMURF1", "SMURF2",   # SMAD ubiquitination regulatory factor
        "HECTD1", "HECTD2", "HECTD3", "HECTD4",
        "HERC1", "HERC2", "HERC3", "HERC4", "HERC5", "HERC6",
        "HUWE1",              # HECT, UBA and WWE domain containing
        "UBE3A",              # E6-AP (Angelman syndrome)
        "UBE3B", "UBE3C",
        "TRIP12",             # Thyroid hormone receptor interactor 12
    ],

    # RING finger E3 ligases
    "RING_LIGASES": [
        "RNF2", "RNF4", "RNF5", "RNF6", "RNF7", "RNF8", "RNF10",
        "RNF11", "RNF14", "RNF19A", "RNF19B", "RNF20", "RNF25", "RNF31",
        "RNF34", "RNF38", "RNF40", "RNF41", "RNF43", "RNF103", "RNF111",
        "RNF114", "RNF115", "RNF121", "RNF123", "RNF126", "RNF128",
        "RNF138", "RNF139", "RNF145", "RNF146", "RNF149", "RNF150",
        "RNF157", "RNF166", "RNF167", "RNF168", "RNF169", "RNF170",
        "RNF180", "RNF181", "RNF182", "RNF185", "RNF187", "RNF207",
        "RNF213", "RNF214", "RNF215", "RNF216", "RNF217", "RNF219",
        "RNF220",
    ],

    # TRIM family (tripartite motif)
    "TRIM_FAMILY": [
        "TRIM2", "TRIM3", "TRIM11", "TRIM13", "TRIM14", "TRIM21", "TRIM22",
        "TRIM24", "TRIM25", "TRIM26", "TRIM27", "TRIM28", "TRIM29",
        "TRIM32", "TRIM33", "TRIM36", "TRIM37", "TRIM38", "TRIM41",
        "TRIM44", "TRIM47", "TRIM56", "TRIM65", "TRIM68",
    ],

    # Parkin and related (mitophagy, neurodegeneration)
    "PARKIN_RELATED": [
        "PRKN",      # Parkin
        "PARK7",     # DJ-1
        "PINK1",     # PTEN-induced kinase 1
    ],

    # Other important E3 ligases
    "OTHER_E3": [
        "COP1",      # RFWD2 - Constitutive photomorphogenesis protein 1
        "CHIP",      # STUB1 - C-terminus of HSP70-interacting protein
        "CBL", "CBLB", "CBLC",  # Casitas B-lineage lymphoma
        "MGRN1",     # Mahogunin
        "MYCBP2",    # Myc-binding protein 2 (PHR1)
        "MARCH1", "MARCH2", "MARCH5", "MARCH6", "MARCH7", "MARCH8", "MARCH9",
        "ZNRF1", "ZNRF2", "ZNRF3",
    ],
}

# Also include common aliases/alternative names
GENE_ALIASES = {
    "TCEB2": "ELOB",
    "TCEB1": "ELOC",
    "RFWD2": "COP1",
    "STUB1": "CHIP",
    "PARK2": "PRKN",
}


def get_all_e3_genes():
    """Get flat list of all E3 ligase genes."""
    all_genes = []
    for category, genes in E3_LIGASE_GENES.items():
        all_genes.extend(genes)
    return list(set(all_genes))


def load_data():
    """Load abundance matrix and sample metadata."""
    print("Loading data...")

    # Load abundance matrix (genes as rows, samples as columns)
    abundance = pd.read_csv("out/abundance_nafilt50.csv", index_col=0)

    # Load sample metadata
    samples = pd.read_csv("out/samples_nafilt50_annotated.csv", index_col=0)

    print(f"  Abundance matrix: {abundance.shape[0]} genes × {abundance.shape[1]} samples")
    print(f"  Sample metadata: {samples.shape[0]} samples")

    return abundance, samples


def extract_gene_name(full_name):
    """Extract gene symbol from 'GENE_ENSGXXXX.XX' format."""
    return full_name.split("_")[0]


def find_e3_genes_in_data(abundance, e3_genes):
    """Find E3 ligase genes present in the abundance matrix."""
    available_genes = {extract_gene_name(idx): idx for idx in abundance.index}

    found = {}
    missing = []

    for gene in e3_genes:
        if gene in available_genes:
            found[gene] = available_genes[gene]
        elif gene in GENE_ALIASES and GENE_ALIASES[gene] in available_genes:
            found[gene] = available_genes[GENE_ALIASES[gene]]
        else:
            missing.append(gene)

    print(f"  Found {len(found)}/{len(e3_genes)} E3 ligase genes in data")
    if missing:
        print(f"  Missing genes: {missing[:20]}{'...' if len(missing) > 20 else ''}")

    return found, missing


def prepare_e3_expression_matrix(abundance, found_genes):
    """Create expression matrix for E3 ligase genes."""
    # Extract rows for found genes
    gene_rows = list(found_genes.values())
    e3_matrix = abundance.loc[gene_rows].copy()

    # Rename index to gene symbols
    reverse_map = {v: k for k, v in found_genes.items()}
    e3_matrix.index = [reverse_map[idx] for idx in e3_matrix.index]

    return e3_matrix


def create_hierarchical_clustermap(e3_matrix, samples, filename="clustermap_e3_ligases.png"):
    """Create hierarchical clustermap of E3 ligase expression."""
    print("\nGenerating hierarchical clustermap...")

    # Transpose for samples as rows (for clustering samples)
    data = e3_matrix.T

    # Align with sample metadata
    data = data.loc[data.index.intersection(samples.index)]
    sample_meta = samples.loc[data.index]

    # Z-score normalize across samples (per gene)
    data_zscore = (data - data.mean()) / data.std()
    data_zscore = data_zscore.fillna(0)

    # Create color annotations - use distinct palettes for each annotation track
    # Cancer types: qualitative palette (Set3/Paired-like)
    cancer_colors = {
        "BRCA": "#8DD3C7", "CCRCC": "#FFFFB3", "COAD": "#BEBADA",
        "GBM": "#FB8072", "HNSCC": "#80B1D3", "LSCC": "#FDB462",
        "LUAD": "#B3DE69", "OV": "#FCCDE5", "PDAC": "#D9D9D9",
        "UCEC": "#BC80BD"
    }
    # Sample type: high contrast black/white for clear tumor vs normal distinction
    sample_type_colors = {"tumor": "#2D2D2D", "normal": "#FFFFFF"}

    row_colors = pd.DataFrame({
        "Sample Type": sample_meta["sample_type"].map(sample_type_colors),
        "Cancer Type": sample_meta["cancer_type"].map(cancer_colors),
    })

    # Create clustermap
    plt.figure(figsize=(20, 16))
    g = sns.clustermap(
        data_zscore,
        row_colors=row_colors,
        cmap="RdBu_r",
        center=0,
        vmin=-3, vmax=3,
        figsize=(20, 16),
        dendrogram_ratio=(0.1, 0.15),
        cbar_pos=(0.02, 0.8, 0.03, 0.15),
        xticklabels=True,
        yticklabels=False,
        method="ward",
        metric="euclidean"
    )

    g.ax_heatmap.set_xlabel("E3 Ligase Genes", fontsize=12)
    g.ax_heatmap.set_ylabel("Samples", fontsize=12)
    plt.suptitle("Hierarchical Clustering of E3 Ligase Expression\nCPTAC Pan-Cancer Proteomics",
                 y=1.02, fontsize=14, fontweight="bold")

    # Add legend for cancer types
    from matplotlib.patches import Patch
    cancer_legend = [Patch(facecolor=c, label=t) for t, c in cancer_colors.items()]
    type_legend = [Patch(facecolor=c, label=t) for t, c in sample_type_colors.items()]

    g.ax_heatmap.legend(handles=cancer_legend + type_legend,
                        loc="upper left", bbox_to_anchor=(1.15, 1),
                        title="Annotations", fontsize=8)

    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / filename}")

    return data_zscore


def differential_expression_analysis(e3_matrix, samples):
    """Perform differential expression analysis: tumor vs normal."""
    print("\nPerforming differential expression analysis...")

    results = []

    # For each cancer type with normal samples
    for cancer in samples["cancer_type"].unique():
        cancer_samples = samples[samples["cancer_type"] == cancer]
        tumor_samples = cancer_samples[cancer_samples["sample_type"] == "tumor"].index
        normal_samples = cancer_samples[cancer_samples["sample_type"] == "normal"].index

        # Skip if no normal samples
        if len(normal_samples) < 3:
            continue

        tumor_samples = tumor_samples.intersection(e3_matrix.columns)
        normal_samples = normal_samples.intersection(e3_matrix.columns)

        if len(tumor_samples) < 3 or len(normal_samples) < 3:
            continue

        print(f"  {cancer}: {len(tumor_samples)} tumor vs {len(normal_samples)} normal")

        for gene in e3_matrix.index:
            tumor_vals = e3_matrix.loc[gene, tumor_samples].dropna()
            normal_vals = e3_matrix.loc[gene, normal_samples].dropna()

            if len(tumor_vals) < 3 or len(normal_vals) < 3:
                continue

            # t-test
            t_stat, p_val = stats.ttest_ind(tumor_vals, normal_vals)

            # Log2 fold change
            tumor_mean = tumor_vals.mean()
            normal_mean = normal_vals.mean()

            # Since data is already log2 transformed, fold change is difference
            log2fc = tumor_mean - normal_mean

            results.append({
                "gene": gene,
                "cancer_type": cancer,
                "tumor_mean": tumor_mean,
                "normal_mean": normal_mean,
                "log2FC": log2fc,
                "t_statistic": t_stat,
                "p_value": p_val,
                "n_tumor": len(tumor_vals),
                "n_normal": len(normal_vals)
            })

    df = pd.DataFrame(results)

    # Multiple testing correction (Benjamini-Hochberg)
    if len(df) > 0:
        from scipy.stats import false_discovery_control
        df["padj"] = false_discovery_control(df["p_value"].values, method="bh")

        # Add significance annotation
        df["significant"] = (df["padj"] < 0.05) & (abs(df["log2FC"]) > 0.5)

    df.to_csv(OUT_DIR / "differential_expression_results.csv", index=False)
    print(f"  Saved: {OUT_DIR / 'differential_expression_results.csv'}")

    return df


def plot_volcano_plots(de_results, filename="volcano_plots.png"):
    """Create volcano plots for each cancer type."""
    print("\nGenerating volcano plots...")

    cancer_types = de_results["cancer_type"].unique()
    n_cancers = len(cancer_types)

    cols = 3
    rows = (n_cancers + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten() if n_cancers > 1 else [axes]

    for idx, cancer in enumerate(sorted(cancer_types)):
        ax = axes[idx]
        data = de_results[de_results["cancer_type"] == cancer].copy()

        # -log10 p-value
        data["-log10_padj"] = -np.log10(data["padj"].clip(lower=1e-50))

        # Color points
        colors = []
        for _, row in data.iterrows():
            if row["significant"]:
                if row["log2FC"] > 0:
                    colors.append("#D62728")  # Up in tumor
                else:
                    colors.append("#2CA02C")  # Down in tumor
            else:
                colors.append("#CCCCCC")

        ax.scatter(data["log2FC"], data["-log10_padj"], c=colors, alpha=0.6, s=20)

        # Add gene labels for top significant genes
        top_genes = data[data["significant"]].nlargest(5, "-log10_padj")
        for _, row in top_genes.iterrows():
            ax.annotate(row["gene"], (row["log2FC"], row["-log10_padj"]),
                       fontsize=7, alpha=0.8)

        ax.axhline(-np.log10(0.05), color="gray", linestyle="--", alpha=0.5)
        ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(-0.5, color="gray", linestyle="--", alpha=0.5)

        ax.set_xlabel("Log2 Fold Change (Tumor/Normal)")
        ax.set_ylabel("-Log10 Adjusted P-value")
        ax.set_title(f"{cancer}")

        n_up = len(data[(data["significant"]) & (data["log2FC"] > 0)])
        n_down = len(data[(data["significant"]) & (data["log2FC"] < 0)])
        ax.text(0.02, 0.98, f"↑{n_up} ↓{n_down}", transform=ax.transAxes,
               fontsize=9, verticalalignment="top")

    # Hide empty subplots
    for idx in range(len(cancer_types), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Differential Expression of E3 Ligases: Tumor vs Normal",
                fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / filename}")


def plot_heatmap_log2fc(de_results, filename="heatmap_log2fc.png"):
    """Create heatmap of log2 fold changes across cancer types."""
    print("\nGenerating log2FC heatmap...")

    # Pivot to gene × cancer matrix
    pivot = de_results.pivot(index="gene", columns="cancer_type", values="log2FC")

    # Filter to genes with significant change in at least one cancer
    sig_genes = de_results[de_results["significant"]]["gene"].unique()
    pivot_sig = pivot.loc[pivot.index.intersection(sig_genes)]

    if len(pivot_sig) == 0:
        print("  No significant genes found, using top variable genes")
        pivot_sig = pivot.loc[pivot.var(axis=1).nlargest(50).index]

    # Cluster and plot
    plt.figure(figsize=(12, max(8, len(pivot_sig) * 0.2)))

    g = sns.clustermap(
        pivot_sig.fillna(0),
        cmap="RdBu_r",
        center=0,
        vmin=-2, vmax=2,
        figsize=(12, max(10, len(pivot_sig) * 0.25)),
        dendrogram_ratio=(0.1, 0.15),
        cbar_kws={"label": "Log2 Fold Change\n(Tumor/Normal)"},
        xticklabels=True,
        yticklabels=True,
        method="ward"
    )

    plt.suptitle("E3 Ligase Differential Expression Across Cancer Types\n(Genes with significant change in ≥1 cancer)",
                y=1.02, fontsize=12, fontweight="bold")

    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / filename}")


def plot_cancer_selectivity(e3_matrix, samples, filename="cancer_selectivity.png"):
    """Plot expression patterns showing cancer/tissue selectivity."""
    print("\nGenerating cancer selectivity plots...")

    # Calculate mean expression per cancer type and sample type
    sample_groups = samples.groupby(["cancer_type", "sample_type"])

    mean_expr = {}
    for (cancer, stype), group in sample_groups:
        cols = group.index.intersection(e3_matrix.columns)
        if len(cols) > 0:
            mean_expr[(cancer, stype)] = e3_matrix[cols].mean(axis=1)

    mean_df = pd.DataFrame(mean_expr).T
    mean_df.index = pd.MultiIndex.from_tuples(mean_df.index, names=["cancer_type", "sample_type"])

    # Focus on key therapeutic targets
    key_targets = ["CRBN", "VHL", "KEAP1", "MDM2", "BIRC2", "XIAP", "DDB1",
                   "CUL4A", "CUL2", "SKP1", "SKP2", "FBXW7", "CDC20"]
    key_targets = [g for g in key_targets if g in mean_df.columns]

    # Create grouped bar plot
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    axes = axes.flatten()

    for idx, gene in enumerate(key_targets[:15]):
        ax = axes[idx]

        gene_data = mean_df[gene].unstack(level="sample_type")

        x = np.arange(len(gene_data.index))
        width = 0.35

        if "tumor" in gene_data.columns:
            ax.bar(x - width/2, gene_data["tumor"], width, label="Tumor", color="#D62728", alpha=0.8)
        if "normal" in gene_data.columns:
            ax.bar(x + width/2, gene_data["normal"], width, label="Normal", color="#2CA02C", alpha=0.8)

        ax.set_xlabel("")
        ax.set_ylabel("Mean Abundance")
        ax.set_title(gene, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(gene_data.index, rotation=45, ha="right", fontsize=8)

        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    # Hide unused subplots
    for idx in range(len(key_targets), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Expression of Key E3 Ligase Targets Across Cancer Types",
                fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / filename}")


def plot_e3_category_expression(e3_matrix, samples, found_genes, filename="e3_category_heatmap.png"):
    """Plot expression by E3 ligase category."""
    print("\nGenerating E3 ligase category heatmap...")

    # Calculate mean expression per category per sample group
    results = []

    for category, genes in E3_LIGASE_GENES.items():
        found_in_cat = [g for g in genes if g in found_genes]
        if not found_in_cat:
            continue

        cat_expr = e3_matrix.loc[found_in_cat].mean(axis=0)

        for sample in cat_expr.index:
            if sample in samples.index:
                results.append({
                    "category": category,
                    "sample": sample,
                    "expression": cat_expr[sample],
                    "cancer_type": samples.loc[sample, "cancer_type"],
                    "sample_type": samples.loc[sample, "sample_type"]
                })

    df = pd.DataFrame(results)

    # Pivot to category × (cancer, sample_type)
    summary = df.groupby(["category", "cancer_type", "sample_type"])["expression"].mean().reset_index()
    summary["group"] = summary["cancer_type"] + "_" + summary["sample_type"]
    pivot = summary.pivot(index="category", columns="group", values="expression")

    # Z-score normalize
    pivot_z = (pivot - pivot.mean(axis=1).values[:, np.newaxis]) / pivot.std(axis=1).values[:, np.newaxis]

    # Reorder columns by cancer type
    col_order = sorted(pivot_z.columns, key=lambda x: (x.split("_")[0], x.split("_")[1]))
    pivot_z = pivot_z[col_order]

    plt.figure(figsize=(16, 10))
    g = sns.clustermap(
        pivot_z.fillna(0),
        cmap="RdBu_r",
        center=0,
        figsize=(16, 10),
        dendrogram_ratio=(0.1, 0.05),
        cbar_kws={"label": "Z-score"},
        xticklabels=True,
        yticklabels=True,
        row_cluster=True,
        col_cluster=False
    )

    plt.suptitle("E3 Ligase Complex/Family Expression by Cancer Type and Sample Type\n(Mean expression per category, Z-score normalized)",
                y=1.02, fontsize=12, fontweight="bold")

    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUT_DIR / filename}")


def generate_summary_stats(e3_matrix, samples, de_results, found_genes):
    """Generate summary statistics."""
    print("\nGenerating summary statistics...")

    summary = []
    summary.append("=" * 60)
    summary.append("E3 LIGASE EXPRESSION ANALYSIS SUMMARY")
    summary.append("=" * 60)
    summary.append("")
    summary.append(f"Total E3 ligase genes analyzed: {len(found_genes)}")
    summary.append(f"Total samples: {e3_matrix.shape[1]}")
    summary.append("")

    # Sample counts
    summary.append("Sample distribution:")
    for cancer in sorted(samples["cancer_type"].unique()):
        cancer_samples = samples[samples["cancer_type"] == cancer]
        n_tumor = len(cancer_samples[cancer_samples["sample_type"] == "tumor"])
        n_normal = len(cancer_samples[cancer_samples["sample_type"] == "normal"])
        summary.append(f"  {cancer}: {n_tumor} tumor, {n_normal} normal")

    summary.append("")

    # DE summary
    if len(de_results) > 0:
        summary.append("Differential expression summary (|log2FC| > 0.5, padj < 0.05):")
        for cancer in sorted(de_results["cancer_type"].unique()):
            cancer_de = de_results[de_results["cancer_type"] == cancer]
            n_sig = cancer_de["significant"].sum()
            n_up = len(cancer_de[(cancer_de["significant"]) & (cancer_de["log2FC"] > 0)])
            n_down = len(cancer_de[(cancer_de["significant"]) & (cancer_de["log2FC"] < 0)])
            summary.append(f"  {cancer}: {n_sig} significant ({n_up} up, {n_down} down)")

        summary.append("")

        # Most consistently altered genes
        gene_sig_counts = de_results[de_results["significant"]].groupby("gene").size()
        if len(gene_sig_counts) > 0:
            summary.append("Most frequently altered E3 ligases (across cancer types):")
            for gene, count in gene_sig_counts.nlargest(10).items():
                directions = de_results[(de_results["gene"] == gene) & (de_results["significant"])]
                up_cancers = list(directions[directions["log2FC"] > 0]["cancer_type"])
                down_cancers = list(directions[directions["log2FC"] < 0]["cancer_type"])
                summary.append(f"  {gene}: {count} cancers (↑{','.join(up_cancers)} ↓{','.join(down_cancers)})")

    summary_text = "\n".join(summary)
    print(summary_text)

    with open(OUT_DIR / "analysis_summary.txt", "w") as f:
        f.write(summary_text)
    print(f"\n  Saved: {OUT_DIR / 'analysis_summary.txt'}")


def main():
    """Main analysis pipeline."""
    print("=" * 60)
    print("E3 LIGASE EXPRESSION ANALYSIS IN CPTAC PAN-CANCER DATA")
    print("=" * 60)

    # Load data
    abundance, samples = load_data()

    # Get E3 ligase genes
    e3_genes = get_all_e3_genes()
    print(f"\nTotal E3 ligase genes to search: {len(e3_genes)}")

    # Find genes in data
    found_genes, missing_genes = find_e3_genes_in_data(abundance, e3_genes)

    # Prepare E3 expression matrix
    e3_matrix = prepare_e3_expression_matrix(abundance, found_genes)
    print(f"\nE3 expression matrix: {e3_matrix.shape[0]} genes × {e3_matrix.shape[1]} samples")

    # Save E3 expression matrix
    e3_matrix.to_csv(OUT_DIR / "e3_ligase_expression_matrix.csv")
    print(f"  Saved: {OUT_DIR / 'e3_ligase_expression_matrix.csv'}")

    # Generate visualizations
    create_hierarchical_clustermap(e3_matrix, samples)

    # Differential expression
    de_results = differential_expression_analysis(e3_matrix, samples)

    if len(de_results) > 0:
        plot_volcano_plots(de_results)
        plot_heatmap_log2fc(de_results)

    # Cancer selectivity plots
    plot_cancer_selectivity(e3_matrix, samples)
    plot_e3_category_expression(e3_matrix, samples, found_genes)

    # Summary
    generate_summary_stats(e3_matrix, samples, de_results, found_genes)

    print("\n" + "=" * 60)
    print("Analysis complete! Check out/e3_analysis/ for results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
