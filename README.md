# CPTAC Pan-Cancer Proteomics Analysis

Analyze protein expression across 10 cancer types using [CPTAC](https://proteomics.cancer.gov/programs/cptac) 
proteomics data. Analyses E3 ubiquitin ligases (drug targets for PROTACs and molecular glue degraders).

## What it does

**Script 1 (`01_cptac_compile.py`)** — Downloads proteomics data from all 10 CPTAC cancer datasets (BRCA, CCRCC, COAD, GBM, HNSCC, LSCC, LUAD, OV, PDAC, UCEC), combines them into a single matrix, filters out proteins missing in >50% of samples, and annotates samples as tumor or normal.

**Script 2 (`02_e3_ligase_analysis.py`)** — Takes the compiled data and looks at ~200 E3 ligase genes across 13 families (CRL4-CRBN, VHL, SCF, IAPs, etc.). It runs differential expression (tumor vs normal) with t-tests and BH correction, then generates clustermaps, volcano plots, fold-change heatmaps, and per-gene bar charts showing cancer-type selectivity.

## Setup

```
uv sync
```

## Usage

Run the scripts in order. Script 1 downloads data from CPTAC (needs internet) and writes intermediate CSVs to `out/`. Script 2 reads those CSVs and writes figures and tables to `out/e3_analysis/`.

```
python 01_cptac_compile.py
python 02_e3_ligase_analysis.py
```

## Output

- `out/abundance_nafilt50.csv` — filtered protein abundance matrix
- `out/samples_nafilt50_annotated.csv` — sample metadata (cancer type, tumor/normal)
- `out/e3_analysis/` — all E3 ligase analysis results:
  - `e3_ligase_expression_matrix.csv`
  - `differential_expression_results.csv`
  - `clustermap_e3_ligases.png`
  - `volcano_plots.png`
  - `heatmap_log2fc.png`
  - `cancer_selectivity.png`
  - `e3_category_heatmap.png`
  - `analysis_summary.txt`