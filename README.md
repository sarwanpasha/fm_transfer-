# Interpretable genetic interaction prediction

Code for the paper **"Interpretable genetic interaction prediction"** by Sarwan Ali (Columbia University).

The repository has two parts:

* `pke/`: the pair-kernel ensemble (PKE). PKE is a kernel ridge regression model that predicts the genetic-interaction residual of a double perturbation: how far the observed double-perturbation profile sits from the sum of the two single-perturbation effects. Gene kernels are built from the single-perturbation profiles, turned into kernels on unordered gene pairs, and averaged. Every prediction splits into an intercept, gene-level terms, and a pair-specific term, and the fitted kernel ridge model also yields a posterior-variance uncertainty score.
* `scripts/`, `analysis/`, `figures/`: extraction of frozen single-cell foundation-model embeddings (scGPT, Geneformer, scVI) and CPU analyses of their geometry.

No machine-specific paths are hard-coded. Scripts read a working directory from the environment:

```bash
export FMTRANSFER_ROOT=<path/to/workdir>
```

PKE scripts default `--wd` to the current directory when `FMTRANSFER_ROOT` is unset. Foundation-model scripts in `scripts/` and `analysis/` resolve paths through `config/paths.py`, which defaults to `./data` next to the repository when `FMTRANSFER_ROOT` is unset.

Maintainer: Sarwan Ali, Columbia University, `sa4559@cumc.columbia.edu`.

## What PKE does

For genes `a` and `b` with single-perturbation shifts `delta_a = x_a - x_0`, the genetic-interaction residual of the double is

```
r_ab = x_ab - x_a - x_b + x_0
```

PKE builds gene kernels `k(a, b)` from the single shifts (9 RBF kernels on whitened principal components and 4 closed-form erf-network kernels) and turns each gene kernel into two symmetric kernels on unordered pairs:

* interaction kernel `K_x({a,b},{c,d}) = 0.5 * [k(a,c) k(b,d) + k(a,d) k(b,c)]`
* main-effect kernel `K_+({a,b},{c,d}) = 0.5 * [k(a,c) + k(b,d) + k(a,d) + k(b,c)]`

The pair kernels are averaged with equal weights. Centered kernel ridge regression is fitted with the penalty chosen by closed-form leave-one-out error. Every prediction splits exactly into an intercept, gene-level terms `g(a) + g(b)`, and a pair-specific term. The model class is `PKE` in `pke/fm_bio.py`. Posterior variance is computed by `post_var` in `pke/fm_rev.py`.

## Repository structure

```
README.md                 this file
LICENSE                   MIT license
requirements-pke.txt      CPU environment for the PKE pipeline
requirements-mwe.txt      lightweight environment for the minimum working example
requirements-analysis.txt CPU environment for foundation-model analyses and figures
requirements-scgpt.txt    scGPT extraction environment
requirements-geneformer.txt  Geneformer extraction environment
requirements-scvi.txt     scVI extraction environment
config/                   path resolution for the foundation-model analyses
pke/                      PKE method, baselines, evaluation, and paper figures
scripts/                  public-data download and GPU embedding extraction
analysis/                 CPU analyses of saved embeddings
figures/                  foundation-model figure generation
slurm/                    generic SLURM template with placeholders
examples/                 minimum working example
```

`pke/fmcore.py` and `pke/fmpredict.py` hold shared helpers (condition parsing, the exact residual, evaluation genes, cross-validation splits, and ridge pair features). `pke/fm_gira*.py` contain the kernel utilities that PKE builds on.

## Installation

Python 3.10 or later.

PKE and the minimum working example run on CPU:

```bash
python -m venv env_pke && source env_pke/bin/activate
pip install -r requirements-pke.txt
```

The minimum working example needs only the lightweight file:

```bash
python -m venv env_mwe && source env_mwe/bin/activate
pip install -r requirements-mwe.txt
```

The foundation-model families have conflicting dependencies, so each gets its own environment:

```bash
python -m venv env_scgpt && source env_scgpt/bin/activate
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-scgpt.txt

python -m venv env_geneformer && source env_geneformer/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-geneformer.txt

python -m venv env_scvi && source env_scvi/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-scvi.txt

python -m venv env_analysis && source env_analysis/bin/activate
pip install -r requirements-analysis.txt
```

Optional PKE baselines need extra packages that are not required for the core method: `cell-gears==0.1.2` and `torch` for GEARS, `h5py` and the STRING embeddings used by SLIM, GPerturb, and `cpa-tools`.

## Minimum working example

Reviewers can run the method without the full datasets or a GPU:

```bash
pip install -r requirements-mwe.txt
python examples/mwe.py
```

The script generates a tiny synthetic Perturb-seq-like screen, imports `PKE` from `pke/fm_bio.py`, predicts held-out interaction residuals, and prints the gene-level versus pair-specific split and the posterior variance. Details and the expected figure are in [`examples/README.md`](examples/README.md).

Observed output of `python examples/mwe.py`:

```
PKE minimum working example
cells=896 readout_genes=36 singles=10 doubles=45 train=36 held_out=4
fitted kernels=22  LOO lambda=0.01  intercept_norm=11.122
held-out R^2 vs additive = +0.953
held-out R^2 vs intercept-only = +0.814
held-out mean cosine(pred, true) = +0.980

pair         ||r|| ||rhat|| ||main|| ||pair||    main    pair  post_var
G01+G02     11.455   11.861    2.280    1.085   0.678   0.322    0.1639
G03+G10     13.471   12.637    2.865    1.308   0.687   0.313    0.2001
G04+G08     12.991   12.642    2.615    1.213   0.683   0.317    0.1656
G09+G10     13.604   11.057    4.604    2.134   0.683   0.317    0.2001

gene interaction propensity ||g(a)|| (top 5): G10=2.776, G06=2.697, G09=2.550, G07=2.446, G02=2.350
G10 posterior variance is higher because G10 appears in only two training doubles.
wrote examples/mwe_out/mwe_result.png
MWE_DONE
```

## Data

All CRISPR screens used by PKE are public in the [scPerturb collection on Zenodo](https://zenodo.org/records/13350497) ([Peidli et al., Nature Methods 2024](https://www.nature.com/articles/s41592-023-02144-y)). Place the files under `$FMTRANSFER_ROOT/data/`:

| Dataset | File | Source paper |
|---|---|---|
| Norman et al. 2019, CRISPRa, K562 | `NormanWeissman2019_filtered.h5ad` | [Science, aax4438](https://www.science.org/doi/10.1126/science.aax4438) |
| Wessels et al. 2023, Cas13 knockdown | `WesselsSatija2023.h5ad` | scPerturb record above |
| Tian et al. 2019, CRISPRi, iPSC | `TianKampmann2019_iPSC.h5ad` | scPerturb record above |
| Tian et al. 2019, CRISPRi, day-7 neurons | `TianKampmann2019_day7neuron.h5ad` | scPerturb record above |
| Joung et al. 2023, combinatorial TF overexpression (held-out) | `scperturb/JoungZhang2023_combinatorial.h5ad` | scPerturb record above |

Download the four main screens, and optionally the Joung held-out screen:

```bash
export FMTRANSFER_ROOT=<path/to/workdir>
python scripts/download_pke_data.py
python scripts/download_pke_data.py --held-out
```

External validation uses the growth genetic-interaction table of Norman et al. 2019 (Table S5). Download Table S5 from the [Science supplementary materials](https://www.science.org/doi/10.1126/science.aax4438) and save it as `$FMTRANSFER_ROOT/data/external/aax4438_tables5.xlsx`.

Additional public files used by optional analyses:

| File | Used by | Where to obtain it |
|---|---|---|
| `combo_sciplex_prep_hvg_filtered.h5ad` | `pke/fm_rev_sciplex.py` | [figshare 24079416](https://figshare.com/articles/dataset/combo_sciplex_prep_hvg_filtered_h5ad/24079416) (CPA combo sci-Plex tutorial; Lotfollahi et al. 2023) |
| `gene_string_embeddings.v0.3.h5` | `pke/fm_rev_base.py` | [`data/gene_string_embeddings.v0.3.h5` in RasmussenLab/SLIM](https://github.com/RasmussenLab/SLIM) |
| Horlbeck et al. 2018 Table S5 | `pke/fm_ext.py --format horlbeck` | [Cell supplementary Table S5](https://www.cell.com/cell/fulltext/S0092-8674(18)30735-9) or [PMC supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC6426455) |
| Norman labeled AnnData | `analysis/program_classification.py` | [scvi-tools example file](https://exampledata.scverse.org/scvi-tools/norman_2019_adata.h5ad); place at `$FMTRANSFER_ROOT/norman_labeled/norman_2019_adata.h5ad` |

The foundation-model embedding scripts use a second layout under `$FMTRANSFER_ROOT`:

```
norman/perturb_processed.h5ad          GEARS-processed Norman 2019
wessels/WesselsSatija2023.h5ad         scPerturb Wessels file
scGPT_human/{best_model.pt,args.json,vocab.json}
hf_cache/                              HuggingFace cache for Geneformer
```

```bash
python scripts/download_all.py
python scripts/download_wessels.py
```

`download_all.py` fetches the GEARS Norman object, the public scGPT whole-human checkpoint, and Geneformer weights. `download_wessels.py` writes the Wessels h5ad under `$FMTRANSFER_ROOT/wessels/`.

## Reproducing the PKE results

Set the working directory, install `requirements-pke.txt`, download the screens, then run the pipeline from the repository root:

```bash
export FMTRANSFER_ROOT=<path/to/workdir>
python scripts/download_pke_data.py
# place Table S5 at $FMTRANSFER_ROOT/data/external/aax4438_tables5.xlsx
cd pke
bash run_all.sh
```

`run_all.sh` prepares five subsamples of each of the four main screens, fits PKE and the core baselines, runs the biology and revision analyses that do not need extra model packages, and writes results under `$FMTRANSFER_ROOT/results/`. Optional steps that need extra files or packages are commented in the script.

Step-by-step commands, using placeholder paths:

```bash
export FMTRANSFER_ROOT=<path/to/workdir>
cd pke
python prepare.py --dataset Norman --seed 0
python fm_pke.py --run "$FMTRANSFER_ROOT/results/Norman_s0_mc500"
python fm_bio.py --run "$FMTRANSFER_ROOT/results/Norman_s0_mc500"
python fm_ceiling.py --run "$FMTRANSFER_ROOT/results/Norman_s0_mc500"
python fm_rev.py --run "$FMTRANSFER_ROOT/results/Norman_s0_mc500"
python fm_bio2.py --wd "$FMTRANSFER_ROOT"
python fm_ext.py --wd "$FMTRANSFER_ROOT" --gi "$FMTRANSFER_ROOT/data/external/aax4438_tables5.xlsx" --format norman --out external_norman.json --datasets Norman
python fm_rev_summary.py "$FMTRANSFER_ROOT"
python fm_final_table.py "$FMTRANSFER_ROOT"
python fm_figdata.py
python make_figures.py
```

Repeat `prepare.py` for `Wessels`, `TianIPSC`, and `TianNeuron`, and for seeds `0` through `4`, as `run_all.sh` does.

| Script | Purpose | Output (per run directory unless noted) |
|---|---|---|
| `prepare.py --dataset D --seed S` | subsample (at most 500 cells per condition), normalize, select 5,000 highly variable genes, pseudobulk | `pb_hvg.npz`, `subsample.npz`, `summary.json` |
| `fm_pke.py --run R` | PKE, baselines (mean, ridge, kNN, single kernels) and ablations; 5-fold CV under random and held-out-gene splits, 3 fold seeds | `pke.json` |
| `fm_bio.py --run R` | GI-mode prediction, in silico screen of untested pairs, gene propensity, exact explanations, residual programs | `bio/*.json`, `bio/*.tsv` |
| `fm_bio2.py --wd W` | iPSC/neuron transfer of GIs and the gene-similarity versus error analysis | `results/bio2.json` |
| `fm_ext.py --wd W --gi F --format norman` | association of predictions for untested pairs with an independent growth GI map | `results/<out>.json` |
| `fm_ceiling.py --run R` | split-half reliability of the GI residuals | `ceiling.json` |
| `fm_gears.py`, `fm_gears_merge.py` | GEARS baseline on the same folds | `gears_acc_*.npz`, `gears_pd20_*.npy`, `gears.json` |
| `fm_pkefm.py --run R` | foundation-model gene kernels added to, or swapped into, PKE (expects embeddings in `results/emb/`) | `pkefm.json` |
| `fm_rev.py --run R` | label-free evaluation gene sets, 1- and 2-unseen-gene categories, intercept-only and kNN baselines, the zero-mean variant PKE-ANOVA, posterior variance versus error, stability of representer shares, GI modes with Holm correction | `rev.json`, `rev_pd.npz` |
| `fm_rev_al.py --run R` | choice of new doubles by posterior variance, predicted strength or both, against random selection | `rev_al.json` |
| `fm_rev_base.py --run R --emb E [--noisy N]` | Salt (additive), a Peper reimplementation, SLIM and PKE with a STRING kernel; optionally single profiles from N cells | `rev_base.json`, `rev_noisy<N>.json` |
| `fm_dl.py --run R --model gperturb\|cpa --scheme S --fold K` | cell-level GPerturb and CPA baselines on the same folds | `dl_<model>_<scheme>_f<K>.npz`, `dl_<model>_<scheme>_f<K>_pd20.npy` |
| `fm_cpa_patch.py F` | compatibility patch for cpa-tools 0.8 with Lightning 2 | patched `cpa/_task.py` |
| `fm_sanity_summary.py W` | GEARS-style metrics (Pearson correlation and MSE of the change from control on the 20 most changed genes) for GEARS, GPerturb and CPA on Norman | `results/sanity_norman.json` |
| `fm_rev_joung.py --wd W` | preprocessing of the held-out combinatorial transcription factor screen of Joung et al. | `results/Joung_s*_mc500/` |
| `fm_design.py --run R`, `fm_design_summary.py W` | choice of new doubles with a fixed test set: 6 selection rules, doubles needed to reach 80% and 90% of full-pool accuracy | `design.json`, `results/design_summary.json` |
| `fm_propensity.py --run R`, `fm_propensity.py --wd W --gi F`, `fm_prop_export.py W F` | gene-level structure of the residuals, split-half reproducibility of interaction propensity, cross-cell-type and cross-assay comparisons | `propensity.json`, `results/propensity_cross.json`, `results/propensity_genes.json` |
| `fm_validation.py --wd W --gi F` | shortlist of untested pairs (hub, pair-specific and predicted additive) for experimental validation | `results/validation_shortlist.json` |
| `fm_rev_ext.py --wd W --gi F` | external validation with a gene-label permutation test and gene-level controls | `results/rev_ext.json` |
| `fm_rev_tian.py --wd W` | split-half noise ceiling for the iPSC/neuron comparison | `results/rev_tian.json` |
| `fm_rev_sciplex.py --h5ad F --wd W` | preprocessing of the combinatorial sci-Plex drug screen | `results/Sciplex_s*_mc500/` |
| `fm_disjoint.py --wd W --dataset D [--input-cells 10] [--gi F]` | evaluation with disjoint cell thirds for inputs, training and test residuals; propensity, split-half and noise-only controls; growth-map controls for the selection of doubles | `results/disjoint/<D>_s<seed>[_in10].json`, `.npz` |
| `fm_geneblock.py W` | confidence intervals from resampling genes rather than doubles | `results/geneblock.json` |
| `fm_strong.py --run R` | tuned kernel baselines: symmetric polynomial kernel ridge, Gaussian process with marginal-likelihood hyperparameters, alignment-based multiple kernel learning | `strong.json`, `strong_pd.npz` |
| `fm_extra.py --run R` | kernel-grid sensitivity, calibration of predictive intervals, dependence of the zero-mean split on the gene panel | `extra.json` |
| `fm_genepert.py --run R --emb E` | GenePert-style ridge regression on GenePT gene embeddings | `genepert.json`, `genepert_pd.npz` |
| `fm_prior_stats.py --wd W` | screen templates (cell numbers, per-cell variance, effect spectrum) needed to train GrnPFN from its public code | `results/prior_stats.json` |
| `fm_grnpfn_eval.py --wd W --model M --grnpfn-src S --dataset D [--pergene]` | GrnPFN, PKE, ridge and the training mean on disjoint cell thirds and 256 genes; optional per-gene breakdown | `results/grnpfn/<D>_<model>.json` |
| `fm_attnpert.py --run R --attnpert-src S --gene2go F --gene2vec F [--fold k \| --merge]` | AttentionPert (GEARS with Gene2vec embeddings and attention over perturbation weights) per fold, next to ridge; `--fold` trains one fold and `--merge` combines the saved folds | `attnpert.json`, `attnpert_acc_<scheme>.npz` |
| `fm_cellflow.py --run R --emb E` | CellFlow flow-matching model with GenePT gene representations, scored on residuals next to ridge | `cellflow.json`, `cellflow_acc_<scheme>.npz` |
| `fm_report_new.py W [part ...]` | compact report of the disjoint-cell, GenePert, AttentionPert and per-gene GrnPFN analyses | printed |
| `fm_rev_summary.py W`, `fm_dl_summary.py W` | dataset-level statistics pooled over subsamples (bootstrap over doubles) | `results/rev_summary.json`, `results/dl_summary.json` |
| `fm_final_table.py W` | summary table across datasets and splits | `results/final_table.txt` |
| `fm_figdata.py`, `make_figures.py` | collect results and draw the PKE figures | `results/figdata.json`, `fig*.pdf` |

### Evaluation protocol

* Held-out doubles by 5-fold cross-validation, random or held-out-gene splits, fold seeds 0, 1 and 2.
* Evaluation genes per double: the 50 genes with the largest absolute change from control, excluding the two targets.
* Additional evaluation gene sets that use no information from the test double: the 50 genes most changed by either single perturbation, and all 5,000 genes.
* `R^2 = 1 - sum ||r - r_hat||^2 / sum ||r||^2` (relative to the additive model) and a centered `R^2` relative to the intercept-only model. Dataset-level confidence intervals pool errors over subsamples and fold seeds and resample doubles.

## Foundation-model embedding analyses

```bash
export FMTRANSFER_ROOT=<path/to/workdir>
python scripts/download_all.py && python scripts/download_wessels.py
python scripts/extract_scgpt.py norman
python scripts/extract_scgpt.py wessels
python scripts/extract_geneformer.py norman
python scripts/extract_geneformer.py wessels
python scripts/extract_scvi.py
python analysis/exp1_additivity.py norman
python analysis/gi_tracking.py norman
python analysis/program_classification.py
python analysis/criterion_vs_gap.py
python analysis/correction.py
FIGDIR=figures_out python figures/make_figures.py
```

GPU extraction can be submitted with the template in `slurm/example_extract.sbatch` after filling in `<your_account>` and `<your_gpu_partition>`.

## Citation

```bibtex
@article{ali2026pke,
  title   = {Interpretable genetic interaction prediction},
  author  = {Ali, Sarwan},
  year    = {2026},
  note    = {Manuscript under review}
}
```

Please also cite the public datasets and software named above when you use them.

## License

MIT. See [`LICENSE`](LICENSE). The datasets and model checkpoints are governed by their own licenses.
