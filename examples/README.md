# Minimum working example

This folder contains a tiny, self-contained run of the pair-kernel ensemble (PKE).
It needs no Perturb-seq download and no GPU. The script imports the shipped
implementation (`pke/fm_bio.py` `PKE`, `pke/fmcore.py`, and `pke/fm_rev.py`
`post_var`) rather than a reimplementation.

## Install

Python 3.10 or later. From the repository root:

```bash
python -m venv env_mwe && source env_mwe/bin/activate
pip install -r requirements-mwe.txt
```

`numpy` is required. `matplotlib` is used only to write the figure; the printed
numbers do not depend on it.

## Run

```bash
python examples/mwe.py
```

The script:

1. Draws a synthetic screen with 10 perturbed genes, 36 readout genes, 16 cells
   per condition, all 10 singles, and 45 candidate doubles.
2. Forms condition pseudobulks and the exact interaction residual
   `r_ab = x_ab - x_a - x_b + x_0`.
3. Fits PKE on 36 training doubles. Gene `G10` is measured as a single and in
   only two training doubles.
4. Predicts 4 held-out doubles, including two pairs that contain `G10`.
5. Splits each prediction into the intercept, the gene-level part, and the
   pair-specific part, and reports the kernel-ridge posterior variance.
6. Writes `examples/mwe_out/mwe_result.png`.

Runtime is a few seconds on a laptop CPU.

## Expected output

Numbers are deterministic for the seed in `examples/mwe.py`. A successful run
prints `MWE_DONE`. The observed output of `python examples/mwe.py` is:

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

The left panel of the figure compares observed and predicted residual norms on
the four held-out doubles. The right panel shows the gene-level versus
pair-specific norm of each prediction. Pairs that contain `G10` have the higher
posterior variance.
