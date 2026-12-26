# How MolAstria 1.1 was trained

> This appendix documents the 1.1 parent. See [1.2 methods and validation](CONTINUATION-1.2.md) for the current version.

[English README](../README.md) · [简体中文](TRAINING.zh-CN.md) · [Data and weights](../ATTRIBUTION.md) · [Paired evaluation](../results/comparison.json)

The training target is $y=\log_{10}[S/(\mathrm{mol}\,\mathrm{L}^{-1})]$. A difference of 1 in this space means a tenfold concentration ratio. **Version 1.1 continues the four components of the precision ensemble.** The outer weights stay fixed. Fast mode retains the original 1.0 predictor.

This appendix records the experimental recipe and connects it to the [inference code](../molsol/predict.py). The published package supports local inference. The original experimental workbooks, optimization runs, training scripts and fold-specific checkpoints are outside this distribution.

![Checkpoint selection on the 260-molecule development set](figures/continuation-en.png)

## 1. Partitions and data lineage

Use RDKit 2026.09.1, canonical isomeric SMILES and the first 14 characters of the standard InChIKey as a connectivity key. Follow [the exact scope filters](../molsol/chemistry.py). Keep a single carbon-containing component with net charge zero and 3–70 heavy atoms. Reject isotopic labels, radicals and unsupported elements. Local formal charges can still occur. Do not strip salts or infer protonation from a target pH.

### Parent training

1. Start with the pinned [AqSolDBc mirror](../ATTRIBUTION.md). Of 8,047 rows, 5,942 canonical structures survived. Aggregate repeated measurements of the same canonical SMILES by the median in log space. Keep different stereochemical depictions separate.
2. Obtain Bemis–Murcko scaffolds without chirality. Map empty scaffolds to `<acyclic>`. Union scaffolds linked by a shared connectivity key, retaining the lexicographically smaller root. The acyclic cluster and clusters larger than 50 structures are always in the training background.
3. Sort eligible cluster roots, then shuffle with `numpy.random.default_rng(20261220)`. Set $m=\mathrm{round}(0.18G)$ for $G$ eligible groups. Reserve the first $m$ groups for testing and the next $m$ for calibration. Assign the remaining groups in shuffled order to folds 0–4 by zero-based position modulo five.
4. The partition sizes are **4,923 fit, 536 calibration and 483 test**. Each held-out partition spans 220 scaffolds. Within fit, 3,271 background structures are present in each training fold. The remaining 1,652 supply out-of-fold (OOF) predictions, with validation sizes 289, 382, 424, 257 and 300. Refit each candidate on all 4,923 before predicting held-out rows.

The old OChem, BigSolDB and SolCbio3 panels were external diagnostics. Their molecular identities also enter the exclusion list below.

### Continuation

Use `Standardized_SMILES` and `median_WS` from [EPA S1 and S2](https://doi.org/10.23719/1528708). Ignore the other input columns. Filter by molecular scope and exclude every connectivity in all 1.0 partitions plus parseable structures in the raw AqSolDBc and OChem mirrors. Collapse repeats by connectivity using median logS. If a key occurs on both sheets, reserve it for S2 and take only the S2 measurements. Exclude any key with multiple distinct canonical graphs. This produces 2,478 keys from 10,207 rows.

| Assignment | Structures | Decision rule |
|---|---:|---|
| Test | 605 | All remaining S2 keys |
| Guard | 220 | S1 scaffolds in parent calibration/test or in S2 but absent from parent fit |
| Learn | 1,174 | Hash assignment below. One missing force-field parameterization leaves **1,173** usable |
| Development | 260 | Select neural checkpoints, gate and context size |
| Calibration | 219 | Set interval multiplier after selection |

For the remaining S1 keys, let `token` be the connectivity key when its scaffold occurs in the parent fit partition, otherwise the scaffold string. This exact assignment is independent of labels.

```python
from hashlib import sha256

def route(token):
    digest = sha256(("molastria-continue-1|" + token).encode("utf-8")).hexdigest()
    u = int(digest[:12], 16) / 16**12
    return "cal" if u < 0.14 else ("dev" if u < 0.29 else "learn")
```

Known scaffolds may recur across splits. The **250** novel S2 structures cover **225** scaffolds absent from the fitted reference bank. A stricter diagnostic counts 186 structures whose scaffolds were also absent from every old evaluation panel. Neither test guarantees exclusion from upstream representation pretraining.

## 2. Molecular views

| Symbol | Width | Construction |
|---|---:|---|
| $D$ | 121 | Ordered RDKit descriptors, SMARTS counts and graph features. The predictor checks the feature names and RDKit version |
| $B$ | 2,048 | Binary Morgan fingerprint, radius 2, chirality disabled, stored as 256 packed bytes |
| $H$ | 2,048 | Mean-pooled [CheMeleon v2 directed bond network](../molsol/graphs.py) |
| $R$ | 720 | [Monroe graph transformer](../molsol/spatial.py) with one computed conformer |

CheMeleon uses 72 atom and 14 bond features. Each directed edge starts with an 86-to-2,048 linear projection $h^0$ and ReLU. Five further updates apply a shared matrix to the sum of incoming edge states at the source minus the reverse edge, add $h^0$ and apply ReLU. Concatenate the final incoming sum with the 72 atom features, project 2,120 to 2,048 with bias and ReLU, then average over atoms. The encoder has 8,714,240 parameters. A nine-structure CPU check against Chemprop 2.2.1 gave zero maximum absolute difference.

Monroe uses a frozen 58,641,357-parameter encoder with 10 layers, 10 heads and a 720-dimensional hidden state. Add explicit hydrogens and preserve assigned stereochemistry. Try ETKDGv3 with seeds 2026 and 2027, then ordinary distance geometry with 2028 and 2029. Each attempt uses random coordinates, chirality enforcement and up to 160 iterations. Minimize with MMFF94s, falling back to UFF when parameters are unavailable. Retry nonconvergence with successive budgets of 500, 500 and 4,000 iterations, stopping at convergence. Precision inference requires convergence. One force-field conformer cannot describe a solution ensemble or a crystal lattice.

## 3. CPU estimators

### Gradient-boosted trees

Concatenate $D$ with the Morgan bits active in at least 50 training structures. Apply this criterion separately inside each fold. The final parent vocabulary contains 414 bits, so each hybrid CatBoost model receives **535 inputs**. Keep the same bit indices for continuation. Average the two regressors in log space.

| CPU RMSE regression | Seed 7 | Seed 71 |
|---|---:|---:|
| Maximum depth | 6 | 8 |
| Parent trees | 950 | 720 |
| Trees added with `init_model` | 240 | 240 |
| Final trees | 1,190 | 960 |

Parent learning rate, L2 leaf penalty and `rsm` were 0.056, 3.5 and 0.65. Continuation used 0.029, 6 and 0.70, with sample weights 1 for parent rows and 1.5 for new rows. Prefix predictions were checked against the parent models. Fast mode also uses a separate pair fitted to residuals around an ordinary least squares trend, with parent settings except `rsm=0.9`.

### Multi-view kernel regression

The linear trend basis $f(x)$ comprises an intercept, raw MolLogP, MolWt, rotatable bond count and aromatic atom fraction. For the kernel only, estimate column means and population standard deviations after winsorizing the training columns at 0.3% and 99.7%. Floor standard deviations at 0.01. Standardize original values and clip descriptor scores to ±4 and embedding scores to ±5.

Use views $v=(D,R,P)$ after transformation, replacing $R$ with $H$ in fast mode. $P$ selects MolLogP, MolWt, TPSA, aromatic fraction, rotatable bonds, H-bond donors and acceptors, fraction sp³, ring count and heteroatom count from standardized $D$. Write $d_v$ for width, $T$ for binary Tanimoto similarity and primes for the second molecule. The [kernel](../molsol/kernel.py) is

$$
K(x,x')=1+0.40T(B,B')+\sum_v\left[
a_v\frac{v^\top v'}{d_v}+
\frac{b_v}{1+0.7\lVert v-v'\rVert^2/d_v}
\right],
$$

with $a=(0.12,0.15,0.23)$ and $b=(0.48,0.65,0.45)$. Stack the training trend rows into $F$. The original fit solves by Cholesky in double precision after computing kernel blocks in float32.

$$
A=K_{00}+0.15I,\quad
\beta=(F^\top A^{-1}F)^{-1}F^\top A^{-1}y_0,\quad
\alpha_0=A^{-1}(y_0-F\beta).
$$

For new rows $X_1$, hold the trend and transforms fixed. Define $U=A^{-1}K_{01}$ and let $p_0(X_1)$ denote the original **kernel branch** predictions. The incremental solution is

$$
\delta=(K_{11}+0.23I-K_{01}^\top U)^{-1}(y_1-p_0(X_1)),\qquad
\alpha=\begin{bmatrix}\alpha_0-U\delta\\ \delta\end{bmatrix}.
$$

Prediction is $f(x)^\top\beta+K(x,X)\alpha$. Here $X$ contains 6,096 references in parent-then-addition order. The stored parent regularizer 0.15 applies to the original block. The added block used 0.23. Recomputing the augmented system from released arrays gave a maximum absolute residual near $10^{-5}$.

## 4. Neural estimators

The scheduled AdamW runs use epoch fraction $t=e/(E-1)$ with zero-based $e$. Multiply each peak rate by the following factor.

$$
m(t)=\begin{cases}
0.12+0.88t/0.08 & t<0.08\\
0.04+0.48[1+\cos(\pi(t-0.08)/0.92)] & t\geq0.08.
\end{cases}
$$

Batch sizes below are upper bounds for shuffled chunks. AdamW uses PyTorch defaults for both moments (0.9 and 0.999) and epsilon (1e−8), with fused updates on CUDA. SmoothL1 with transition $b$ is $e^2/(2b)$ for $|e|<b$, and $|e|-b/2$ otherwise.

### CheMeleon readouts and adaptation

The [readout](../molsol/neural.py) estimates means and scales using 0.2% and 99.8% winsorization, scale floor 0.02 and z-score limits ±5. It projects $H$ to 192 units after dropout 0.12 and $D$ to 96. Both paths use batch normalization and SiLU. The 288-unit concatenation passes through dropout 0.20, a 128-unit batch-normalized SiLU layer, dropout 0.10 and a scalar output. Add a linear descriptor skip and restore training target mean and scale. Each head has 443,195 trainable parameters.

| Stage | Training |
|---|---|
| Frozen encoder | Four heads, 72 epochs, batch 256, peak rate 0.003, weight decay 0.025, gradient norm cap 4. Seeds 19 and 89 use SmoothL1 with $b=1$, 37 and 173 use MSE. Average predictions |
| Warm-up for end-to-end candidates | Seed 29, cached embeddings, 12 epochs, batch 192, constant 0.003, decay 0.02, SmoothL1 with $b=1$ |
| [All layers trainable](../molsol/transfer.py) | New optimizer, 25 epochs, batch 96, head peak 0.00145, encoder peak 0.000031, decay 0.012, norm cap 4. CUDA FP16 autocast for encoder, initial gradient scale 1,024, float32 readout |
| Targets | Direct candidate uses MSE after warm-up. Residual candidate fits $y-f(x)^\top\beta_{\mathrm{OLS}}$ using SmoothL1 with $b=0.8$ and adds the trend back |

The frozen readout and adapted residual model contribute to fast mode. The precision fusion branch uses the original frozen CheMeleon embedding.

### Shared-weight fusion

Each [fusion model](../molsol/fusion.py) takes $[D,H,R]$ of width 2,889. Apply the kernel scaling statistics recipe per block, clipping **all** coordinates to ±4, then multiply the blocks by 2.5, 0.58 and 1. Each of eight members uses shared linear matrices with member-specific input multipliers, output multipliers and biases. One layer is

$$
z_j' = r_j\odot W(\ell_j\odot z_j)+b_j.
$$

Initialize input signs uniformly at ±1, output multipliers at 1 and biases at zero. Widths 256, 192 and 128 use SiLU and dropout 0.18, 0.15 and 0.10. Each member predicts a scalar correction to a fixed OLS trend. Average the **member losses** during training and predictions at inference. Two parent networks, 850,256 trainable parameters each, ran 48 epochs with batches up to 192, peak 0.00145, decay 0.03 and norm cap 3. Seed 97 used SmoothL1 with $b=0.7$ and seed 347 used MSE.

### Continuation and replay

Load both parent checkpoints strictly. Keep their normalization buffers and trends. Reset AdamW. Compare plain fine-tuning with a [gated residual adapter](../second/continue_train.py) for each model. The adapter maps standardized descriptors and Monroe features to 80-dimensional vectors $a,b$. The gate $g=\sigma(W_g[a,b]+b_g)$ mixes them as $g\odot a+(1-g)\odot b$. The correction $3\tanh(u/3)$ is shared by all eight outputs, where $u$ comes from SiLU, dropout 0.15, a linear 80→32 layer, SiLU and a linear 32→1 layer. Zeroing the last layer preserves all parent outputs at initialization. Each adapter adds 82,945 parameters.

Each epoch shuffles the 1,173 new cases into 12 chunks and draws 128 distinct replay rows per chunk from a fresh permutation of the 4,923 parent cases. Thus each epoch uses 1,536 replay rows. For each network optimize

$$
L=L_{\mathrm{new}}+0.62L_{\mathrm{replay}}
 +0.28\,\mathrm{MSE}_{\mathrm{replay}}(\bar p,\bar p_{\mathrm{parent}}),
$$

where both supervised terms average SmoothL1 with $b=0.65$ over examples and members. The retention term compares that network's mean output with its frozen parent. Average the two network losses. Both variants ran 36 epochs with seed 20261220, decay 0.015 and global norm cap 2. Plain peak rate was 0.00014. The gated run used 0.000085 for the original parameters and 0.0011 for the adapter.

Select the checkpoint minimizing development MAE + 0.2 RMSE with only the fusion branch changed. The gated update won at epoch 34. Changing the number of TabICLv2 estimators was a separate decision.

## 5. In-context regression

Fit separate randomized PCAs on unscaled frozen $H$ and $R$ in each training fold, seed 17 and 24 components each. Concatenate 37 selected descriptors and both projections to obtain 85 inputs. The parent PCA means, axes and descriptor indices are stored in `artifacts/tab3d.npz`. [Continuation](../second/engine.py) appends 1,173 projected rows and labels to the 4,923-row context, retaining both PCA maps and the pretrained TabICLv2 regressor.

Use seed 20261220, one estimator per inference batch, four CPU jobs, automatic offload, AMP and FA3 disabled. The parent used four estimators. On development data the full update with 16 improved MAE + 0.2 RMSE by 0.00136, clearing the 0.001 cutoff. The 16 estimators reuse a single checkpoint.

## 6. Stacking and interval calibration

The precision search included three tree variants, two kernel variants, frozen and two adapted graph readouts, fusion and joint-feature TabICLv2. The fast search used seven of these, omitting the 3D kernel, fusion and context branch. A four-descriptor ridge baseline, Morgan random forest and descriptor-only TabICLv2 served as comparisons.

Using OOF predictions $P$ and $e=Pw-y$, solve with SLSQP from equal weights under $w\ge0$ and $\sum w=1$. Minimize

$$
\mathrm{mean}(e^2+\sqrt{e^2+0.04^2})+0.006\lVert w\rVert_2^2.
$$

Use tolerance $10^{-11}$ and at most 500 iterations. Zero weights below 0.035 and normalize again. The following coefficients are rounded.

| Precision branch | 1.0 and 1.1 | Fast branch | 1.0 |
|---|---:|---|---:|
| Hybrid trees | 0.176394 | Hybrid trees | 0.293610 |
| Spatial kernel | 0.253531 | Tree residual | 0.111390 |
| Fusion | 0.241408 | 2D kernel | 0.401917 |
| TabICLv2 | 0.328668 | Frozen readout | 0.060491 |
| | | Adapted residual | 0.132592 |

For each mode, fit a separate CPU CatBoost regressor $g$ on $\min(|e|,3)$ with 160 trees, depth 4, learning rate 0.035, L2 leaf penalty 6 and seed 20261220. The [19 inputs](../molsol/stack.py) comprise 15 chemical signals, maximum fingerprint similarity to that fold's references, the mixture prediction, and the unweighted population standard deviation and range of active branch predictions.

Use $s=\mathrm{clip}(0.7g+0.3\,\mathrm{MAE}_{\mathrm{OOF}},0.25,1.8)$. The parent OOF MAE is 0.620434 for precision and 0.644341 for fast. Version 1.1 retains the precision scale model and parent MAE, recomputes its inputs and recalibrates $q$. OOF errors were also used to choose the stack. They are development estimates.

For sorted calibration scores $r_i=|y_i-\hat y_i|/s_i$, take the one-based rank $\lceil0.90(n+1)\rceil$. Also assign every molecule weight $1/n_g$ for its scaffold of size $n_g$. Take the first sorted score reaching cumulative weight $0.90(G+1)$ across $G$ groups. Use the larger quantile for $[\hat y-qs,\hat y+qs]$.

| Mode | Molecules / groups | Molecule quantile | Group quantile | Selected |
|---|---:|---:|---:|---:|
| 1.0 fast | 536 / 220 | 2.686939 | 2.482632 | 2.686939 |
| 1.0 precision | 536 / 220 | 2.570270 | 2.418862 | 2.570270 |
| 1.1 precision | 219 / 106 | 2.218964 | 2.436738 | 2.436738 |

The 1.1 development scale percentiles 40 and 75 were 0.527800 and 0.638308. The low-scale subgroup retained 186/605 cases with MAE 0.509. The high-scale subgroup contained 193/605 with MAE 1.099. These cutoffs describe uncertainty, not observed residuals.

## 7. Reading the benchmark

On identical S2 structures, precision MAE fell from 0.819 to 0.765 logS. The paired 95% percentile interval for the change was [−0.076, −0.024], from 5,000 resamples of 288 scaffold groups with seed 93218. Each resample divides summed error changes by its total number of molecules. All 143 acyclic test cases contribute as one group. The unseen-scaffold subset improved from 0.923 to 0.875.

Nominal 90% coverage was 88.9% overall and 87.6% for novel scaffolds in 1.1. Mean width fell from 3.153 to 2.944 log units. Errors above two log units rose from 46 to 47 cases. The plain update with the extended branches reached MAE 0.76514 versus 0.76495 for the gated update. The small difference and simultaneous data, training and inference changes preclude attributing the full gain to the gate.

Measurement providers overlap, experimental conditions vary, and calibration exchangeability may fail. [Older panels](../results/retention.json) monitor retention. For future model selection, reserve new measurements and preserve the data lineage. Use the [smoke test](../smoke_test.py) to check installed inference separately from training reproducibility.
