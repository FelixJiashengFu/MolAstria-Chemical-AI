# From a molecular graph to an aqueous logS estimate

> This appendix documents the 1.1 parent. See [1.2 methods and validation](CONTINUATION-1.2.md) for the current version.

[Project overview](../README.md) · [简体中文](ENCODERS.zh-CN.md) · [Model and data credits](../ATTRIBUTION.md)

This appendix follows one molecule through **MolAstria 1.1 precision inference**. The caller supplies only a molecular graph as SMILES. The predictor also needs stored model parameters, projections, reference features and experimental labels. No measured property of the query is required as an input.

![Coumarin graph encodings](figures/encoders-en.png)

## 1. Follow coumarin through the pipeline

For `O=c1ccc2ccccc2o1`, the following shapes were checked with the pinned RDKit build. The graph encoders use different hydrogen conventions, so their atom counts differ.

| Representation | Shape for one coumarin molecule | Destination |
|---|---:|---|
| Calculated molecular features | 1 × 121 | Trees, kernel, fusion and selected TabICL columns |
| Morgan bits | 1 × 2,048 | Similarity, kernel and 414 selected tree inputs |
| CheMeleon atom and directed bond rows | 11 × 72 and 24 × 14 | 2,048-dimensional molecular vector |
| Monroe atomic scalars and categorical codes | 17 × 8 and 17 × 11 | GRIT node projection |
| Monroe coordinates and directed edge codes | 17 × 3 and 36 × 4 | GRIT geometry and edge projection |
| Monroe graph representation | 1 × 720 | Kernel, fusion and PCA |
| Fusion input | 1 × 2,889 | Two networks, eight member outputs each |
| TabICL input before its internal preprocessing | 1 × 85 | Regression with a 6,096-row reference context |

The [structure parser](../molsol/chemistry.py) checks graph scope, writes canonical isomeric SMILES and reparses it. It uses the first 14 characters of the InChIKey to look up **connectivity** and a chirality-agnostic Bemis–Murcko scaffold to look up skeleton membership. These lookups serve different purposes from fingerprint similarity. A Tanimoto score of 1 can occur for molecules with different connectivities.

The 121 inputs comprise 94 RDKit descriptors, 15 SMARTS pattern counts and 12 additional features, including aromatic fraction and polar surface area per molecular mass. The program checks feature names, order and RDKit version at startup. The Morgan generator uses radius 2 and a folded 2,048-bit vector without chirality. Other paths retain specified stereochemical information.

## 2. CheMeleon and directed bond messages

[Local encoder](../molsol/graphs.py) · [CheMeleon v2 weights](https://doi.org/10.5281/zenodo.15460715) · [Chemprop 2.2.1](https://github.com/chemprop/chemprop/tree/v2.2.1)

Each atom row holds categorical fields for atomic number, total degree, formal charge, chirality, hydrogen count and hybridization. Their widths including unknown slots are 38, 7, 6, 5, 6 and 8. An aromatic flag and atomic mass multiplied by 0.01 complete the 72 inputs. Each 14-component bond row has a reserved null flag, four type indicators, conjugation and ring flags, and seven stereo slots including unknown. Each chemical bond produces two consecutive directed edges with the same bond features. Flipping the low bit of an edge index recovers its reverse.

Let $x_u$ be the source atom row and $e_{uv}$ the bond row. The initial projection uses 86 columns. With $\rho$ denoting ReLU, the depth-six network initializes

$$
z_{uv}=W_i[x_u \Vert e_{uv}], \qquad h_{uv}^{(0)}=\rho(z_{uv}).
$$

Five updates share the same $W_h$. Each removes the immediate reverse message before applying the learned projection. The skip term is the preactivation $z_{uv}$.

$$
h_{uv}^{(t+1)}=\rho\left(z_{uv}+W_h\left[\sum_{w\in N(u)} h_{wu}^{(t)}-h_{vu}^{(t)}\right]\right).
$$

For each atom, concatenate the original 72 features and the sum of final incoming messages. A biased 2,120-to-2,048 linear map followed by ReLU produces the atom representation. Its arithmetic mean over the molecule gives the graph vector. The encoder contains **8,714,240 parameters**.

## 3. Monroe and the 3D graph transformer

[Conformer preparation](../molsol/spatial.py) · [Node and edge features](../vendor/encoder/monroe/model/featurizer.py) · [GRIT implementation](../vendor/encoder/monroe/model/grit.py) · [Monroe paper](https://arxiv.org/abs/2608.18982)

**Geometry.** The code adds explicit hydrogens and requests a single conformer. It tries ETKDGv3 with seeds 2026 and 2027, then distance geometry without the torsion and basic-knowledge preferences with seeds 2028 and 2029 if embedding fails. It minimizes with MMFF94s, using UFF when MMFF parameters are unavailable. Precision mode returns a structured error if geometry generation or convergence fails. Coumarin converged with seed 2026 and MMFF94s.

**Projection.** Eleven categorical atom fields describe valence, hybridization, element, hydrogen count, aromaticity, ring membership, chirality, period, degree and group. Each field contributes a learned 128-vector, summed across fields. Eight scalar inputs include formal charge, atomic mass, radii and periodic-table properties. The melting point here belongs to the **element**. The code never requests the query compound’s experimental melting point.

| Input | Categorical embedding | Radial basis features | Walk features | Projection |
|---|---:|---:|---:|---:|
| Atom | 128 | 8 × 32 | 16 | 400 → 720 |
| Edge | 128 | 32 | 16 | 176 → 720 |

The four edge codes describe conjugation, ring membership, bond type and stereo. Extra edges encode specified double-bond geometry and local chiral orientation. The random walk uses undirected chemical bonds with self-loops. For the row-normalized transition matrix $P$, the 16 node features use $(P^k)_{ii}$ and edge features use $[(P^k)_{ij}+(P^k)_{ji}]/2$ for $k=1,\ldots,16$. Stereo edges can read these probabilities without creating new walk transitions.

**Attention.** A virtual node connects to every atom in both directions. The ten sparse attention layers each have ten 72-dimensional heads. Edge-conditioned source keys and destination queries produce scores with a signed square-root transform and clipping. A projection of the walk vector biases the logits. Softmax normalizes incoming edges per destination and head. Updates combine node values and edge messages, degree scaling, residual connections, batch normalization and a 720 → 1,440 → 720 node feed-forward path. Ten-head gated attention pooling returns 720 values per graph.

The loaded encoder has **58,641,357 parameters**, excluding buffers and upstream task heads. The checkpoint retains distances to the virtual node at the coordinate origin. Arbitrary translations of externally supplied coordinates therefore need not preserve the representation. The supported route computes its own coordinates from SMILES.

## 4. TabICLv2 and the four-way prediction

[Context projection](../second/shared.py) · [Inference orchestration](../second/engine.py) · [TabICLv2 checkpoint](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19) · [TabICLv2 implementation](https://github.com/soda-inria/tabicl)

The 85 columns comprise 37 selected molecular features and 24 principal components from each graph encoder. The two stored PCA matrices have shapes 24 × 2,048 and 24 × 720. Each applies $(x-\mu)V^\mathsf{T}$ using its own saved mean and basis. Version 1.1 combines 4,923 original and 1,173 additional labeled rows. Calling the regressor’s fit method prepares this context while keeping the **28,544,991 pretrained parameters** fixed.

| TabICL stage | Blocks | Heads per block | What changes |
|---|---:|---:|---|
| Column embedding | 3 | 8 | Target-aware grouping in circular triples, 128 inducing points, width 128 |
| Row interaction | 3 | 8 | Rotary position encoding and four 128-wide summary tokens |
| In-context prediction | 12 | 8 | Concatenated width 512, feed-forward width 1,024, regression output of 999 quantiles |

MolAstria requests the predictive mean. The wrapper averages across **16 inference views** in 1.1 and four in 1.0 precision. These views share one checkpoint. Its internal quantiles do not define MolAstria’s displayed interval.

| Precision branch | Weight | Computation |
|---|---:|---|
| [CatBoost](../second/engine.py) | 17.64% | Average of two ensembles with 1,190 and 960 trees, using 121 + 414 inputs |
| [Kernel regression](../molsol/kernel.py) | 25.35% | Molecular trend plus a weighted sum of similarities to 6,096 references |
| [Fusion](../molsol/fusion.py) and [gated update](../second/continue_train.py) | 24.14% | 121 + 2,048 + 720 inputs, shared layers of widths 256, 192 and 128, averaged across members and seeds |
| TabICLv2 | 32.87% | Mean estimate from the 85-column representation |

The gated update mixes 80-dimensional projections of molecular and Monroe features. Its shared residual uses a bounded $3\tanh(r/3)$ correction to each member. Each network grew from 850,256 to 933,201 parameters. The four outer weights are unchanged. The [interval code](../molsol/stack.py) combines a local error estimate and development MAE, clips the resulting scale to [0.25, 1.8], then uses an independently calibrated multiplier of approximately 2.437 for 1.1. [Observed coverage](../results/comparison.json) was 88.9% over 605 EPA S2 structures and 87.6% on 250 molecules with unseen scaffolds.

## 5. Reproducibility and resource costs

The [predictor](../molsol/predict.py) processes at most 48 queries per chunk. Monroe sorts by graph size and processes up to 24 together. Sparse attention still uses dense transition-matrix powers during feature construction. Explicit hydrogens, graph size and the 16 context views all affect latency and memory. Reuse one predictor across calls to avoid reloading weights. Fast mode uses the earlier 2D ensemble and skips conformer generation, Monroe and TabICL.

Automatic device selection checks for CUDA and more than 4 GiB free at initialization. It caps PyTorch’s CUDA allocator at 64% of total device memory. The check does not guarantee a batch will fit or automatically retry an out-of-memory failure. Use smaller batches or select CPU explicitly. Fixed seeds improve repeatability, while conformer generation, floating-point reductions and software versions can still change results. A single optimized conformer cannot establish a solution-state population, crystal packing or the equilibrium ionization state.
