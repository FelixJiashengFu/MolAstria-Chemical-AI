# MolAstria research · 训练代码

The [1.3 graph training recipe](v13/README.md) covers the multi-endpoint models, the explicit paired S₀ follow-up and auxiliary physical inputs. See the [architecture and weights](../results/v13/architecture.json).

新版的分子图训练、交叉验证、本征校正与物性辅助实验见 [1.3 复现步骤](v13/README.md)。下方保留 1.2 的训练说明。

## 1.2 continuation code · 续训代码

These scripts describe and implement the 1.1 → 1.2 training run. Inference uses the [released weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.2.0) and needs none of the experimental archives below. The public source includes the training logic, split rules and aggregate measurements. Exact replay requires the original 1.0 and 1.1 split and feature archives, including the held-out labels. Those archives are not distributed here.

这些代码实现了本次续训和配对评估。日常推理只需权重。完整复现实验另需历史 1.0 与 1.1 分区、特征档案和留出标签。此处没有分发原始实验库、历史训练目录或逐分子测试标签。详见[训练细节](PROVENANCE.md)和[来源说明](../ATTRIBUTION.md)。

## Starting point

Use the same Python 3.12 environment as the top-level quickstart. From the repository, after `python download_model.py`, run `python research/prepare.py ../molastria-study`. This creates a new folder using the 34 verified parent assets only. Unset `MOLASTRIA_MODEL_DIR` before running any experiment. Never train inside the installed model directory.

- Supply the 1.0 and 1.1 archive folders named `molastria-sol` and `molastria-sol-1.1-training` via their common parent `MOLASTRIA_HISTORY`, or provide the archived `raw/v10`, `raw/v11` and `raw/parents.lock.json` bundle. [snapshot.py](training/snapshot.py) lists the exact files. Published inference weights alone cannot reconstruct held-out labels.
- In the new folder put [BigSolDB 2.2](https://doi.org/10.5281/zenodo.22648301) and [MixtureSolDB v3](https://doi.org/10.5281/zenodo.18660057) CSV files in `raw/`. File hashes are checked by [water.py](training/water.py).
- Use the archived [ChEMBL 37](https://doi.org/10.6019/CHEMBL.database.37) response pages in `raw/chembl/`. The helper `python -m training.fetch_chembl` queries the live public API. A different release will fail the version check and is unsuitable for exact replay.
- With all inputs present, run `python -B -u -m training.pipeline` from the new experiment folder. The entry point runs each stage in a separate process. The mapping in [pipeline.py](training/pipeline.py) defines the resume names. Use an unmodified copy of the approved source and normal Python mode, with assertions enabled.

The copied runtime includes post-training platform and CPU batching fixes. The original scores were generated on Windows with an RTX 2080. Cloud reproducibility, macOS training and byte-for-byte equality across devices have not been established. The [training protocol](../PROTOCOL.md), [interval supplement](../INTERVALS.md), [compact supplement](../COMPACT.md) and [frozen score summary](../results/paired.json) describe the recorded experiment.
