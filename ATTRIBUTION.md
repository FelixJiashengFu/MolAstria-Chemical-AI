# Data and model credits · 数据与模型来源

## 1.2 continuation · 续训版

Parent model [MolAstria Chemical AI 1.1](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.1) and [original inference code](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/c9b49529183911dd0b6fa6193ae457a3fc1badce). The 34 parent files are unchanged. New inference files reside in `v12/` on the Hub and `.models/v12/` in a GitHub checkout. See the 1.1 section for the original sources.

**ChEMBL 37** · Data from [ChEMBL, EMBL-EBI](https://www.ebi.ac.uk/chembl/) · [Release 37](https://doi.org/10.6019/CHEMBL.database.37) · [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/) · [database paper](https://doi.org/10.1093/nar/gkad1004). ChEMBL-derived tables include v12/records.csv and the corresponding numeric references in v12/extension.npz. Database version returned by the public API on 26 December 2026. The ChEMBL-derived data tables in this project are provided under the same CC BY-SA 3.0 terms. Changes include measurement filtering, molecular standardization and deduplication, log unit conversion, aggregation by molecular structure and partitioning. ChEMBL activity IDs, assay IDs and document IDs trace each retained fit record. The AstraZeneca solid-starting-material assay [CHEMBL3301364](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL3301364) was reserved for a separate evaluation. No single license is asserted over the whole model, upstream code and data.

**External validation only** · [BigSolDB 2.2](https://doi.org/10.5281/zenodo.22648301), L. Krasnov, D. Malikov, M. Kiseleva, S. Tatarin, S. Sosnin & S. Bezzubov, [paper](https://doi.org/10.1038/s41597-025-05559-8). [MixtureSolDB v3](https://doi.org/10.5281/zenodo.18660057), D. Malikov, L. Krasnov, M. Kiseleva, E. Meshcheriakova, F. Kuznetsov, V. Elistratov, M. Vasiyarov, S. Tatarin & S. Bezzubov, [paper](https://doi.org/10.1038/s41597-026-07047-z). Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only pure-water data at 293.15–303.15 K were considered. See PROTOCOL.md for conversion, selection and aggregation.

**Software guidance** · Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). RDKit identity checks and scientific figure review.

## 1.1 parent · 上一版来源

MolAstria 1.1 is a continuation of a locally fitted aqueous-solubility ensemble. The project uses several upstream components with different terms. No single license is asserted over all code, data and weights. The authors and providers listed below do not endorse this project.

MolAstria 1.1 延续了本地训练的水溶解度模型。各项上游材料分别适用其来源条款。本页列出数据版本、处理方式和适用范围。所列作者及机构并未为本项目背书。

## Reference measurements · 实验参考表

**AqSolDBc** — Pierre Llompart, Claire Minoletti, Shamkhal Baybekov, Dragos Horvath, Gilles Marcou and Alexandre Varnek. [Recherche Data Gouv, V2, DOI 10.57745/CZVZIA](https://doi.org/10.57745/CZVZIA). The catalog lists the AqSolDBc.tab update on 4 December 2024 and the [Etalab Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2018/11/open-licence.pdf). See their [curation study](https://doi.org/10.1038/s41597-024-03105-6). We used the [two-column research mirror by Jackson Burns](https://github.com/JacksonBurns/interpretable_aqueous_solubility/blob/6318c5c417c9e9471c38c2c8f1702fcfe54850a3/data/aqsoldbc.csv) during primary repository maintenance. It was checked against the cited Git commit, not byte-compared with the Dataverse original. The earlier [AqSolDB](https://doi.org/10.7910/DVN/OVHAW8) was produced by Sorkun, Khetan and Er (2019). See [upstream CC0 notice](https://github.com/mcsorkun/AqSolDB/blob/master/data/LICENSE).

**EPA water solubility** — Charles N. Lowe, Nathaniel Charest, Christian Ramsland, Daniel T. Chang, Todd M. Martin and Antony J. Williams. U.S. EPA, Office of Research and Development, [data record](https://doi.org/10.23719/1528708), catalog update 6 March 2023. See [article](https://doi.org/10.1021/acs.chemrestox.2c00379), [federal catalog](https://catalog.data.gov/dataset/transparency-in-modeling-through-careful-application-of-oecds-qsar-qspr-principles-via-a-c) and [EPA data license and disclaimer](https://pasteur.epa.gov/license/sciencehub-license.html). The compilation draws on multiple providers. The EPA policy for agency-produced information does not establish one global license for all source materials.

**Changes** — The release filters structures by molecular scope, canonicalizes SMILES, groups by connectivity, removes overlaps with prior data and derives scaffold identifiers and feature matrices. It retains experimental logS values and row references for 4,923 fitted AqSolDBc and 1,173 additional EPA S1 structures. The paired EPA S2 benchmark uses 605 held-out structures. Row numbers refer to the mirror or workbook sheet, with the header counted. Reference tables and label-bearing context matrices are part of the model snapshot. Raw source workbooks are excluded.

**处理说明**　原始结构经过适用域检查、规范化、连通性分组和跨库去重。运行时查询的 6,096 条记录来自 AqSolDBc 拟合区和 EPA S1 增量区，保留实验 logS 与行号。AqSolDBc 行号对应上面注明的镜像，EPA 行号对应工作表。EPA S2 仅用于评估。不同实验来源可能重叠。

The legacy evaluation additionally used the OChem mirror from the same Llompart study, [BigSolDB 2.1](https://doi.org/10.5281/zenodo.18552681) by Lev Krasnov, Dmitry Malikov, Marina Kiseleva, Sergei Tatarin, Sergey Sosnin and Stanislav Bezzubov (9 February 2026), and [SolCbio3 v1](https://doi.org/10.5281/zenodo.18624099) by Esteban Bertsch-Aguilar, Frederick Schosinsky, Nahomy Quiros, Silvana Pinheiro and William J. Zamora Ramírez (12 February 2026). Both Zenodo datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their evaluation used scope filtering, deduplication and aggregation. BigSolDB was restricted to water near 298.15 K. SolCbio3 tests a distinct intrinsic-solubility endpoint.

## Upstream components · 上游组件

- [CheMeleon v2](https://doi.org/10.5281/zenodo.15460715) by Jackson Burns, [MIT notice](licenses/CHEMELEON.txt). The local encoder was numerically checked against Chemprop 2.2.1.
- [Monroe](https://github.com/blazejba/Monroe/tree/48fc84f3a6d8bd2d16355206e60b85d6f900c031) by Błażej Banaszewski and collaborators, [MIT notice](vendor/encoder/LICENSE). The inference package uses selected upstream modules and the default checkpoint with local loading and conformer preparation.
- [TabICLv2](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19) by the Soda team at Inria, [BSD 3-Clause notice](licenses/TABICL.txt). The base regressor is frozen.
- The local shared-weight fusion network draws on [TabM](https://arxiv.org/abs/2410.24210). Interval calibration draws on [hierarchical conformal prediction](https://arxiv.org/abs/2306.06342).
- Molecular quality checks and visualization used guidance from Kassis, Agarwal, He, Patel and Brueckner (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
