# gene-release-align

Align the gene identifiers of single-cell count matrices to one Ensembl release.

Published datasets name their genes by HGNC symbol or Ensembl gene ID, each from the Ensembl release that
was current when the data were processed. Before such datasets are merged, the gene axes have to agree.
`gene-release-align` detects the release of a dataset, maps its gene names to Ensembl gene IDs of that
release, follows Ensembl's stable-ID history release by release to a target release (default 110), and
returns the result as a sparse linear map with a record of what happened to every gene.

Scope: human, GRCh38, Ensembl releases 80–110, raw counts.

- All reference data are inside the wheel (1.6 MB). Nothing is downloaded at run time.
- Works on sparse matrices; a laptop is enough (about 11,500 cells x 59,000 genes: 18 s, 2.8 GB).
- Dependencies: numpy, scipy, pandas, anndata.

## Install

```sh
pip install gene-release-align
```

Python 3.10 or newer.

## Use

Command line:

```sh
# which Ensembl release do these gene names come from?
gene-release-align detect genes.tsv

# the gene map as a table (needs only the gene list)
gene-release-align map genes.tsv -o map.tsv

# align an h5ad file, or a folder with matrix.mtx, genes.tsv (or features.tsv) and barcodes.tsv
gene-release-align align study.h5ad -o aligned.h5ad --report report.tsv
gene-release-align align matrix_folder/ -o aligned.h5ad
```

`genes.tsv` is a tab-separated file without header; the gene names are in the first column unless
`--gene-column` says otherwise. Every command prints the match score of each release and the number of
genes after each step.

Python:

```python
import anndata as ad
import gene_release_align as gra

adata = ad.read_h5ad("study.h5ad")
aligned = gra.align(adata)  # new AnnData, genes of Ensembl 110 as HGNC symbols

gene_map = gra.build_map(adata.var_names)  # or keep the map
gene_map.report()  # genes before and after each step, genes per rule
gene_map.to_frame()  # input, output, weight, rule, step
aligned = gene_map.apply_anndata(adata)  # same result as align()
counts = gene_map.apply(adata.X)  # scipy sparse matrix, cells x output genes
```

Main options (`build_map`, `align`, and the `map` and `align` commands):

| Python | Command line | Meaning |
|---|---|---|
| `source_release=None` | `--source-release N` | Ensembl release of the input; detected if not given |
| `target_release=110` | `--target-release N` | release to align to |
| `output="symbol"` | `--output symbol\|ensembl` | gene names of the target release, or Ensembl gene IDs |
| `hgnc_filter=True` | `--no-hgnc-filter` | keep only approved HGNC symbols (symbol output only) |
| `duplicates="error"` | `--duplicates error\|sum` | duplicate input names: stop, or add the columns up |
| `round=False` (`align`, `apply`) | `--round` | round the result half to even |
| `layers=None` (`align`) | `--layers A B` | layers to transform besides `X` |
| `gene_column=None` (`align`) | `--gene-column COL` | where the gene names are, if not in `var_names` or the first column |

## The method

Input: the gene names of a count matrix. They may be HGNC symbols, or Ensembl gene IDs with or without a
version suffix (`ENSG00000141510.18`) and with `_PAR_Y` duplicates, as in GENCODE annotations.

1. **Normalise Ensembl IDs.** A `_PAR_Y` column and its partner (the same ID without the suffix) are
   replaced by their mean, rounded half to even, under the partner's ID. Version suffixes are removed.
2. **Detect the source release** (skipped if given). For each release from 80 to 110, the fraction of names
   found is computed: as gene names if any name is not an Ensembl ID, otherwise as gene IDs. The first
   release with the strictly highest fraction wins; the search stops at a release that matches every name.
3. **Gene names to Ensembl IDs** in the source release. The candidates of a name are all genes with that
   name, without those of biotype `antisense` and those whose biotype contains `pseudogene`. No candidate:
   the gene is dropped. One: it is assigned. Several: its counts are split evenly. Counts that reach the
   same ID are summed. Names that already are Ensembl IDs pass through.
4. **Biotype filter** in the source release: IDs that are unknown, `antisense` or `*pseudogene*` are dropped.
5. **Release walk** to the target, one Ensembl mapping session (release r to r+1) at a time, using the gene
   rows of Ensembl's `stable_id_event` table in which the ID changes. An ID without such a row is unchanged.
   An ID that is retired without successor is dropped. An ID with one successor is moved to it (and summed
   with the successor if that already exists). An ID with several successors is split evenly over them. Of
   the 30 steps from 80 to 110, 22 have a mapping session; in the others every ID passes through.
6. **Biotype filter** again, in the target release.
7. **Output names**: Ensembl IDs, or (default) the gene names of the target release. IDs without a gene name
   are dropped; IDs with the same name are summed.
8. **HGNC filter** (default for symbol output): a name is kept if it is an approved symbol of the locus group
   *protein-coding gene* or *non-coding RNA* in the bundled HGNC table.

Only step 1 rounds. `--round` rounds the final matrix half to even.

Cases without a meaningful answer stop with a message instead of guessing: duplicate input names (unless
`duplicates="sum"`), and names that match no release. A `_PAR_Y` column without partner is kept under its
own ID with a warning. Non-integer input gives a warning.

## What you get

A `GeneMap` holds a sparse matrix `M` with one row per input gene and one column per output gene. An entry
is the share of an input gene's counts that reaches an output gene: 1, or 1/n after even splits. Applying
the map is `X @ M`, computed in float64 and stored as float32. (The two columns of a PAR pair have weight
0.5 in `M`; `apply` adds the rounding of step 1.)

- `gene_map.to_frame()` and `gene-release-align map`: one row per pair of input and output gene, with
  `weight`, and with `rule` and `step` telling what happened to the input gene (`one_to_one`,
  `symbol_split`, `retired`, `moved`, `split`, `pseudogene`, `not_in_hgnc`, ...). Dropped input genes have
  an empty `output` and weight 0.
- `gene_map.report()` and `--report`: one row per step with the genes before and after, and the number of
  genes each rule applied to.
- `gene_map.provenance`: one row per input gene with its fate (`kept`, `partial`, `dropped`).
- The aligned AnnData keeps `obs`, `obsm`, `obsp` and `uns`. `var` lists, per output gene, the Ensembl
  ID(s), the input names it was built from and their number. `uns["gene_release_align"]` records the
  package version, the releases, the parameters and the reference data. `varm`, `varp`, `raw` and layers
  that were not transformed are dropped with a warning.

The map table can be applied outside Python. In R, for a `counts` matrix of cells x genes:

```r
library(Matrix)
map <- read.delim("map.tsv", quote = "", stringsAsFactors = FALSE)
map <- map[map$output != "", ]
out <- unique(map$output)
M <- sparseMatrix(i = match(map$input, colnames(counts)), j = match(map$output, out), x = map$weight,
                  dims = c(ncol(counts), length(out)), dimnames = list(colnames(counts), out))
aligned <- counts %*% M
```

(This applies the linear map; the half-to-even rounding of PAR means is done only by the package.)

## Reference data

Bundled in the package and listed by `gene-release-align info`:

| Table | Content | Source |
|---|---|---|
| `genes_80_110.tsv.gz` | per gene: ID, name, biotype, contig, first and last release | gene rows of the Ensembl GTFs, releases 80–110 |
| `stable_id_events_80_110.tsv.gz` | old ID, new ID, old release, new release | Ensembl core database, release 110: `stable_id_event`, `mapping_session` |
| `hgnc_2024-03.tsv.gz` | approved symbol, status, locus group, Ensembl gene ID | HGNC custom download, March 2024 |

To rebuild the Ensembl tables from source, or to use releases newer than 110:

```sh
gene-release-align download --release 112            # GTFs 80-112 and the mapping tables, about 1.6 GB
gene-release-align align study.h5ad -o aligned.h5ad --target-release 112 --data-dir ~/.cache/gene-release-align
```

`download` fetches from `ftp.ensembl.org` over HTTPS, builds the same compact tables into
`~/.cache/gene-release-align` (or `--data-dir`), and removes the downloaded files unless `--keep-raw` is
given. `--events-only` fetches just the two mapping tables. Every other command uses such a directory when
`--data-dir` or the environment variable `GENE_RELEASE_ALIGN_DATA` names it; otherwise the bundled data are
used. In Python: `gra.build_map(names, reference=gra.load_reference(data_dir))`. A newer HGNC table is not
downloaded; pass an HGNC custom download with the columns *Approved symbol*, *Status*, *Locus group* and
*Ensembl gene ID* as `--hgnc-file`.

`download --from-release 80 --release 110` reproduces the bundled Ensembl tables byte for byte.

## Known issues (future work)

None of these is changed in version 0.1.

1. **Alternative-contig copies in releases 80 and 81.** The main GTFs of these two releases list genes on
   alternative haplotype contigs under the same name (4,784 and 5,540 genes off the primary chromosomes;
   8 genes named HLA-A against 1 from release 82 on). A symbol is split evenly over all copies, and the
   alternative copies are dropped by the release-110 biotype filter, so the gene keeps a fraction of its
   counts (HLA-A one eighth). This affects symbol-input data detected at release 80 or 81. Possible fix:
   candidates on primary chromosomes only (the bundled gene table carries the contig for this).
2. **The antisense filter depends on the release.** The biotype is `antisense` in releases 80–89 and 92–96,
   `antisense_RNA` in 90–91, and absent from 97 on. Antisense genes are therefore removed for data detected
   at some releases and kept for others. Possible fix: no antisense removal, or one release-independent
   definition.
3. **PAR genes are averaged.** Where the `_PAR_Y` copy has zero counts, the mean halves the X count.
   Possible fix: sum the two copies, which also removes the only rounding step.
4. **The HGNC filter matches by symbol and ignores `Status`.** Genes renamed between Ensembl 110 and the
   HGNC table are dropped (for example PIFO/CIMAP3, C1orf112/FIRRM), and withdrawn entries with a kept locus
   group pass. Possible fix: match on HGNC's Ensembl gene ID column and require `Approved`.
5. **Even splits ignore the mapping score.** `stable_id_event` carries a score per mapping; session
   87→88 splits 24 IDs twelve ways.
6. **Scope.** Other species and backed (out-of-core) AnnData files are not supported. Releases above 110
   work only after `download`.

## Limitations

- Human, assembly GRCh38, Ensembl releases 80–110 with the bundled data.
- The method only walks forward: the target release must not be older than the source release.
- Made for raw counts. The map is linear, so other additive values can be passed, but splitting and summing
  normalised or log-transformed values is not meaningful.
- An Ensembl ID is recognised by the prefix `ENSG`.

## Data sources and licences

The code is released under the MIT licence. The bundled tables are derived from:

- **Ensembl** (releases 80–110): GTF files and the `stable_id_event` and `mapping_session` tables of the
  human core database, from <https://ftp.ensembl.org>. Ensembl imposes no restrictions on access to, or use
  of, its data. Martin FJ et al. Ensembl 2023. *Nucleic Acids Res.* 2023;51(D1):D933–D941.
- **HGNC**: custom download from <https://www.genenames.org/download/custom/>, March 2024. HGNC data are
  released under CC0. Seal RL et al. Genenames.org: the HGNC resources in 2023. *Nucleic Acids Res.*
  2023;51(D1):D1003–D1009.

## Development

The repository is set up with [pixi](https://pixi.sh):

```sh
pixi install            # environment with Python 3.13, the package (editable), pytest and ruff
pixi run test           # no network, no external files
pixi run lint           # ruff check and format check; `pixi run format` applies the fixes
pixi run -e py310 test  # other environments: py310, py311, py312, py313, oldest (oldest dependency versions)
pixi run build          # source distribution and wheel in dist/
pixi run python tools/build_bundled_data.py --help    # rebuild the bundled tables from local files
```

## Citation

If you use this package, please cite it (see [`CITATION.cff`](CITATION.cff)).
