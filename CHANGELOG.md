# Changelog

## 0.1.2 (2026-12-23)

- References the publication the package was developed for in the README, `CITATION.cff` and the
  project URLs: *An integrated cardiac transcriptome atlas defines core disease and ageing signatures of the human heart*.
  No change to the code or the bundled data.

## 0.1.1 (2026-12-09)

- README streamlined. No change to the code or the bundled data.

## 0.1.0 (2026-12-09)

First release.

- `build_map`, `detect_release`, `align`, `GeneMap` (`apply`, `apply_anndata`, `to_frame`, `report`,
  `provenance`) and the command line `gene-release-align detect | map | align | info | download`.
- Reference data bundled in the wheel: genes of Ensembl releases 80–110 (human, GRCh38), the stable-ID
  events of the 22 mapping sessions between them, and the HGNC table of March 2024.
- `gene-release-align download` rebuilds the Ensembl tables from the Ensembl FTP site, also for releases
  newer than 110.
