"""AnnData in and out: ``align``, and readers for h5ad files and 10x-style Matrix Market folders."""

from __future__ import annotations

import gzip
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .genemap import build_map

H5AD_SUFFIXES = (".h5ad", ".hd5f", ".hdf5", ".h5")
ARRAY_CHUNK_VALUES = 8_000_000


def align(
    adata,
    gene_column: str | None = None,
    *,
    layers: Iterable[str] | None = None,
    round: bool = False,
    **kwargs,
):
    """Align the genes of an AnnData to the target Ensembl release and return a new AnnData.

    ``gene_column`` names the column of ``adata.var`` that holds the gene names (default: ``var_names``).
    ``layers`` are transformed together with ``X``; ``round`` rounds the result half to even. All other
    keyword arguments go to :func:`gene_release_align.build_map`. The map itself is not returned; use
    ``build_map`` and ``GeneMap.apply_anndata`` to keep it.
    """
    gene_map = build_map(gene_names(adata, gene_column), **kwargs)
    return gene_map.apply_anndata(adata, layers=layers, round=round)


def gene_names(adata, gene_column: str | None = None) -> list:
    """Gene names of an AnnData: ``var_names`` or the column ``gene_column`` of ``var``."""
    if gene_column is None:
        return list(adata.var_names)
    if gene_column not in adata.var.columns:
        raise KeyError(f"Column {gene_column!r} is not in var; columns: {list(adata.var.columns)}")
    return list(adata.var[gene_column])


# --------------------------------------------------------------------------------------------------------
# Readers


def _open_binary(path: Path):
    """Open a plain or gzip-compressed file for reading bytes."""
    path = Path(path)
    with open(path, "rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rb")
    return open(path, "rb")


def read_name_table(path: str | os.PathLike) -> pd.DataFrame:
    """A tab-separated table without header (``genes.tsv``, ``barcodes.tsv``); quotes are removed."""
    with _open_binary(Path(path)) as handle:
        return pd.read_csv(
            handle, sep="\t", header=None, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8"
        )


def read_gene_list(path: str | os.PathLike, column: int | str | None = None) -> list[str]:
    """Gene names from one column of a tab-separated file without header (default: the first column;
    ``column`` counts from 1)."""
    table = read_name_table(path)
    index = _column_index(column, table.shape[1], path)
    return table[index].tolist()


def _column_index(column: int | str | None, n_columns: int, path) -> int:
    if column is None:
        return 0
    try:
        index = int(column) - 1
    except (TypeError, ValueError):
        raise ValueError(
            f"For {path} the gene column must be a column number (1 = first), got {column!r}"
        ) from None
    if not 0 <= index < n_columns:
        raise ValueError(f"{path} has {n_columns} column(s); gene column {column} does not exist")
    return index


def read_mtx(path: str | os.PathLike) -> sp.csr_matrix:
    """Read a Matrix Market file (coordinate or array format, plain or gzip) as a sparse matrix.

    Array-format files, which list every entry, are read in chunks and never held densely.
    """
    path = Path(path)
    with _open_binary(path) as handle:
        header = handle.readline().decode("utf-8").split()
        if len(header) < 5 or header[0] != "%%MatrixMarket":
            raise ValueError(f"{path}: not a Matrix Market file")
        layout, symmetry = header[2].lower(), header[4].lower()
        if layout == "array" and symmetry == "general":
            line = handle.readline().decode("utf-8")
            while line.startswith("%") or not line.strip():
                line = handle.readline().decode("utf-8")
            n_rows, n_cols = (int(value) for value in line.split()[:2])
            return _read_array_body(handle, n_rows, n_cols, path)
    import warnings

    import scipy.io

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # scipy's notice about sparse arrays
        return sp.csr_matrix(scipy.io.mmread(str(path)))


def _read_array_body(handle, n_rows: int, n_cols: int, path: Path) -> sp.csr_matrix:
    """Entries of an array-format file in column-major order, chunked by whole columns."""
    columns_per_chunk = max(1, ARRAY_CHUNK_VALUES // max(n_rows, 1))
    blocks = []
    n_read = 0
    reader = pd.read_csv(
        handle,
        header=None,
        dtype=np.float64,
        chunksize=columns_per_chunk * n_rows,
        engine="c",
        skip_blank_lines=True,
    )
    for chunk in reader:
        values = chunk[0].to_numpy()
        if len(values) % n_rows:
            raise ValueError(f"{path}: {n_read + len(values)} entries, not a multiple of {n_rows} rows")
        n_read += len(values)
        blocks.append(sp.csc_matrix(values.reshape((n_rows, -1), order="F")))
    if n_read != n_rows * n_cols:
        raise ValueError(f"{path}: expected {n_rows * n_cols} entries, found {n_read}")
    return sp.hstack(blocks, format="csc").tocsr()


def _find(folder: Path, *stems: str) -> Path:
    for stem in stems:
        for name in (stem, stem + ".gz"):
            if (folder / name).exists():
                return folder / name
    raise FileNotFoundError(f"{folder}: none of {', '.join(stems)} (optionally .gz) found")


def read_10x_folder(folder: str | os.PathLike, gene_column: int | str | None = None):
    """Read a folder with ``matrix.mtx``, ``genes.tsv`` (or ``features.tsv``) and ``barcodes.tsv`` (each
    optionally ``.gz``) as an AnnData of cells x genes.

    The gene names are the first column of the gene file unless ``gene_column`` gives another column number
    (1 = first). The matrix may be stored genes x cells (10x, Seurat export) or cells x genes.
    """
    import anndata as ad

    folder = Path(folder)
    gene_path = _find(folder, "genes.tsv", "features.tsv")
    genes = read_name_table(gene_path)
    names = genes[_column_index(gene_column, genes.shape[1], gene_path)].tolist()
    barcodes = read_name_table(_find(folder, "barcodes.tsv"))[0].tolist()
    matrix = read_mtx(_find(folder, "matrix.mtx"))
    matrix = matrix.astype(np.float32)
    if matrix.shape == (len(names), len(barcodes)):
        matrix = matrix.T.tocsr()
    elif matrix.shape != (len(barcodes), len(names)):
        raise ValueError(
            f"{folder}: the matrix is {matrix.shape[0]} x {matrix.shape[1]} but there are {len(names)} genes "
            f"and {len(barcodes)} barcodes"
        )
    adata = ad.AnnData(
        X=matrix, obs=pd.DataFrame(index=pd.Index(barcodes)), var=pd.DataFrame(index=pd.Index(names))
    )
    return adata


def read_input(path: str | os.PathLike, gene_column: int | str | None = None):
    """Read an h5ad file or a 10x-style folder. Returns the AnnData and its gene names."""
    import anndata as ad

    path = Path(path)
    if path.is_dir():
        adata = read_10x_folder(path, gene_column)
        return adata, list(adata.var_names)
    if not path.exists():
        raise FileNotFoundError(f"{path}: no such file or folder")
    if path.suffix.lower() not in H5AD_SUFFIXES:
        raise ValueError(f"{path}: expected an h5ad file ({', '.join(H5AD_SUFFIXES)}) or a 10x-style folder")
    adata = ad.read_h5ad(path)
    return adata, gene_names(adata, gene_column)
