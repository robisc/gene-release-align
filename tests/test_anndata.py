"""align, apply_anndata and the readers."""

import gzip
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import gene_release_align as gra
from conftest import EXPECTED_WEIGHTS, SYMBOLS
from gene_release_align import anndata_io


def make_adata(n_cells=6, seed=1):
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(rng.integers(0, 9, size=(n_cells, len(SYMBOLS))).astype(np.float32))
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(
            {"donor": [f"d{i % 2}" for i in range(n_cells)]}, index=[f"cell{i}" for i in range(n_cells)]
        ),
        var=pd.DataFrame({"symbol": SYMBOLS}, index=[f"g{i}" for i in range(len(SYMBOLS))]),
    )
    adata.var_names = SYMBOLS
    return adata


def expected_dense(X):
    column = {
        name: np.asarray(X[:, i].todense()).ravel().astype(np.float64) for i, name in enumerate(SYMBOLS)
    }
    return {
        name: sum(weight * column[source] for source, weight in sources.items()).astype(np.float32)
        for name, sources in EXPECTED_WEIGHTS.items()
    }


def test_align(ref):
    adata = make_adata()
    adata.obsm["X_pca"] = np.arange(12.0).reshape(6, 2)
    adata.obsp["connectivities"] = sp.identity(6, format="csr")
    adata.uns["note"] = "kept"
    out = gra.align(adata, target_release=93, reference=ref)
    assert out is not adata and adata.n_vars == len(SYMBOLS)  # the input is not modified
    assert out.shape == (6, len(EXPECTED_WEIGHTS))
    expected = expected_dense(adata.X)
    dense = out.X.toarray()
    for j, name in enumerate(out.var_names):
        np.testing.assert_array_equal(dense[:, j], expected[name])
    assert out.obs.equals(adata.obs)
    np.testing.assert_array_equal(out.obsm["X_pca"], adata.obsm["X_pca"])
    assert out.obsp["connectivities"].shape == (6, 6) and out.uns["note"] == "kept"
    assert list(out.var.columns) == ["ensembl_ids", "source_names", "n_sources"]
    assert out.var.loc["A", "source_names"] == "A;H;I"
    record = out.uns["gene_release_align"]
    assert record["version"] == gra.__version__
    assert record["source_release"] == 90 and record["target_release"] == 93 and record["release_detected"]
    assert record["parameters"]["output"] == "symbol" and record["parameters"]["source_release"] == ""
    assert json.loads(record["reference"])["releases"] == [90, 93]


def test_align_gene_column(ref):
    adata = make_adata()
    adata.var_names = [f"g{i}" for i in range(adata.n_vars)]
    out = gra.align(adata, gene_column="symbol", target_release=93, reference=ref)
    assert set(out.var_names) == set(EXPECTED_WEIGHTS)
    with pytest.raises(KeyError, match="not in var"):
        gra.align(adata, gene_column="nope", target_release=93, reference=ref)


def test_layers_round_and_dropped_parts(ref):
    adata = make_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.layers["scaled"] = adata.X.copy()
    adata.varm["loadings"] = np.zeros((adata.n_vars, 2))
    adata.raw = adata.copy()
    gene_map = gra.build_map(SYMBOLS, target_release=93, reference=ref)
    with pytest.warns(UserWarning, match="Dropped because the gene axis changes") as caught:
        out = gene_map.apply_anndata(adata, layers=["counts"], round=True)
    message = str(caught[0].message)
    assert "layers['scaled']" in message and "varm['loadings']" in message and "raw" in message
    assert [name for name in out.layers.keys() if name is not None] == ["counts"]
    assert out.raw is None and not out.varm
    assert (out.layers["counts"] != out.X).nnz == 0
    assert np.array_equal(out.X.data, np.rint(out.X.data))
    assert out.uns["gene_release_align"]["parameters"]["round"] is True
    assert out.uns["gene_release_align"]["parameters"]["layers"] == "counts"
    with pytest.raises(KeyError, match="Layer"):
        gene_map.apply_anndata(adata, layers=["missing"])


def test_apply_anndata_checks_the_gene_number(ref):
    gene_map = gra.build_map(SYMBOLS[:5], target_release=93, reference=ref)
    with pytest.raises(ValueError, match="genes but the map was built for 5"):
        gene_map.apply_anndata(make_adata())


def test_h5ad_round_trip(tmp_path, ref):
    out = gra.align(make_adata(), target_release=93, reference=ref)
    path = tmp_path / "out.h5ad"
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    assert back.uns["gene_release_align"]["source_release"] == 90
    assert (back.X != out.X).nnz == 0 and list(back.var_names) == list(out.var_names)


def write_folder(folder, adata, *, array=False, compress=False, cells_by_genes=False, quoted=False):
    folder.mkdir()
    matrix = adata.X if cells_by_genes else adata.X.T
    path = folder / "matrix.mtx"
    if array:
        dense = matrix.toarray().astype(int)
        with open(path, "w") as handle:
            handle.write("%%MatrixMarket matrix array integer general\n%\n")
            handle.write(f"{dense.shape[0]} {dense.shape[1]}\n")
            handle.write("\n".join(str(v) for v in dense.ravel(order="F")) + "\n")
    else:
        scipy.io.mmwrite(str(path), sp.coo_matrix(matrix).astype(int))
    q = '"' if quoted else ""
    (folder / "genes.tsv").write_text(
        "".join(f"{q}{g}{q}\t{q}{g}{q}\t{q}Gene Expression{q}\n" for g in adata.var_names)
    )
    (folder / "barcodes.tsv").write_text("".join(f"{q}{c}{q}\n" for c in adata.obs_names))
    if compress:
        for name in ("matrix.mtx", "genes.tsv", "barcodes.tsv"):
            source = folder / name
            with gzip.open(folder / (name + ".gz"), "wb") as handle:
                handle.write(source.read_bytes())
            source.unlink()
        (folder / "genes.tsv.gz").rename(folder / "features.tsv.gz")


@pytest.mark.parametrize(
    "options",
    [{}, {"array": True}, {"compress": True}, {"cells_by_genes": True}, {"array": True, "cells_by_genes": True},
     {"quoted": True}, {"array": True, "compress": True}],
)  # fmt: skip
def test_read_10x_folder(tmp_path, options):
    adata = make_adata(n_cells=5)
    write_folder(tmp_path / "study", adata, **options)
    back = gra.read_10x_folder(tmp_path / "study")
    assert back.shape == adata.shape
    assert list(back.var_names) == SYMBOLS and list(back.obs_names) == list(adata.obs_names)
    assert (back.X != adata.X).nnz == 0 and sp.issparse(back.X)


def test_array_reader_works_in_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(anndata_io, "ARRAY_CHUNK_VALUES", 2 * len(SYMBOLS))  # two cells per chunk
    adata = make_adata(n_cells=5)
    write_folder(tmp_path / "study", adata, array=True)
    assert (gra.read_10x_folder(tmp_path / "study").X != adata.X).nnz == 0


def test_read_10x_folder_errors(tmp_path):
    adata = make_adata(n_cells=5)
    write_folder(tmp_path / "study", adata)
    with pytest.raises(ValueError, match="gene column 7 does not exist"):
        gra.read_10x_folder(tmp_path / "study", gene_column=7)
    (tmp_path / "study" / "barcodes.tsv").write_text("only_one\n")
    with pytest.raises(ValueError, match="genes and 1 barcodes"):
        gra.read_10x_folder(tmp_path / "study")
    (tmp_path / "study" / "matrix.mtx").unlink()
    with pytest.raises(FileNotFoundError, match="matrix.mtx"):
        gra.read_10x_folder(tmp_path / "study")


def test_read_input(tmp_path):
    adata = make_adata(n_cells=4)
    adata.write_h5ad(tmp_path / "in.h5ad")
    back, names = gra.read_input(tmp_path / "in.h5ad")
    assert names == SYMBOLS and back.n_obs == 4
    _, names = gra.read_input(tmp_path / "in.h5ad", gene_column="symbol")
    assert names == SYMBOLS
    with pytest.raises(ValueError, match="expected an h5ad file"):
        (tmp_path / "x.csv").write_text("a")
        gra.read_input(tmp_path / "x.csv")
    with pytest.raises(FileNotFoundError):
        gra.read_input(tmp_path / "missing.h5ad")


def test_gene_named_na_is_not_read_as_missing(tmp_path):
    path = tmp_path / "genes.tsv"
    path.write_text("NA\tx\nnan\tx\nA\tx\n")
    assert anndata_io.read_gene_list(path) == ["NA", "nan", "A"]
    assert anndata_io.read_gene_list(path, 2) == ["x", "x", "x"]
