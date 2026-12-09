"""build_map and GeneMap on the synthetic history."""

import numpy as np
import pytest
import scipy.sparse as sp

from conftest import DROPPED, EXPECTED_WEIGHTS, SYMBOLS, gid
from gene_release_align import build_map


def as_weights(gene_map) -> dict:
    coo = gene_map.matrix.tocoo()
    out: dict = {}
    for i, j, w in zip(coo.row, coo.col, coo.data):
        out.setdefault(gene_map.output_names[j], {})[gene_map.input_names[i]] = float(w)
    return out


@pytest.fixture(scope="module")
def symbol_map(ref):
    return build_map(SYMBOLS, target_release=93, reference=ref)


def test_full_pipeline_weights(symbol_map):
    assert symbol_map.source_release == 90 and symbol_map.target_release == 93
    assert symbol_map.release_match.release == 90
    assert as_weights(symbol_map) == EXPECTED_WEIGHTS


def test_dropped_genes_and_fates(symbol_map):
    provenance = symbol_map.provenance.set_index("input")
    assert set(provenance.index[provenance["fate"] == "dropped"]) == DROPPED
    assert provenance.loc["A", "fate"] == "kept" and provenance.loc["A", "rule"] == "one_to_one"
    assert provenance.loc["G", "fate"] == "kept" and provenance.loc["G", "rule"] == "split"
    assert provenance.loc["G", "n_outputs"] == 2
    assert provenance.loc["E", "rule"] == "retired" and provenance.loc["E", "step"] == "5"
    assert provenance.loc["P", "rule"] == "symbol_only_antisense_or_pseudogene"
    assert provenance.loc["ZZZ", "rule"] == "symbol_not_found" and provenance.loc["ZZZ", "step"] == "3"
    assert provenance.loc["K", "rule"] == "pseudogene" and provenance.loc["K", "step"] == "6"
    assert provenance.loc["OLD", "rule"] == "not_in_release"
    assert provenance.loc["L", "rule"] == "no_gene_name" and provenance.loc["L", "step"] == "7"
    assert provenance.loc["N", "rule"] == "not_in_hgnc" and provenance.loc["N", "step"] == "8"
    assert provenance.loc["B", "rule"] == "symbol_split" and provenance.loc["B", "share_kept"] == 1.0


def test_apply_counts(symbol_map):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 50, size=(7, len(SYMBOLS))).astype(np.float32)
    Y = symbol_map.apply(sp.csr_matrix(X))
    assert sp.issparse(Y) and Y.format == "csr" and Y.dtype == np.float32
    assert Y.shape == (7, len(EXPECTED_WEIGHTS))
    column = {name: X[:, i].astype(np.float64) for i, name in enumerate(SYMBOLS)}
    dense = Y.toarray()
    for j, name in enumerate(symbol_map.output_names):
        expected = sum(weight * column[source] for source, weight in EXPECTED_WEIGHTS[name].items())
        np.testing.assert_allclose(dense[:, j], expected.astype(np.float32), rtol=0, atol=0)
    assert np.array_equal(symbol_map.apply(X).toarray(), dense)  # dense input, same result


def test_apply_checks_the_number_of_columns(symbol_map):
    with pytest.raises(ValueError, match="columns"):
        symbol_map.apply(np.zeros((2, 3)))


def test_apply_warns_on_non_integer_values(symbol_map):
    X = np.full((1, len(SYMBOLS)), 0.5)
    with pytest.warns(UserWarning, match="non-integer"):
        symbol_map.apply(X)


def test_round_option(symbol_map):
    X = np.zeros((1, len(SYMBOLS)))
    X[0, SYMBOLS.index("G")] = 3  # split into 1.5 and 1.5
    X[0, SYMBOLS.index("I")] = 5  # 2.5 to I and 2.5 to A
    exact = dict(zip(symbol_map.output_names, symbol_map.apply(X).toarray()[0]))
    rounded = dict(zip(symbol_map.output_names, symbol_map.apply(X, round=True).toarray()[0]))
    assert exact["G"] == 1.5 and exact["I"] == 2.5
    assert rounded["G"] == 2.0 and rounded["GB"] == 2.0 and rounded["I"] == 2.0 and rounded["A"] == 2.0


def test_output_ensembl(ref):
    gene_map = build_map(SYMBOLS, target_release=93, output="ensembl", reference=ref)
    weights = as_weights(gene_map)
    assert weights[gid(1)] == {"A": 1, "H": 1, "I": 0.5}
    assert weights[gid(2)] == {"B": 0.5} and weights[gid(3)] == {"B": 0.5}
    assert weights[gid(17)] == {"L": 1}  # unnamed genes are kept as Ensembl IDs
    assert weights[gid(19)] == {"N": 1}  # no HGNC filter for Ensembl output
    assert gid(16) not in weights  # pseudogene at the target release
    frame = gene_map.var_frame()
    assert frame.loc[gid(18), "gene_name"] == "M2" and frame.loc[gid(17), "gene_name"] == ""
    assert gene_map.parameters["hgnc_filter"] is False


def test_hgnc_filter_off(ref):
    gene_map = build_map(SYMBOLS, target_release=93, hgnc_filter=False, reference=ref)
    assert {"N", "PG1"} <= set(gene_map.output_names)
    assert "8 HGNC filter" not in gene_map.report()["step"].tolist()


def test_source_release_given(ref):
    gene_map = build_map(["A", "M2", "NEW"], source_release=92, target_release=93, reference=ref)
    assert gene_map.release_match is None and gene_map.source_release == 92
    assert gene_map.output_names == ["A", "M2", "NEW"]
    assert "Source release: 92 (given)" in gene_map.lines()


def test_target_before_source_is_refused(ref):
    with pytest.raises(ValueError, match="only walks forward"):
        build_map(["A", "M2"], source_release=92, target_release=91, reference=ref)


def test_release_outside_the_data_is_refused(ref):
    with pytest.raises(ValueError, match="target_release 110 is not in the active reference data"):
        build_map(["A"], reference=ref)
    with pytest.raises(ValueError, match="source_release 80"):
        build_map(["A"], source_release=80, target_release=93, reference=ref)


def test_bad_options(ref):
    with pytest.raises(ValueError, match="output must be"):
        build_map(["A"], target_release=93, output="hgnc", reference=ref)
    with pytest.raises(ValueError, match="duplicates must be"):
        build_map(["A"], target_release=93, duplicates="keep", reference=ref)


def test_duplicates(ref):
    with pytest.raises(ValueError, match="Duplicate gene names"):
        build_map(["A", "B", "A"], target_release=93, reference=ref)
    gene_map = build_map(["A", "B", "A"], target_release=93, duplicates="sum", reference=ref)
    assert as_weights(gene_map) == {"A": {"A": 1.0}, "B": {"B": 1.0}}
    np.testing.assert_array_equal(gene_map.apply(np.array([[1, 2, 4]])).toarray(), [[5, 2]])


def test_ensembl_input_with_versions_and_par(ref):
    names = [gid(1) + ".4", gid(29) + ".2", gid(11) + ".1", gid(29) + ".2_PAR_Y", gid(7) + ".1"]
    gene_map = build_map(names, target_release=93, reference=ref)
    assert gene_map.source_release == 90 and gene_map.release_match.kind == "ensembl"
    assert gene_map.output_names == ["A", "X", "F"]
    X = np.array([[4, 3, 2, 0, 9], [1, 2, 0, 3, 9], [0, 1, 0, 2, 9], [0, 6, 1, 1, 9]])
    Y = gene_map.apply(X).toarray()
    # PAR mean rounded half to even: (3+0)/2=1.5->2, (2+3)/2=2.5->2, (1+2)/2=1.5->2, (6+1)/2=3.5->4
    np.testing.assert_array_equal(Y[:, 1], [2, 2, 2, 4])
    np.testing.assert_array_equal(Y[:, 0], [4, 1, 0, 0])
    np.testing.assert_array_equal(Y[:, 2], [2, 0, 0, 1])
    frame = gene_map.to_frame()
    par_rows = frame[frame["output"] == "X"]
    assert par_rows["weight"].tolist() == [0.5, 0.5] and set(par_rows["rule"]) == {"par_mean"}


def test_par_rounding_follows_a_later_split(ref):
    """The rounded PAR mean is what gets split afterwards."""
    names = [gid(12), gid(12) + "_PAR_Y"]
    gene_map = build_map(names, source_release=92, target_release=93, hgnc_filter=False, reference=ref)
    assert gene_map.output_names == ["G", "GB"]
    np.testing.assert_array_equal(gene_map.apply(np.array([[3, 0], [2, 3]])).toarray(), [[1, 1], [1, 1]])


def test_par_without_partner(ref):
    with pytest.warns(UserWarning, match="no partner"):
        gene_map = build_map([gid(29) + "_PAR_Y", gid(1)], target_release=93, reference=ref)
    np.testing.assert_array_equal(gene_map.apply(np.array([[3, 5]])).toarray(), [[3, 5]])


def test_to_frame(symbol_map):
    frame = symbol_map.to_frame()
    assert list(frame.columns) == ["input", "output", "weight", "rule", "step"]
    assert frame["input"].drop_duplicates().tolist() == SYMBOLS  # input order, every input present
    dropped = frame[frame["output"] == ""]
    assert set(dropped["input"]) == DROPPED and (dropped["weight"] == 0).all()
    i_rows = frame[frame["input"] == "I"].set_index("output")
    assert i_rows["weight"].to_dict() == {"A": 0.5, "I": 0.5} and set(i_rows["rule"]) == {"split"}
    # the table alone reproduces the map
    totals = frame[frame["output"] != ""].groupby("output")["weight"].sum()
    assert totals["Q"] == 2.0 and totals["A"] == 2.5


def test_report(symbol_map):
    report = symbol_map.report()
    assert list(report.columns[:3]) == ["step", "genes_in", "genes_out"]
    steps = report.set_index("step")
    assert steps.index[0] == "1 normalise Ensembl IDs"
    assert steps.loc["3 gene names to Ensembl IDs (release 90)", ["genes_in", "genes_out"]].tolist() == [
        23,
        22,
    ]
    assert steps.loc["5 release walk 90 -> 91", ["retired", "moved", "split"]].tolist() == [1, 3, 1]
    assert "5 release walk 91 -> 92 (no mapping session)" in steps.index
    assert steps.loc["6 biotype filter (release 93)", ["not_in_release", "pseudogene"]].tolist() == [1, 1]
    assert steps.loc["8 HGNC filter", "not_in_hgnc"] == 2
    assert (report["genes_in"].iloc[1:].to_numpy() == report["genes_out"].iloc[:-1].to_numpy()).all()
    assert report["genes_out"].iloc[-1] == len(symbol_map.output_names)


def test_lines(symbol_map):
    text = "\n".join(symbol_map.lines())
    assert "Release 90 matches" in text and "Source release: 90 (detected)" in text
    assert "Step 5 release walk 92 -> 93: " in text and "dropped 8" in text


def test_var_frame(symbol_map):
    frame = symbol_map.var_frame()
    assert list(frame.index) == symbol_map.output_names
    assert frame.loc["A", "source_names"] == "A;H;I" and frame.loc["A", "n_sources"] == 3
    assert frame.loc["B", "ensembl_ids"] == f"{gid(2)};{gid(3)}"
    assert (
        frame.loc["Q", "ensembl_ids"] == f"{gid(20)};{gid(26)}" and frame.loc["Q", "source_names"] == "Q;Q2"
    )


def test_counts_are_conserved_for_kept_genes(symbol_map):
    """Every input gene is either dropped or passes all of its counts on (no split target is lost here)."""
    share = np.asarray(symbol_map.matrix.sum(axis=1)).ravel()
    assert set(np.round(share, 12)) == {0.0, 1.0}
