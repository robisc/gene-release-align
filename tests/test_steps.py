"""Steps 1 and 3-8, each on small gene sets of the synthetic history."""

import numpy as np
import pytest

from conftest import gid
from gene_release_align import steps


def weights(step) -> dict:
    """{output name: {input index: weight}} of a step."""
    coo = step.matrix.tocoo()
    out: dict = {}
    for i, j, w in zip(coo.row, coo.col, coo.data):
        out.setdefault(step.names[j], {})[int(i)] = float(w)
    return out


def rule(step, name) -> list[int]:
    return step.rules.get(name, np.empty(0, dtype=int)).tolist()


# -- step 1 ---------------------------------------------------------------------------------------------


def test_versions_are_stripped_from_ensembl_ids_only():
    step = steps.normalise([gid(1) + ".12", "RP11-34P13.7", gid(2)])
    assert step.names == [gid(1), "RP11-34P13.7", gid(2)]
    assert not step.rules


def test_par_pair_is_averaged_under_the_partner():
    step = steps.normalise([gid(29) + ".3_PAR_Y", gid(1) + ".1", gid(29) + ".3"])
    assert step.names == [gid(1), gid(29)]  # PAR column dropped, partner keeps its position
    assert weights(step)[gid(29)] == {0: 0.5, 2: 0.5}
    assert step.par_pairs == [(2, 0)] and step.par_columns == [1]
    assert sorted(rule(step, "par_mean")) == [0, 2]


def test_par_without_partner_is_kept_with_a_warning():
    with pytest.warns(UserWarning, match="no partner"):
        step = steps.normalise([gid(29) + ".3_PAR_Y", gid(1)])
    assert step.names == [gid(29), gid(1)]
    assert weights(step)[gid(29)] == {0: 1.0}
    assert rule(step, "par_without_partner") == [0] and not step.par_pairs


def test_par_suffix_on_a_symbol_is_left_alone():
    step = steps.normalise(["GENE_PAR_Y", "PARP1"])
    assert step.names == ["GENE_PAR_Y", "PARP1"] and not step.rules


def test_duplicate_names_raise_by_default():
    with pytest.raises(ValueError, match="Duplicate gene names in the input: A"):
        steps.normalise(["A", "B", "A"])


def test_duplicates_after_version_stripping_raise():
    with pytest.raises(ValueError, match="after removing the version suffix"):
        steps.normalise([gid(1) + ".1", gid(1) + ".2"])


def test_duplicates_can_be_summed():
    step = steps.normalise(["A", "B", "A", gid(1) + ".1", gid(1) + ".2"], duplicates="sum")
    assert step.names == ["A", "B", gid(1)]
    assert weights(step) == {"A": {0: 1.0, 2: 1.0}, "B": {1: 1.0}, gid(1): {3: 1.0, 4: 1.0}}
    assert rule(step, "duplicate_summed") == [0, 2, 3, 4]


def test_duplicates_with_par_copy_are_refused():
    with pytest.raises(ValueError, match="rounded PAR mean is not defined"):
        steps.normalise([gid(29), gid(29), gid(29) + "_PAR_Y"], duplicates="sum")


# -- step 3 ---------------------------------------------------------------------------------------------


def test_symbol_one_to_one_and_passthrough(ref):
    step = steps.symbols_to_ensembl(["A", gid(8), "N"], ref.genes(90))
    assert step.names == [gid(1), gid(8), gid(19)]
    assert not step.rules


def test_symbol_split_evenly(ref):
    step = steps.symbols_to_ensembl(["A", "B"], ref.genes(90))
    assert step.names == [gid(1), gid(2), gid(3)]
    assert weights(step) == {gid(1): {0: 1.0}, gid(2): {1: 0.5}, gid(3): {1: 0.5}}
    assert rule(step, "symbol_split") == [1]


def test_two_adjacent_antisense_hits_are_both_removed(ref):
    """C has two antisense genes followed by a lncRNA; only the lncRNA is a candidate."""
    step = steps.symbols_to_ensembl(["C"], ref.genes(90))
    assert weights(step) == {gid(6): {0: 1.0}}


def test_pseudogene_hits_are_removed_before_the_split(ref):
    """D is a protein-coding gene and a pseudogene; the gene keeps the full count."""
    step = steps.symbols_to_ensembl(["D"], ref.genes(90))
    assert weights(step) == {gid(8): {0: 1.0}}
    assert not step.rules


def test_symbol_with_only_pseudogene_hits_is_dropped(ref):
    step = steps.symbols_to_ensembl(["P", "A"], ref.genes(90))
    assert step.names == [gid(1)]
    assert rule(step, "symbol_only_antisense_or_pseudogene") == [0]


def test_unknown_symbol_is_dropped(ref):
    step = steps.symbols_to_ensembl(["ZZZ", "", "A"], ref.genes(90))
    assert step.names == [gid(1)]
    assert rule(step, "symbol_not_found") == [0, 1]


def test_antisense_rna_is_not_the_antisense_biotype(ref):
    step = steps.symbols_to_ensembl(["AS"], ref.genes(90))
    assert step.names == [gid(28)]


def test_symbol_reaching_an_existing_id_is_summed(ref):
    """n:1: a symbol and the Ensembl ID it maps to are both in the input."""
    step = steps.symbols_to_ensembl(["A", gid(1)], ref.genes(90))
    assert step.names == [gid(1)]
    assert weights(step) == {gid(1): {0: 1.0, 1: 1.0}}


def test_split_into_an_existing_column_gives_the_share(ref):
    """1:n where one target is already an input column: it receives its share, not the full count."""
    step = steps.symbols_to_ensembl([gid(2), "B"], ref.genes(90))
    assert weights(step) == {gid(2): {0: 1.0, 1: 0.5}, gid(3): {1: 0.5}}


def test_column_order(ref):
    step = steps.symbols_to_ensembl(["B", "A", "ZZZ", "D"], ref.genes(90))
    # renamed genes keep their position, split targets are appended
    assert step.names == [gid(1), gid(8), gid(2), gid(3)]


# -- steps 4 and 6 --------------------------------------------------------------------------------------


def test_biotype_filter(ref):
    names = [gid(1), gid(4), gid(7), gid(9), gid(28), gid(50)]
    step = steps.biotype_filter(names, ref.genes(90), 4)
    assert step.names == [gid(1), gid(28)]
    assert rule(step, "antisense") == [1]
    assert rule(step, "pseudogene") == [2, 3]
    assert rule(step, "not_in_release") == [5]
    assert step.label.startswith("4 ")


# -- step 5 ---------------------------------------------------------------------------------------------


def walk(ref, names, old=90, new=91):
    return steps.walk_session(names, ref.session_events(old, new), old, new)


def test_walk_unchanged(ref):
    step = walk(ref, [gid(1), gid(2)])
    assert step.names == [gid(1), gid(2)] and not step.rules
    assert (step.matrix != 0).sum() == 2


def test_walk_retirement(ref):
    step = walk(ref, [gid(1), gid(10)])
    assert step.names == [gid(1)]
    assert rule(step, "retired") == [1]


def test_walk_move_renames_in_place(ref):
    step = walk(ref, [gid(11), gid(2)])
    assert step.names == [gid(21), gid(2)]
    assert rule(step, "moved") == [0]


def test_walk_merge_into_existing_gene(ref):
    step = walk(ref, [gid(13), gid(1)])
    assert step.names == [gid(1)]
    assert weights(step) == {gid(1): {0: 1.0, 1: 1.0}}


def test_walk_split_with_one_existing_target(ref):
    step = walk(ref, [gid(14), gid(1)])
    assert step.names == [gid(1), gid(24)]
    assert weights(step) == {gid(1): {0: 0.5, 1: 1.0}, gid(24): {0: 0.5}}
    assert rule(step, "split") == [0]


def test_walk_split_into_new_genes(ref):
    step = walk(ref, [gid(12), gid(1)], 92, 93)
    assert step.names == [gid(1), gid(22), gid(23)]
    assert weights(step) == {gid(1): {1: 1.0}, gid(22): {0: 0.5}, gid(23): {0: 0.5}}


def test_walk_retired_and_mapped_moves_the_counts(ref):
    step = walk(ref, [gid(15)])
    assert weights(step) == {gid(25): {0: 1.0}}
    assert rule(step, "moved") == [0] and not rule(step, "retired")


def test_walk_without_session_passes_everything(ref):
    step = walk(ref, [gid(1), gid(12)], 91, 92)
    assert step.names == [gid(1), gid(12)]
    assert "no mapping session" in step.label and not step.rules


def test_walk_target_that_is_itself_retired_in_the_session():
    """Per session, not column by column: the new ID receives the counts even if the same ID was retired."""
    events = {"ENSG1": ("",), "ENSG2": ("ENSG1",)}
    step = steps.walk_session(["ENSG1", "ENSG2"], events, 1, 2)
    assert weights(step) == {"ENSG1": {1: 1.0}}


# -- steps 7 and 8 --------------------------------------------------------------------------------------


def test_gene_names_sum_ids_with_the_same_name(ref):
    step = steps.to_gene_names([gid(20), gid(1), gid(26)], ref.genes(93))
    assert step.names == ["Q", "A"]
    assert weights(step) == {"Q": {0: 1.0, 2: 1.0}, "A": {1: 1.0}}


def test_gene_names_drop_unnamed_and_unknown(ref):
    step = steps.to_gene_names([gid(17), gid(1), gid(12)], ref.genes(93))
    assert step.names == ["A"]
    assert rule(step, "no_gene_name") == [0] and rule(step, "not_in_release") == [2]


def test_hgnc_filter(ref):
    step = steps.hgnc_filter(["A", "N", "PG1", "K"], ref.hgnc_symbols())
    assert step.names == ["A", "K"]
    assert rule(step, "not_in_hgnc") == [1, 2]
