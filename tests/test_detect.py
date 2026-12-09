"""Step 2: release detection."""

import pytest

from conftest import SYMBOLS, gid
from gene_release_align import detect_release


def test_first_release_with_strictly_highest_score_wins(ref):
    match = detect_release(SYMBOLS, ref)
    assert match.kind == "symbol"
    assert match.release == 90
    assert match.hits[90] == 22 and match.n_names == 23
    assert match.score == 22 / 23
    assert list(match.scores) == [90, 91, 92, 93]  # no perfect match: every release is scored
    assert not match.perfect


def test_ties_go_to_the_earlier_release(ref):
    match = detect_release(["A", "B", "C"], ref)  # present in every release
    assert match.release == 90 and match.perfect


def test_stops_at_the_first_perfect_match(ref):
    match = detect_release(["A", "M2"], ref)  # M2 exists from release 92
    assert match.release == 92 and match.perfect
    assert list(match.scores) == [90, 91, 92]
    assert match.scores[90] == 0.5


def test_later_release_must_be_strictly_better(ref):
    match = detect_release(["A", "NEW", "ZZZ"], ref)
    assert match.release == 92 and match.score == 2 / 3
    assert match.scores[93] == match.scores[92]


def test_ensembl_ids_are_matched_as_ids(ref):
    match = detect_release([gid(1), gid(21)], ref)
    assert match.kind == "ensembl"
    assert match.release == 91 and match.perfect
    assert match.scores[90] == 0.5


def test_versions_and_par_copies_are_normalised_first(ref):
    names = [gid(1) + ".7", gid(29) + ".2", gid(29) + ".2_PAR_Y", gid(27) + ".1"]
    match = detect_release(names, ref)
    assert match.kind == "ensembl"
    assert match.n_names == 3  # the PAR copy is not a column of its own
    assert match.release == 90 and match.perfect


def test_one_symbol_makes_it_a_symbol_lookup(ref):
    match = detect_release([gid(1), "A"], ref)
    assert match.kind == "symbol" and match.scores[90] == 0.5


def test_no_release_found(ref):
    with pytest.raises(ValueError, match="No Ensembl release found"):
        detect_release(["A2M-AS1__chr12", "nope"], ref)


def test_names_must_be_strings(ref):
    with pytest.raises(TypeError, match="not a string"):
        detect_release(["A", float("nan")], ref)
    with pytest.raises(TypeError, match="single string"):
        detect_release("A", ref)
    with pytest.raises(ValueError, match="No gene names"):
        detect_release([], ref)


def test_lines_wording(ref):
    lines = detect_release(["A", "M2"], ref).lines()
    assert lines[0] == "Release 90 matches 0.5"
    assert lines[-1] == "Perfect match found, best match is 92 with score 1.0"
