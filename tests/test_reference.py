"""reference.py: bundled data, data directories, environment variable, HGNC file."""

import pytest

from conftest import HGNC, gid
from gene_release_align import load_reference


def test_bundled_reference():
    ref = load_reference()
    assert ref.description["data_dir"] == "bundled"
    assert ref.releases == tuple(range(80, 111))
    assert len(ref.sessions) == 22
    assert ref.session_events(86, 87) is None  # no mapping session between these releases
    assert (109, 110) in ref.sessions
    assert len(ref.events_table) == 5477
    assert len(ref.genes(80)) == 65217 and len(ref.genes(110)) == 62754
    tp53 = ref.genes(110).by_name["TP53"]
    assert tp53 == ("ENSG00000141510",)
    assert ref.genes(110).biotype["ENSG00000141510"] == "protein_coding"
    assert "TP53" in ref.hgnc_symbols()


def test_bundled_alternative_contig_copies():
    """Releases 80 and 81 list genes on alternative contigs under the same name (known issue 1)."""
    ref = load_reference()
    assert len(ref.genes(81).by_name["HLA-A"]) == 8
    assert len(ref.genes(82).by_name["HLA-A"]) == 1


def test_bundled_unnamed_genes_start_at_104():
    ref = load_reference()
    unnamed = {release: len(ref.genes(release).by_name.get("", ())) for release in (103, 104, 110)}
    assert unnamed[103] == 0 and unnamed[104] > 0 and unnamed[110] > 0


def test_data_dir(ref, data_dir):
    assert ref.description["data_dir"] == str(data_dir.resolve())
    assert ref.releases == (90, 91, 92, 93)
    assert ref.sessions == ((90, 91), (92, 93))
    assert ref.genes(90).by_name["B"] == (gid(2), gid(3))
    assert ref.genes(93).name[gid(17)] == ""
    assert ref.genes(92).name[gid(18)] == "M2" and ref.genes(91).name[gid(18)] == "M"
    assert ref.session_events(90, 91)[gid(15)] == ("", gid(25))
    assert ref.session_events(91, 92) is None
    assert ref.description["files"]["hgnc"]["from"] == str(data_dir.resolve())


def test_environment_variable(monkeypatch, data_dir):
    monkeypatch.setenv("GENE_RELEASE_ALIGN_DATA", str(data_dir))
    assert load_reference().releases == (90, 91, 92, 93)
    assert load_reference(None).description["data_dir"] == str(data_dir.resolve())


def test_hgnc_symbols_ignore_status_and_respect_locus_group(ref):
    symbols = ref.hgnc_symbols()
    assert {"A", "K", "AS"} <= symbols
    assert "PG1" not in symbols  # locus group pseudogene
    assert "W" in symbols  # a withdrawn entry passes: the filter ignores Status (known issue 4)


def test_hgnc_file_replaces_table(tmp_path):
    path = tmp_path / "hgnc.txt"
    rows = [HGNC[0], ("HGNC:1", "Approved", "ONLYME", "x", "protein-coding gene", "x", "")]
    path.write_text("".join("\t".join(row) + "\n" for row in rows))
    ref = load_reference(hgnc_file=path)
    assert ref.hgnc_symbols() == frozenset({"ONLYME"})
    assert ref.description["hgnc_date"] == "user file"
    assert ref.releases[0] == 80  # Ensembl tables still bundled


def test_events_only_directory_uses_bundled_genes(tmp_path, sources):
    from gene_release_align import build

    build.build_tables(
        tmp_path, from_release=90, to_release=93, mapping_session=sources["mapping_session"],
        stable_id_event=sources["stable_id_event"], log=lambda *_: None,
    )  # fmt: skip
    ref = load_reference(tmp_path)
    assert ref.releases[0] == 80 and ref.sessions == ((90, 91), (92, 93))
    assert ref.description["files"]["genes"]["from"] == "bundled"


def test_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="MANIFEST.json"):
        load_reference(tmp_path)


def test_check_release(ref):
    assert ref.check_release(91) == 91
    with pytest.raises(ValueError, match="not in the active reference data"):
        ref.check_release(110, "target_release")
    with pytest.raises(ValueError, match="integer"):
        ref.check_release(90.5)
