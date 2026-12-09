"""build.py: GTF and dump -> tables, offline on synthetic files."""

import gzip
import json

import pytest

from conftest import R90, gid, gtf_text
from gene_release_align import build


def test_parse_gtf_genes(sources):
    genes, sha = build.parse_gtf_genes(sources["gtfs"][93])
    assert len(sha) == 64
    assert genes[gid(1)] == ("A", "protein_coding", "1")
    assert genes[gid(17)] == ("", "protein_coding", "1")  # no gene_name attribute
    assert genes[gid(29)][2] == "X"
    assert gid(12) not in genes


def test_parse_gtf_plain_and_gzip_agree(tmp_path, sources):
    plain = tmp_path / "plain.gtf"
    plain.write_text(gtf_text(R90))
    assert build.parse_gtf_genes(plain) == build.parse_gtf_genes(sources["gtfs"][90])


def test_parse_gtf_rejects_duplicate_gene(tmp_path):
    path = tmp_path / "dup.gtf"
    path.write_text(gtf_text({1: ("A", "protein_coding", "1")}) * 2)
    with pytest.raises(ValueError, match="listed twice"):
        build.parse_gtf_genes(path)


def test_parse_gtf_without_genes(tmp_path):
    path = tmp_path / "empty.gtf"
    path.write_text("#!genome-build GRCh38\n")
    with pytest.raises(ValueError, match="no gene rows"):
        build.parse_gtf_genes(path)


def test_attribute_does_not_match_suffix():
    attributes = 'gene_id "G1"; transcript_gene_name "wrong"; gene_name "right";'
    assert build._attribute(attributes, "gene_name") == "right"
    assert build._attribute(attributes, "gene_biotype") is None


def test_run_length_encode():
    a, b = ("A", "protein_coding", "1"), ("A2", "protein_coding", "1")
    rows = build.run_length_encode({1: {"g": a, "h": a}, 2: {"g": a}, 3: {"g": b, "h": a}, 5: {"g": b}})
    assert rows == [
        ("g", *a, 1, 2),  # renamed in release 3
        ("g", *b, 3, 3),  # release 4 is missing from the series, so the run ends
        ("g", *b, 5, 5),
        ("h", *a, 1, 1),  # absent in release 2
        ("h", *a, 3, 3),
    ]


def test_mapping_sessions(sources):
    sessions, _ = build.parse_mapping_sessions(sources["mapping_session"], 90, 93)
    assert [(s["old_release"], s["new_release"]) for s in sessions] == [(90, 91), (92, 93)]
    sessions, _ = build.parse_mapping_sessions(sources["mapping_session"], 80, 93)
    assert [(s["old_release"], s["new_release"]) for s in sessions] == [(89, 90), (90, 91), (92, 93)]


def test_gene_events(sources):
    sessions, _ = build.parse_mapping_sessions(sources["mapping_session"], 90, 93)
    rows, counts, _ = build.parse_gene_events(sources["stable_id_event"], sessions)
    assert counts == {"gene_events": 12, "version_bumps": 2, "created": 1, "retirements": 2, "changes": 7}
    assert (gid(10), "", 90, 91) in rows
    assert (gid(15), "", 90, 91) in rows and (gid(15), gid(25), 90, 91) in rows
    assert (gid(12), gid(22), 92, 93) in rows
    assert not any(row[0] == gid(99) for row in rows)  # session outside the range
    assert not any(row[0].startswith("ENST") for row in rows)
    assert rows == sorted(rows, key=lambda r: (r[2], r[3], r[0], r[1]))


def test_build_tables_manifest(data_dir):
    manifest = json.loads((data_dir / "MANIFEST.json").read_text())
    assert manifest["releases"] == [90, 93]
    assert manifest["sessions"] == [[90, 91], [92, 93]]
    assert set(manifest["files"]) == {"genes", "events", "hgnc"}
    assert manifest["genes_per_release"]["90"] == len(R90)
    assert manifest["files"]["events"]["rows"] == 9
    with gzip.open(data_dir / manifest["files"]["genes"]["name"], "rt") as handle:
        assert handle.readline().rstrip("\n").split("\t") == list(build.GENES_COLUMNS)


def test_build_is_reproducible(tmp_path, sources, data_dir):
    again = build.build_tables(
        tmp_path / "again", from_release=90, to_release=93, mapping_session=sources["mapping_session"],
        stable_id_event=sources["stable_id_event"], gtfs=sources["gtfs"], hgnc=sources["hgnc"], hgnc_date="test",
        log=lambda *_: None,
    )  # fmt: skip
    first = json.loads((data_dir / "MANIFEST.json").read_text())
    assert again["files"] == first["files"]
    for entry in first["files"].values():  # byte-identical gzip files
        assert (tmp_path / "again" / entry["name"]).read_bytes() == (data_dir / entry["name"]).read_bytes()


def test_build_events_only(tmp_path, sources):
    manifest = build.build_tables(
        tmp_path, from_release=90, to_release=93, mapping_session=sources["mapping_session"],
        stable_id_event=sources["stable_id_event"], log=lambda *_: None,
    )  # fmt: skip
    assert set(manifest["files"]) == {"events"}


def test_build_needs_every_gtf(tmp_path, sources):
    gtfs = {r: p for r, p in sources["gtfs"].items() if r != 92}
    with pytest.raises(ValueError, match=r"No GTF given for release\(s\) \[92\]"):
        build.build_tables(
            tmp_path, from_release=90, to_release=93, mapping_session=sources["mapping_session"],
            stable_id_event=sources["stable_id_event"], gtfs=gtfs, log=lambda *_: None,
        )  # fmt: skip


def test_hgnc_needs_its_columns(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("symbol\tgroup\nA\tx\n")
    with pytest.raises(ValueError, match="not an HGNC custom download"):
        build.read_hgnc_rows(path)
