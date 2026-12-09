"""A small synthetic Ensembl history (releases 90-93) that exercises every rule of the method.

The reference tables are built from synthetic GTFs and dump files with ``gene_release_align.build``, the same
code that builds the bundled data.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from gene_release_align import build, load_reference


def gid(number: int) -> str:
    return f"ENSG{number:011d}"


# number: (name, biotype, contig)
R90 = {
    1: ("A", "protein_coding", "1"),
    2: ("B", "protein_coding", "1"),
    3: ("B", "protein_coding", "2"),
    4: ("C", "antisense", "1"),
    5: ("C", "antisense", "1"),
    6: ("C", "lncRNA", "1"),
    7: ("P", "processed_pseudogene", "1"),
    8: ("D", "protein_coding", "1"),
    9: ("D", "unprocessed_pseudogene", "1"),
    10: ("E", "protein_coding", "1"),
    11: ("F", "protein_coding", "1"),
    12: ("G", "protein_coding", "1"),
    13: ("H", "protein_coding", "1"),
    14: ("I", "protein_coding", "1"),
    15: ("J", "protein_coding", "1"),
    16: ("K", "lncRNA", "1"),
    17: ("L", "protein_coding", "1"),
    18: ("M", "protein_coding", "1"),
    19: ("N", "protein_coding", "1"),
    20: ("Q", "protein_coding", "1"),
    26: ("Q2", "protein_coding", "1"),
    27: ("OLD", "protein_coding", "1"),
    28: ("AS", "antisense_RNA", "1"),
    29: ("X", "protein_coding", "X"),
    30: ("S", "protein_coding", "1"),
    31: ("S", "antisense", "1"),
    33: ("PG1", "protein_coding", "1"),
}
R91 = {k: v for k, v in R90.items() if k not in (10, 11, 13, 14, 15, 27)}
R91.update(
    {21: ("F", "protein_coding", "1"), 24: ("I", "protein_coding", "1"), 25: ("J", "protein_coding", "1")}
)
R92 = dict(R91)
R92.update({18: ("M2", "protein_coding", "1"), 32: ("NEW", "protein_coding", "1")})
R93 = {k: v for k, v in R92.items() if k != 12}
R93.update(
    {
        22: ("G", "protein_coding", "1"),
        23: ("GB", "protein_coding", "1"),
        16: ("K", "processed_pseudogene", "1"),
        17: ("", "protein_coding", "1"),
        26: ("Q", "protein_coding", "1"),
    }
)
RELEASES = {90: R90, 91: R91, 92: R92, 93: R93}

NULL = "\\N"
MAPPING_SESSIONS = [
    # id, old_db, new_db, old_release, new_release, old_assembly, new_assembly, created
    (
        "1",
        "homo_sapiens_core_120",
        "homo_sapiens_core_3_26",
        "1.2",
        "3",
        "UCSC",
        "NCBI26",
        "2002-09-03 11:19:48",
    ),
    (
        "400",
        "homo_sapiens_core_89_38",
        "homo_sapiens_core_90_38",
        "89",
        "90",
        "GRCh38",
        "GRCh38",
        "2017-01-01 00:00:00",
    ),
    (
        "500",
        "homo_sapiens_core_90_38",
        "homo_sapiens_core_91_38",
        "90",
        "91",
        "GRCh38",
        "GRCh38",
        "2017-06-01 00:00:00",
    ),
    (
        "501",
        "homo_sapiens_core_92_38",
        "homo_sapiens_core_93_38",
        "92",
        "93",
        "GRCh38",
        "GRCh38",
        "2018-06-01 00:00:00",
    ),
]
STABLE_ID_EVENTS = [
    # old_stable_id, old_version, new_stable_id, new_version, mapping_session_id, type, score
    (gid(99), "1", NULL, "0", "400", "gene", "0"),  # outside the release range
    (gid(10), "1", NULL, "0", "500", "gene", "0"),  # retired
    (gid(11), "1", gid(21), "1", "500", "gene", "0.9"),  # moved
    (gid(13), "1", gid(1), "2", "500", "gene", "0.9"),  # merged into an existing gene
    (gid(14), "1", gid(1), "2", "500", "gene", "0.5"),  # split, one target exists
    (gid(14), "1", gid(24), "1", "500", "gene", "0.5"),
    (gid(15), "1", NULL, "0", "500", "gene", "0"),  # retired and mapped
    (gid(15), "1", gid(25), "1", "500", "gene", "0.7"),
    (gid(1), "1", gid(1), "2", "500", "gene", "1"),  # version bump
    (NULL, "0", gid(21), "1", "500", "gene", "0"),  # creation
    ("ENST00000000011", "1", "ENST00000000021", "1", "500", "transcript", "1"),
    (gid(12), "1", gid(22), "1", "501", "gene", "0.5"),  # split into two new genes
    (gid(12), "1", gid(23), "1", "501", "gene", "0.5"),
    (gid(2), "3", gid(2), "4", "501", "gene", "1"),
]
HGNC = [
    ("HGNC ID", "Status", "Approved symbol", "Approved name", "Locus group", "Locus type", "Ensembl gene ID"),
    *[
        (
            f"HGNC:{i}",
            "Approved",
            symbol,
            f"gene {symbol}",
            "protein-coding gene",
            "gene with protein product",
            "",
        )
        for i, symbol in enumerate(
            ["A", "B", "C", "D", "F", "G", "GB", "H", "I", "J", "M2", "Q", "X", "S", "NEW"], 1
        )
    ],
    ("HGNC:50", "Approved", "K", "gene K", "non-coding RNA", "RNA, long non-coding", gid(16)),
    ("HGNC:51", "Approved", "AS", "gene AS", "non-coding RNA", "RNA, long non-coding", gid(28)),
    ("HGNC:52", "Approved", "PG1", "gene PG1", "pseudogene", "pseudogene", gid(33)),
    ("HGNC:53", "Entry Withdrawn", "W", "withdrawn", "protein-coding gene", "gene with protein product", ""),
]

# input symbols of release 90 and what the method makes of them
SYMBOLS = ["A", "B", "C", "P", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "Q", "Q2", "OLD", "AS",
           "X", "S", "PG1", "ZZZ"]  # fmt: skip
EXPECTED_WEIGHTS = {
    "A": {"A": 1, "H": 1, "I": 0.5},
    "B": {"B": 1},
    "C": {"C": 1},
    "D": {"D": 1},
    "F": {"F": 1},
    "G": {"G": 0.5},
    "GB": {"G": 0.5},
    "I": {"I": 0.5},
    "J": {"J": 1},
    "M2": {"M": 1},
    "Q": {"Q": 1, "Q2": 1},
    "AS": {"AS": 1},
    "X": {"X": 1},
    "S": {"S": 1},
}
DROPPED = {"P", "E", "K", "L", "N", "OLD", "PG1", "ZZZ"}


def gtf_text(genes: dict) -> str:
    lines = ["#!genome-build GRCh38.p13", "#!genome-version GRCh38"]
    for number, (name, biotype, contig) in genes.items():
        name_attribute = f' gene_name "{name}";' if name else ""
        prefix = f'gene_id "{gid(number)}"; gene_version "1";'
        suffix = f'{name_attribute} gene_source "havana"; gene_biotype "{biotype}";'
        lines.append(f"{contig}\thavana\tgene\t100\t900\t.\t+\t.\t{prefix}{suffix}")
        lines.append(
            f'{contig}\thavana\ttranscript\t100\t900\t.\t+\t.\t{prefix} transcript_id "ENST{number:011d}";'
            f'{name_attribute} gene_source "havana"; gene_biotype "{biotype}"; transcript_name "gene-201";'
        )
    return "\n".join(lines) + "\n"


def write_sources(folder: Path) -> dict:
    """Write synthetic GTFs (gzip), dump files (plain) and an HGNC file; return their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    gtfs = {}
    for release, genes in RELEASES.items():
        gtfs[release] = folder / f"Homo_sapiens.GRCh38.{release}.gtf.gz"
        with gzip.open(gtfs[release], "wt") as handle:
            handle.write(gtf_text(genes))
    session = folder / "mapping_session.txt"
    session.write_text("".join("\t".join(row) + "\n" for row in MAPPING_SESSIONS))
    events = folder / "stable_id_event.txt"
    events.write_text("".join("\t".join(row) + "\n" for row in STABLE_ID_EVENTS))
    hgnc = folder / "hgnc.txt"
    hgnc.write_text("".join("\t".join(row) + "\n" for row in HGNC))
    return {"gtfs": gtfs, "mapping_session": session, "stable_id_event": events, "hgnc": hgnc}


@pytest.fixture(scope="session")
def sources(tmp_path_factory) -> dict:
    return write_sources(tmp_path_factory.mktemp("sources"))


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory, sources) -> Path:
    out = tmp_path_factory.mktemp("reference")
    build.build_tables(
        out,
        from_release=90,
        to_release=93,
        mapping_session=sources["mapping_session"],
        stable_id_event=sources["stable_id_event"],
        gtfs=sources["gtfs"],
        hgnc=sources["hgnc"],
        hgnc_date="test",
        log=lambda *_: None,
    )
    return out


@pytest.fixture(scope="session")
def ref(data_dir):
    return load_reference(data_dir)


@pytest.fixture(autouse=True)
def _no_data_env(monkeypatch):
    monkeypatch.delenv("GENE_RELEASE_ALIGN_DATA", raising=False)
