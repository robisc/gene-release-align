"""Build the compact reference tables from Ensembl GTFs, the Ensembl core-database dump and an HGNC download.

The same code builds the tables bundled in the wheel (``tools/build_bundled_data.py``) and the tables written by
``gene-release-align download``. Only the standard library is used.

Tables (tab-separated, gzip, with a header line):

``genes_<a>_<b>.tsv.gz``
    ``gene_id, gene_name, biotype, contig, first_release, last_release``. One row per run of consecutive
    releases in which a gene has the same name, biotype and contig. ``gene_name`` is empty for unnamed genes.
``stable_id_events_<a>_<b>.tsv.gz``
    ``old_id, new_id, old_release, new_release``. The gene rows of ``stable_id_event`` whose new ID differs
    from the old ID; ``new_id`` is empty when the old ID was retired without a successor in that row.
``hgnc_<date>.tsv.gz``
    ``Approved symbol, Status, Locus group, Ensembl gene ID`` (the column names of the HGNC custom download).
``MANIFEST.json``
    Sources, release range, mapping sessions, HGNC file date and checksums.
"""

from __future__ import annotations

import csv
import datetime as _dt
import gzip
import hashlib
import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

GENES_COLUMNS = ("gene_id", "gene_name", "biotype", "contig", "first_release", "last_release")
EVENTS_COLUMNS = ("old_id", "new_id", "old_release", "new_release")
HGNC_COLUMNS = ("Approved symbol", "Status", "Locus group", "Ensembl gene ID")
MANIFEST_NAME = "MANIFEST.json"
MANIFEST_FORMAT = 1
NULL = "\\N"  # null marker of the MySQL text dumps


def _open_binary(path: Path):
    """Open a plain or gzip-compressed file for reading bytes."""
    path = Path(path)
    with open(path, "rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _hashed_lines(path: Path, digest: hashlib._Hash) -> Iterator[bytes]:
    """Yield the lines of a (possibly gzipped) file and feed the uncompressed bytes to ``digest``."""
    with _open_binary(path) as handle:
        for line in handle:
            digest.update(line)
            yield line


# --------------------------------------------------------------------------------------------------------
# GTF


def _attribute(attributes: str, key: str) -> str | None:
    """Value of ``key "value";`` in a GTF attribute column, or None."""
    marker = key + ' "'
    start = 0
    while True:
        pos = attributes.find(marker, start)
        if pos < 0:
            return None
        if pos == 0 or attributes[pos - 1] in " ;":
            begin = pos + len(marker)
            return attributes[begin : attributes.index('"', begin)]
        start = pos + 1


def parse_gtf_genes(path: Path) -> tuple[dict[str, tuple[str, str, str]], str]:
    """Read the ``gene`` rows of an Ensembl GTF.

    Returns ``{gene_id: (gene_name, biotype, contig)}`` and the SHA-256 of the uncompressed file. A gene
    without a ``gene_name`` attribute gets the empty string.
    """
    digest = hashlib.sha256()
    genes: dict[str, tuple[str, str, str]] = {}
    for raw in _hashed_lines(path, digest):
        if b"\tgene\t" not in raw or raw.startswith(b"#"):
            continue
        fields = raw.decode("utf-8").rstrip("\n").split("\t")
        if len(fields) < 9 or fields[2] != "gene":
            continue
        attributes = fields[8]
        gene_id = _attribute(attributes, "gene_id")
        if gene_id is None:
            raise ValueError(f"{path}: gene row without gene_id: {raw[:200]!r}")
        if gene_id in genes:
            raise ValueError(f"{path}: gene {gene_id} is listed twice")
        name = _attribute(attributes, "gene_name") or ""
        biotype = _attribute(attributes, "gene_biotype") or ""
        genes[gene_id] = (name, biotype, fields[0])
    if not genes:
        raise ValueError(f"{path}: no gene rows found")
    return genes, digest.hexdigest()


def run_length_encode(per_release: dict[int, dict[str, tuple[str, str, str]]]) -> list[tuple]:
    """Collapse per-release gene tables into rows ``(gene_id, name, biotype, contig, first, last)``.

    A run ends when the attributes change or the gene is absent from the next release of the series.
    """
    releases = sorted(per_release)
    open_runs: dict[str, tuple[tuple[str, str, str], int]] = {}
    rows: list[tuple] = []
    previous = None
    for release in releases:
        current = per_release[release]
        contiguous = previous is not None and release == previous + 1
        for gene_id, (attrs, first) in list(open_runs.items()):
            if not contiguous or current.get(gene_id) != attrs:
                rows.append((gene_id, *attrs, first, previous))
                del open_runs[gene_id]
        for gene_id, attrs in current.items():
            if gene_id not in open_runs:
                open_runs[gene_id] = (attrs, release)
        previous = release
    for gene_id, (attrs, first) in open_runs.items():
        rows.append((gene_id, *attrs, first, previous))
    rows.sort(key=lambda row: (row[0], row[4]))
    return rows


# --------------------------------------------------------------------------------------------------------
# Ensembl core dump


def parse_mapping_sessions(path: Path, from_release: int, to_release: int) -> tuple[list[dict], str]:
    """Mapping sessions with integer releases inside ``[from_release, to_release]``, ordered by release."""
    digest = hashlib.sha256()
    sessions = []
    for raw in _hashed_lines(path, digest):
        fields = [f.strip() for f in raw.decode("utf-8").rstrip("\n").split("\t")]
        if len(fields) < 5:
            continue
        session_id, old_db, new_db, old_release, new_release = fields[:5]
        if not (old_release.isdigit() and new_release.isdigit()):
            continue
        old, new = int(old_release), int(new_release)
        if from_release <= old and new <= to_release and old < new:
            sessions.append(
                {"id": session_id, "old_release": old, "new_release": new, "old_db": old_db, "new_db": new_db}
            )
    sessions.sort(key=lambda s: (s["old_release"], s["new_release"]))
    pairs = [(s["old_release"], s["new_release"]) for s in sessions]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{path}: more than one mapping session for the same pair of releases")
    return sessions, digest.hexdigest()


def parse_gene_events(path: Path, sessions: Iterable[dict]) -> tuple[list[tuple], dict, str]:
    """Gene rows of ``stable_id_event`` for the given sessions with new ID != old ID.

    Returns the rows ``(old_id, new_id, old_release, new_release)`` (``new_id`` empty for a retirement),
    counts per kind of event over all gene rows of these sessions, and the SHA-256 of the uncompressed file.
    """
    by_id = {s["id"].encode(): (s["old_release"], s["new_release"]) for s in sessions}
    digest = hashlib.sha256()
    rows: set[tuple] = set()
    counts = {"gene_events": 0, "version_bumps": 0, "created": 0, "retirements": 0, "changes": 0}
    for raw in _hashed_lines(path, digest):
        fields = raw.rstrip(b"\n").split(b"\t")
        if len(fields) < 6 or fields[5].strip() != b"gene":
            continue
        releases = by_id.get(fields[4].strip())
        if releases is None:
            continue
        old, new = fields[0].strip().decode(), fields[2].strip().decode()
        counts["gene_events"] += 1
        if old == NULL:
            counts["created"] += 1
            continue
        if new == old:
            counts["version_bumps"] += 1
            continue
        if new == NULL:
            counts["retirements"] += 1
            new = ""
        else:
            counts["changes"] += 1
        rows.add((old, new, releases[0], releases[1]))
    ordered = sorted(rows, key=lambda row: (row[2], row[3], row[0], row[1]))
    return ordered, counts, digest.hexdigest()


# --------------------------------------------------------------------------------------------------------
# HGNC


def read_hgnc_rows(path: Path) -> tuple[list[tuple], str]:
    """Rows ``(symbol, status, locus group, Ensembl gene ID)`` of an HGNC custom download."""
    digest = hashlib.sha256()
    text = io.StringIO()
    for raw in _hashed_lines(path, digest):
        text.write(raw.decode("utf-8"))
    text.seek(0)
    reader = csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
    missing = [c for c in ("Approved symbol", "Locus group") if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(
            f"{path}: not an HGNC custom download, column(s) missing: {', '.join(missing)}. "
            f"Expected a tab-separated file with the columns {', '.join(HGNC_COLUMNS)}."
        )
    rows = [tuple((record.get(column) or "").strip() for column in HGNC_COLUMNS) for record in reader]
    return rows, digest.hexdigest()


# --------------------------------------------------------------------------------------------------------
# Writing


def write_table(path: Path, columns: Iterable[str], rows: Iterable[Iterable]) -> dict:
    """Write a gzipped TSV reproducibly (no timestamp in the gzip header). Returns name, rows and SHA-256
    of the uncompressed content."""
    buffer = io.StringIO()
    buffer.write("\t".join(columns) + "\n")
    n_rows = 0
    for row in rows:
        buffer.write("\t".join(str(value) for value in row) + "\n")
        n_rows += 1
    payload = buffer.getvalue().encode("utf-8")
    path = Path(path)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
        handle.write(payload)
    return {"name": path.name, "rows": n_rows, "sha256": hashlib.sha256(payload).hexdigest()}


def build_tables(
    out_dir: Path,
    *,
    from_release: int,
    to_release: int,
    mapping_session: Path,
    stable_id_event: Path,
    gtfs: dict[int, Path] | None = None,
    hgnc: Path | None = None,
    hgnc_date: str | None = None,
    source_urls: dict[str, str] | None = None,
    log=print,
) -> dict:
    """Build the reference tables in ``out_dir`` and return the manifest (also written as MANIFEST.json).

    ``gtfs`` maps release -> GTF path and must cover every release of the range; without it only the event
    table is built. ``hgnc`` is optional (an HGNC custom download); ``hgnc_date`` labels its file name.
    """
    from . import __version__

    if from_release > to_release:
        raise ValueError("from_release must not be greater than to_release")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_urls = source_urls or {}
    tag = f"{from_release}_{to_release}"
    manifest: dict = {
        "format": MANIFEST_FORMAT,
        "species": "homo_sapiens",
        "assembly": "GRCh38",
        "releases": [from_release, to_release],
        "built": _dt.date.today().isoformat(),
        "builder": f"gene-release-align {__version__}",
        "files": {},
        "sources": {},
    }

    def source(key: str, path: Path, sha256: str) -> None:
        entry = {"file": Path(path).name, "sha256_uncompressed": sha256}
        if key in source_urls:
            entry["url"] = source_urls[key]
        manifest["sources"][key] = entry

    sessions, sha = parse_mapping_sessions(mapping_session, from_release, to_release)
    source("mapping_session", mapping_session, sha)
    log(f"Mapping sessions in {from_release}-{to_release}: {len(sessions)}")
    events, counts, sha = parse_gene_events(stable_id_event, sessions)
    source("stable_id_event", stable_id_event, sha)
    manifest["sessions"] = [[s["old_release"], s["new_release"]] for s in sessions]
    manifest["event_counts"] = counts
    manifest["files"]["events"] = write_table(
        out_dir / f"stable_id_events_{tag}.tsv.gz", EVENTS_COLUMNS, events
    )
    log(f"Gene events kept (new ID differs from old ID): {len(events)}")

    if gtfs:
        missing = [r for r in range(from_release, to_release + 1) if r not in gtfs]
        if missing:
            raise ValueError(f"No GTF given for release(s) {missing}")
        per_release = {}
        genes_per_release = {}
        for release in range(from_release, to_release + 1):
            genes, sha = parse_gtf_genes(gtfs[release])
            source(f"gtf_{release}", gtfs[release], sha)
            per_release[release] = genes
            genes_per_release[str(release)] = len(genes)
            log(f"Release {release}: {len(genes)} genes")
        rows = run_length_encode(per_release)
        manifest["genes_per_release"] = genes_per_release
        manifest["files"]["genes"] = write_table(out_dir / f"genes_{tag}.tsv.gz", GENES_COLUMNS, rows)

    if hgnc is not None:
        rows, sha = read_hgnc_rows(hgnc)
        source("hgnc", hgnc, sha)
        label = hgnc_date or "custom"
        manifest["hgnc_date"] = label
        manifest["files"]["hgnc"] = write_table(out_dir / f"hgnc_{label}.tsv.gz", HGNC_COLUMNS, rows)

    with open(out_dir / MANIFEST_NAME, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest
