"""Load the reference tables: the ones bundled in the package or a directory written by ``download``."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import build

ENV_DATA_DIR = "GENE_RELEASE_ALIGN_DATA"
HGNC_LOCUS_GROUPS = ("protein-coding gene", "non-coding RNA")


@dataclass(frozen=True)
class ReleaseGenes:
    """The genes of one Ensembl release."""

    release: int
    name: dict[str, str]  # gene ID -> gene name ("" if the gene has none)
    biotype: dict[str, str]  # gene ID -> raw biotype string of the GTF
    contig: dict[str, str]  # gene ID -> contig
    by_name: dict[str, tuple[str, ...]]  # gene name -> gene IDs, sorted

    def __len__(self) -> int:
        return len(self.name)


@dataclass
class Reference:
    """Gene tables per release, stable-ID events per mapping session and the HGNC table."""

    genes_table: pd.DataFrame
    events_table: pd.DataFrame
    hgnc_table: pd.DataFrame
    sessions: tuple[tuple[int, int], ...]
    description: dict
    _genes_cache: dict[int, ReleaseGenes] = field(default_factory=dict, repr=False)
    _events_cache: dict[tuple[int, int], dict[str, tuple[str, ...]]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        first = self.genes_table["first_release"].to_numpy()
        last = self.genes_table["last_release"].to_numpy()
        self._first, self._last = first, last
        self.releases: tuple[int, ...] = tuple(range(int(first.min()), int(last.max()) + 1))

    # -- genes ------------------------------------------------------------------------------------------
    def check_release(self, release: int, what: str = "release") -> int:
        if isinstance(release, bool) or int(release) != release:
            raise ValueError(f"{what} must be an integer Ensembl release, got {release!r}")
        release = int(release)
        if release not in self.releases:
            raise ValueError(
                f"{what} {release} is not in the active reference data "
                f"(releases {self.releases[0]}-{self.releases[-1]}). "
                "Use `gene-release-align download` and --data-dir for other releases."
            )
        return release

    def _mask(self, release: int) -> np.ndarray:
        return (self._first <= release) & (self._last >= release)

    def genes(self, release: int) -> ReleaseGenes:
        release = self.check_release(release)
        cached = self._genes_cache.get(release)
        if cached is None:
            rows = self.genes_table[self._mask(release)]
            ids = rows["gene_id"].tolist()
            names = rows["gene_name"].tolist()
            by_name: dict[str, list[str]] = {}
            for gene_id, name in zip(ids, names):
                by_name.setdefault(name, []).append(gene_id)
            cached = ReleaseGenes(
                release=release,
                name=dict(zip(ids, names)),
                biotype=dict(zip(ids, rows["biotype"].tolist())),
                contig=dict(zip(ids, rows["contig"].tolist())),
                by_name={name: tuple(sorted(members)) for name, members in by_name.items()},
            )
            self._genes_cache[release] = cached
        return cached

    def gene_ids(self, release: int) -> frozenset[str]:
        return frozenset(self.genes_table["gene_id"].to_numpy()[self._mask(release)])

    def gene_names(self, release: int) -> frozenset[str]:
        return frozenset(self.genes_table["gene_name"].to_numpy()[self._mask(release)])

    # -- events -----------------------------------------------------------------------------------------
    def session_events(self, old_release: int, new_release: int) -> dict[str, tuple[str, ...]] | None:
        """``{old ID: new IDs}`` of the mapping session ``old_release -> new_release`` ("" marks a
        retirement row), or None if Ensembl ran no mapping session between the two releases."""
        key = (int(old_release), int(new_release))
        if key not in self.sessions:
            return None
        cached = self._events_cache.get(key)
        if cached is None:
            table = self.events_table
            rows = table[(table["old_release"] == key[0]) & (table["new_release"] == key[1])]
            grouped: dict[str, list[str]] = {}
            for old, new in zip(rows["old_id"].tolist(), rows["new_id"].tolist()):
                grouped.setdefault(old, []).append(new)
            cached = {old: tuple(sorted(set(new))) for old, new in grouped.items()}
            self._events_cache[key] = cached
        return cached

    # -- HGNC -------------------------------------------------------------------------------------------
    def hgnc_symbols(self, locus_groups: tuple[str, ...] = HGNC_LOCUS_GROUPS) -> frozenset[str]:
        table = self.hgnc_table
        return frozenset(table.loc[table["Locus group"].isin(locus_groups), "Approved symbol"])


# --------------------------------------------------------------------------------------------------------


def _read_table(path, columns: tuple[str, ...], integer: tuple[str, ...] = ()) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False, compression="gzip")
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: column(s) missing: {missing}")
    for column in integer:
        table[column] = table[column].astype(np.int32)
    return table


def _bundled_dir():
    return resources.files("gene_release_align") / "data"


def _load_dir(directory) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Manifest and the tables it names in a data directory (bundled resource or filesystem path)."""
    manifest_path = directory / build.MANIFEST_NAME
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No {build.MANIFEST_NAME} in {directory}. A data directory is written by `gene-release-align download`."
        ) from None
    if manifest.get("format") != build.MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path}: unsupported manifest format {manifest.get('format')!r}")
    tables = {}
    files = manifest.get("files", {})
    if "genes" in files:
        with resources.as_file(directory / files["genes"]["name"]) as path:
            tables["genes"] = _read_table(path, build.GENES_COLUMNS, ("first_release", "last_release"))
    if "events" in files:
        with resources.as_file(directory / files["events"]["name"]) as path:
            tables["events"] = _read_table(path, build.EVENTS_COLUMNS, ("old_release", "new_release"))
    if "hgnc" in files:
        with resources.as_file(directory / files["hgnc"]["name"]) as path:
            tables["hgnc"] = _read_table(path, build.HGNC_COLUMNS)
    return manifest, tables


def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path | None:
    """The data directory to use: the argument, else ``$GENE_RELEASE_ALIGN_DATA``, else None (bundled)."""
    if data_dir is None:
        data_dir = os.environ.get(ENV_DATA_DIR) or None
    return Path(data_dir).expanduser().resolve() if data_dir is not None else None


def load_reference(
    data_dir: str | os.PathLike | None = None, hgnc_file: str | os.PathLike | None = None
) -> Reference:
    """Load the reference data.

    ``data_dir`` (or the environment variable ``GENE_RELEASE_ALIGN_DATA``) names a directory written by
    ``gene-release-align download``; without it the bundled tables are used. Tables missing from the
    directory (the gene table after ``download --events-only``, the HGNC table always) come from the bundled
    data. ``hgnc_file`` is an HGNC custom download that replaces the bundled HGNC table.
    """
    directory = resolve_data_dir(data_dir)
    hgnc = str(Path(hgnc_file).expanduser().resolve()) if hgnc_file is not None else None
    return _load_reference(str(directory) if directory is not None else None, hgnc)


@lru_cache(maxsize=4)
def _load_reference(directory: str | None, hgnc_file: str | None) -> Reference:
    bundled_manifest, bundled = _load_dir(_bundled_dir())
    description: dict = {"data_dir": directory or "bundled", "files": {}}

    def use(key: str, manifest: dict, origin: str) -> None:
        description["files"][key] = {**manifest["files"][key], "from": origin}

    tables = dict(bundled)
    for key in bundled:
        use(key, bundled_manifest, "bundled")
    events_manifest = bundled_manifest
    if directory is not None:
        manifest, own = _load_dir(Path(directory))
        for key, table in own.items():
            tables[key] = table
            use(key, manifest, directory)
        if "events" in own:
            events_manifest = manifest
        description["built"] = manifest.get("built")
        description["sources"] = manifest.get("sources", {})
    else:
        description["built"] = bundled_manifest.get("built")
        description["sources"] = bundled_manifest.get("sources", {})
    description["hgnc_date"] = bundled_manifest.get("hgnc_date")
    if hgnc_file is not None:
        rows, sha = build.read_hgnc_rows(Path(hgnc_file))
        tables["hgnc"] = pd.DataFrame(rows, columns=list(build.HGNC_COLUMNS))
        description["files"]["hgnc"] = {
            "name": Path(hgnc_file).name,
            "rows": len(rows),
            "sha256_source": sha,
            "from": str(Path(hgnc_file).parent),
        }
        description["hgnc_date"] = "user file"

    sessions = tuple(tuple(pair) for pair in events_manifest.get("sessions", []))
    reference = Reference(
        genes_table=tables["genes"],
        events_table=tables["events"],
        hgnc_table=tables["hgnc"],
        sessions=sessions,
        description=description,
    )
    description["releases"] = [reference.releases[0], reference.releases[-1]]
    description["sessions"] = [list(pair) for pair in sessions]
    return reference
