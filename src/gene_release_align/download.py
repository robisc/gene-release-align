"""Download the Ensembl mapping tables and GTFs and build the reference tables from them.

Only the standard library is used. Files come from the Ensembl FTP site over HTTPS:

* ``mapping_session.txt.gz`` and ``stable_id_event.txt.gz`` of the newest requested release (the dump of one
  release holds the whole stable-ID history), and
* the GTF of every release in the range (about 50 MB each).
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, build

GTF_URL = (
    "https://ftp.ensembl.org/pub/release-{release}/gtf/homo_sapiens/Homo_sapiens.GRCh38.{release}.gtf.gz"
)
MYSQL_URL = (
    "https://ftp.ensembl.org/pub/release-{release}/mysql/homo_sapiens_core_{release}_38/{table}.txt.gz"
)
MAPPING_TABLES = ("mapping_session", "stable_id_event")
CHUNK = 1 << 20


def default_data_dir() -> Path:
    """``$XDG_CACHE_HOME/gene-release-align`` or ``~/.cache/gene-release-align``."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "gene-release-align"


def fetch(url: str, dest: Path, *, retries: int = 4, timeout: float = 60.0, log=print) -> Path:
    """Stream ``url`` to ``dest``. Skipped if ``dest`` exists; retried on network errors and on a size
    that differs from the announced Content-Length."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"  present, skipped: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": f"gene-release-align/{__version__}"})
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as out:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, out, CHUNK)
            size = part.stat().st_size
            if expected is not None and size != int(expected):
                raise OSError(f"incomplete download: {size} of {expected} bytes")
            if size == 0:
                raise OSError("empty download")
            part.replace(dest)
            log(f"  downloaded {dest.name} ({size / 1e6:.1f} MB)")
            return dest
        except urllib.error.HTTPError as error:
            part.unlink(missing_ok=True)
            if error.code in (403, 404, 410):
                raise FileNotFoundError(
                    f"{url} is not available on the Ensembl FTP site ({error})"
                ) from error
            last_error = error
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            part.unlink(missing_ok=True)
            last_error = error
        if attempt < retries:
            wait = 5 * attempt
            log(f"  attempt {attempt} failed ({last_error}); retrying in {wait} s")
            time.sleep(wait)
    raise ConnectionError(f"Could not download {url} after {retries} attempts: {last_error}")


def download(
    release: int,
    from_release: int = 80,
    data_dir: Path | str | None = None,
    *,
    keep_raw: bool = False,
    events_only: bool = False,
    log=print,
) -> dict:
    """Download the sources for releases ``from_release``..``release`` and build the reference tables in
    ``data_dir`` (default :func:`default_data_dir`). Returns the manifest.

    With ``events_only`` only the two mapping tables are fetched and only the event table is built; gene
    names and biotypes are then taken from the bundled data. HGNC is never downloaded.
    """
    if from_release > release:
        raise ValueError("--from-release must not be greater than --release")
    data_dir = Path(data_dir).expanduser() if data_dir is not None else default_data_dir()
    raw_dir = data_dir / "raw"
    urls: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for table in MAPPING_TABLES:
        urls[table] = MYSQL_URL.format(release=release, table=table)
        paths[table] = raw_dir / f"homo_sapiens_core_{release}_38.{table}.txt.gz"
    gtfs: dict[int, Path] = {}
    if not events_only:
        for r in range(from_release, release + 1):
            urls[f"gtf_{r}"] = GTF_URL.format(release=r)
            gtfs[r] = raw_dir / f"Homo_sapiens.GRCh38.{r}.gtf.gz"
            paths[f"gtf_{r}"] = gtfs[r]

    log(f"Downloading {len(urls)} file(s) from the Ensembl FTP site into {raw_dir}")
    for key, url in urls.items():
        fetch(url, paths[key], log=log)

    previous = _previous_files(data_dir)
    manifest = build.build_tables(
        data_dir,
        from_release=from_release,
        to_release=release,
        mapping_session=paths["mapping_session"],
        stable_id_event=paths["stable_id_event"],
        gtfs=gtfs or None,
        source_urls=urls,
        log=log,
    )
    current = {entry["name"] for entry in manifest["files"].values()}
    for name in previous - current:
        (data_dir / name).unlink(missing_ok=True)
    if not keep_raw:
        for path in paths.values():
            path.unlink(missing_ok=True)
        try:
            raw_dir.rmdir()
        except OSError:
            pass
    log(f"Reference tables written to {data_dir}")
    return manifest


def _previous_files(data_dir: Path) -> set[str]:
    """Table files named by a manifest already present in ``data_dir``."""
    try:
        with open(data_dir / build.MANIFEST_NAME, encoding="utf-8") as handle:
            return {entry["name"] for entry in json.load(handle).get("files", {}).values()}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return set()
