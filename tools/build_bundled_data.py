"""Fill ``src/gene_release_align/data/`` from local files.

Usage:

    pixi run python tools/build_bundled_data.py \
        --gtf-dir ~/Library/Caches/pyensembl/GRCh38 \
        --dump-dir /path/to/ensembl_110_tables \
        --hgnc /path/to/hgnc_custom_download.txt --hgnc-date 2024-03

The GTFs are expected as ``<gtf-dir>/ensembl<r>/Homo_sapiens.GRCh38.<r>.gtf.gz`` (the pyensembl cache layout)
or ``<gtf-dir>/Homo_sapiens.GRCh38.<r>.gtf.gz``. The dump directory holds ``mapping_session.txt`` and
``stable_id_event.txt`` (optionally ``.gz``) of the newest release.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gene_release_align import build
from gene_release_align.download import GTF_URL, MYSQL_URL

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "gene_release_align" / "data"


def find(directory: Path, *names: str) -> Path:
    for name in names:
        candidate = directory / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"None of {names} in {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gtf-dir", type=Path, default=Path("~/Library/Caches/pyensembl/GRCh38").expanduser()
    )
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--hgnc-date", required=True, help="label of the HGNC file, e.g. 2024-03")
    parser.add_argument("--from-release", type=int, default=80)
    parser.add_argument("--release", type=int, default=110)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    gtfs, urls = {}, {}
    for release in range(args.from_release, args.release + 1):
        name = f"Homo_sapiens.GRCh38.{release}.gtf.gz"
        gtfs[release] = find(args.gtf_dir, f"ensembl{release}/{name}", name)
        urls[f"gtf_{release}"] = GTF_URL.format(release=release)
    for table in ("mapping_session", "stable_id_event"):
        urls[table] = MYSQL_URL.format(release=args.release, table=table)
    urls["hgnc"] = "https://www.genenames.org/download/custom/"

    for old in args.out.glob("*.tsv.gz"):
        old.unlink()
    build.build_tables(
        args.out,
        from_release=args.from_release,
        to_release=args.release,
        mapping_session=find(args.dump_dir, "mapping_session.txt", "mapping_session.txt.gz"),
        stable_id_event=find(args.dump_dir, "stable_id_event.txt", "stable_id_event.txt.gz"),
        gtfs=gtfs,
        hgnc=args.hgnc,
        hgnc_date=args.hgnc_date,
        source_urls=urls,
    )


if __name__ == "__main__":
    main()
