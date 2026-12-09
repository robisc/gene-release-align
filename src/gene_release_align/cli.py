"""Command line: ``gene-release-align detect | map | align | info | download``."""

from __future__ import annotations

import argparse
import json
import sys
import warnings

from . import __version__


def _add_reference_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        metavar="DIR",
        help="reference data written by `download` instead of the bundled data "
        "(default: $GENE_RELEASE_ALIGN_DATA, else bundled)",
    )
    parser.add_argument(
        "--hgnc-file", metavar="FILE", help="HGNC custom download to use instead of the bundled HGNC table"
    )


def _add_map_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-release", type=int, metavar="N", help="Ensembl release of the input (default: detect)"
    )
    parser.add_argument(
        "--target-release", type=int, default=110, metavar="N", help="release to align to (default: 110)"
    )
    parser.add_argument(
        "--output",
        choices=("symbol", "ensembl"),
        default="symbol",
        help="output gene names (default: symbol)",
    )
    parser.add_argument(
        "--no-hgnc-filter", action="store_true", help="keep gene names that are not approved HGNC symbols"
    )
    parser.add_argument(
        "--duplicates",
        choices=("error", "sum"),
        default="error",
        help="duplicate input names: stop (default) or add up",
    )
    parser.add_argument("--report", metavar="FILE", help="write the per-step report as a tab-separated file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gene-release-align",
        description="Align the gene identifiers of count matrices to one Ensembl release "
        "(human, GRCh38; releases 80-110 with the bundled data).",
    )
    parser.add_argument("--version", action="version", version=f"gene-release-align {__version__}")
    parser.add_argument("--traceback", action="store_true", help="show the Python traceback on errors")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    detect = commands.add_parser("detect", help="detect the Ensembl release of a gene list")
    detect.add_argument("genes", help="tab-separated gene list without header, e.g. genes.tsv")
    detect.add_argument("--gene-column", metavar="N", help="column number of the gene names (default: 1)")
    _add_reference_options(detect)
    detect.set_defaults(run=_detect)

    map_ = commands.add_parser("map", help="write the gene map of a gene list as a table")
    map_.add_argument("genes", help="tab-separated gene list without header, e.g. genes.tsv")
    map_.add_argument("-o", "--out", required=True, metavar="FILE", help="output table (tab-separated)")
    map_.add_argument("--gene-column", metavar="N", help="column number of the gene names (default: 1)")
    _add_map_options(map_)
    _add_reference_options(map_)
    map_.set_defaults(run=_map)

    align = commands.add_parser(
        "align", help="align an h5ad file or a 10x-style folder and write an h5ad file"
    )
    align.add_argument(
        "input", help="h5ad file, or folder with matrix.mtx, genes.tsv/features.tsv and barcodes.tsv"
    )
    align.add_argument("-o", "--out", required=True, metavar="FILE", help="output h5ad file")
    align.add_argument(
        "--gene-column",
        metavar="COL",
        help="h5ad: column of var with the gene names (default: var_names); folder: column number of the gene file (default: 1)",
    )
    align.add_argument(
        "--layers", nargs="+", default=[], metavar="LAYER", help="layers to transform besides X"
    )
    align.add_argument("--round", action="store_true", help="round the result half to even")
    align.add_argument("--map", metavar="FILE", help="also write the gene map as a tab-separated file")
    align.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="h5ad compression (default: gzip)",
    )
    _add_map_options(align)
    _add_reference_options(align)
    align.set_defaults(run=_align)

    info = commands.add_parser("info", help="show the active reference data")
    info.add_argument("--json", action="store_true", help="print the full description as JSON")
    _add_reference_options(info)
    info.set_defaults(run=_info)

    download = commands.add_parser(
        "download", help="download the Ensembl mapping tables and GTFs and build reference data from them"
    )
    download.add_argument("--release", type=int, required=True, metavar="N", help="newest release to include")
    download.add_argument(
        "--from-release", type=int, default=80, metavar="N", help="oldest release (default: 80)"
    )
    download.add_argument(
        "--data-dir", metavar="DIR", help="where to write (default: ~/.cache/gene-release-align)"
    )
    download.add_argument("--keep-raw", action="store_true", help="keep the downloaded files in DIR/raw")
    download.add_argument(
        "--events-only", action="store_true", help="fetch only the two mapping tables, no GTFs"
    )
    download.set_defaults(run=_download)
    return parser


# --------------------------------------------------------------------------------------------------------


def _reference(args):
    from .reference import load_reference

    return load_reference(args.data_dir, args.hgnc_file)


def _build_map(args, names, reference):
    from .genemap import build_map

    gene_map = build_map(
        names,
        source_release=args.source_release,
        target_release=args.target_release,
        output=args.output,
        hgnc_filter=not args.no_hgnc_filter,
        duplicates=args.duplicates,
        reference=reference,
    )
    print("\n".join(gene_map.lines()))
    if args.report:
        gene_map.report().to_csv(args.report, sep="\t", index=False)
        print(f"Report written to {args.report}")
    return gene_map


def _detect(args) -> int:
    from .anndata_io import read_gene_list
    from .detect import detect_release

    match = detect_release(read_gene_list(args.genes, args.gene_column), _reference(args))
    print("\n".join(match.lines()))
    print(
        f"{match.n_names} names, looked up as {'gene names' if match.kind == 'symbol' else 'Ensembl gene IDs'}"
    )
    return 0


def _map(args) -> int:
    from .anndata_io import read_gene_list

    gene_map = _build_map(args, read_gene_list(args.genes, args.gene_column), _reference(args))
    gene_map.to_frame().to_csv(args.out, sep="\t", index=False)
    print(f"Map written to {args.out}")
    return 0


def _align(args) -> int:
    from .anndata_io import read_input

    reference = _reference(args)
    print(f"Reading {args.input}")
    adata, names = read_input(args.input, args.gene_column)
    print(f"{adata.n_obs} cells x {adata.n_vars} genes")
    gene_map = _build_map(args, names, reference)
    out = gene_map.apply_anndata(adata, layers=args.layers, round=args.round)
    if args.map:
        gene_map.to_frame().to_csv(args.map, sep="\t", index=False)
        print(f"Map written to {args.map}")
    out.write_h5ad(args.out, compression=None if args.compression == "none" else args.compression)
    print(f"{out.n_obs} cells x {out.n_vars} genes written to {args.out}")
    return 0


def _info(args) -> int:
    reference = _reference(args)
    description = reference.description
    if args.json:
        print(json.dumps(description, indent=2, sort_keys=True))
        return 0
    print(f"gene-release-align {__version__}")
    print(f"Reference data: {description['data_dir']}")
    print(f"Ensembl releases: {description['releases'][0]}-{description['releases'][1]} (human, GRCh38)")
    sessions = description["sessions"]
    print(f"Mapping sessions: {len(sessions)}: " + ", ".join(f"{old}->{new}" for old, new in sessions))
    print(f"HGNC table: {description.get('hgnc_date')}")
    if description.get("built"):
        print(f"Built: {description['built']}")
    for key, entry in description["files"].items():
        checksum = entry.get("sha256") or entry.get("sha256_source", "")
        print(
            f"  {key:<7}{entry['name']}  rows={entry['rows']}  sha256={checksum[:16]}  from {entry['from']}"
        )
    sources = description.get("sources", {})
    gtfs = [key for key in sources if key.startswith("gtf_")]
    for key in ("mapping_session", "stable_id_event", "hgnc"):
        if key in sources:
            print(f"  source {key}: {sources[key].get('url') or sources[key].get('file')}")
    if gtfs:
        print(
            f"  source GTFs: {len(gtfs)} files, e.g. {sources[gtfs[-1]].get('url') or sources[gtfs[-1]].get('file')}"
        )
    return 0


def _download(args) -> int:
    from functools import partial

    from .download import download

    log = partial(print, flush=True)  # progress stays visible when the output is redirected
    manifest = download(
        args.release,
        args.from_release,
        args.data_dir,
        keep_raw=args.keep_raw,
        events_only=args.events_only,
        log=log,
    )
    for key, entry in manifest["files"].items():
        print(f"  {key:<7}{entry['name']}  rows={entry['rows']}  sha256={entry['sha256'][:16]}")
    print("Use it with --data-dir or the environment variable GENE_RELEASE_ALIGN_DATA.")
    return 0


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    print(f"warning: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    warnings.showwarning = _show_warning
    try:
        return args.run(args)
    except (ValueError, TypeError, KeyError, OSError, ConnectionError) as error:
        if args.traceback:
            raise
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
