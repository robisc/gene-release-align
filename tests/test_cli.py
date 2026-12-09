"""Command line."""

import json

import anndata as ad
import pandas as pd
import pytest

from conftest import DROPPED, EXPECTED_WEIGHTS, SYMBOLS
from gene_release_align import __version__, download
from gene_release_align.cli import main
from test_anndata import make_adata, write_folder


@pytest.fixture
def genes_file(tmp_path):
    path = tmp_path / "genes.tsv"
    path.write_text("".join(f'"{name}"\t"{name}"\t"Gene Expression"\n' for name in SYMBOLS))
    return path


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0 and __version__ in capsys.readouterr().out


def test_detect(capsys, genes_file, data_dir):
    assert main(["detect", str(genes_file), "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "Release 90 matches 0.9565217391304348" in out
    assert "Best match is 90 with score 0.9565217391304348" in out
    assert "23 names, looked up as gene names" in out


def test_map(capsys, tmp_path, genes_file, data_dir):
    table, report = tmp_path / "map.tsv", tmp_path / "report.tsv"
    code = main(["map", str(genes_file), "-o", str(table), "--target-release", "93", "--data-dir", str(data_dir),
                 "--report", str(report)])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "Step 5 release walk 90 -> 91: 22 -> 20 genes (retired: 1, moved: 3, split: 1)" in out
    frame = pd.read_csv(table, sep="\t", keep_default_na=False)
    assert list(frame.columns) == ["input", "output", "weight", "rule", "step"]
    assert set(frame.loc[frame["output"] == "", "input"]) == DROPPED
    assert set(frame["output"]) - {""} == set(EXPECTED_WEIGHTS)
    steps = pd.read_csv(report, sep="\t")
    assert steps["genes_out"].iloc[-1] == len(EXPECTED_WEIGHTS)


def test_map_options(capsys, tmp_path, genes_file, data_dir):
    table = tmp_path / "map.tsv"
    code = main(["map", str(genes_file), "-o", str(table), "--target-release", "93", "--data-dir", str(data_dir),
                 "--source-release", "90", "--output", "ensembl", "--gene-column", "2"])  # fmt: skip
    assert code == 0
    assert "Source release: 90 (given)" in capsys.readouterr().out
    assert pd.read_csv(table, sep="\t", keep_default_na=False)["output"].str.startswith(("ENSG", "")).all()
    code = main(["map", str(genes_file), "-o", str(table), "--target-release", "93", "--data-dir", str(data_dir),
                 "--no-hgnc-filter"])  # fmt: skip
    assert code == 0 and "N" in set(pd.read_csv(table, sep="\t", keep_default_na=False)["output"])


@pytest.mark.parametrize("kind", ["h5ad", "folder"])
def test_align(capsys, tmp_path, data_dir, kind):
    adata = make_adata()
    if kind == "h5ad":
        source = tmp_path / "in.h5ad"
        adata.write_h5ad(source)
    else:
        source = tmp_path / "study"
        write_folder(source, adata, array=True)
    out, table = tmp_path / "out.h5ad", tmp_path / "map.tsv"
    code = main(["align", str(source), "-o", str(out), "--target-release", "93", "--data-dir", str(data_dir),
                 "--round", "--map", str(table)])  # fmt: skip
    assert code == 0
    text = capsys.readouterr().out
    assert "6 cells x 23 genes" in text and f"6 cells x {len(EXPECTED_WEIGHTS)} genes written" in text
    result = ad.read_h5ad(out)
    assert set(result.var_names) == set(EXPECTED_WEIGHTS) and list(result.obs_names) == list(adata.obs_names)
    assert result.uns["gene_release_align"]["parameters"]["round"]
    assert table.exists()


def test_errors_are_one_line(capsys, tmp_path, data_dir):
    path = tmp_path / "genes.tsv"
    path.write_text("A\nB\nA\n")
    assert (
        main(
            [
                "map",
                str(path),
                "-o",
                str(tmp_path / "m.tsv"),
                "--target-release",
                "93",
                "--data-dir",
                str(data_dir),
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert (
        captured.err.startswith("error: Duplicate gene names in the input: A")
        and "Traceback" not in captured.err
    )
    assert main(["map", str(path), "-o", str(tmp_path / "m.tsv"), "--target-release", "93", "--data-dir", str(data_dir),
                 "--duplicates", "sum"]) == 0  # fmt: skip
    assert main(["detect", str(tmp_path / "missing.tsv")]) == 2
    assert main(["info", "--data-dir", str(tmp_path / "nothing")]) == 2
    with pytest.raises(ValueError):
        main(["--traceback", "map", str(path), "-o", str(tmp_path / "m.tsv"), "--target-release", "93",
              "--data-dir", str(data_dir)])  # fmt: skip


def test_warnings_go_to_stderr(capsys, tmp_path, data_dir):
    path = tmp_path / "genes.tsv"
    path.write_text("ENSG00000000029_PAR_Y\nENSG00000000001\n")
    assert (
        main(
            [
                "map",
                str(path),
                "-o",
                str(tmp_path / "m.tsv"),
                "--target-release",
                "93",
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    assert "warning: 1 _PAR_Y column(s) have no partner" in capsys.readouterr().err


def test_info(capsys, data_dir):
    assert main(["info", "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "Ensembl releases: 90-93" in out and "Mapping sessions: 2: 90->91, 92->93" in out
    assert main(["info", "--json"]) == 0
    description = json.loads(capsys.readouterr().out)
    assert description["data_dir"] == "bundled" and description["releases"] == [80, 110]


def test_info_uses_the_environment_variable(capsys, monkeypatch, data_dir):
    monkeypatch.setenv("GENE_RELEASE_ALIGN_DATA", str(data_dir))
    assert main(["info"]) == 0
    assert "Ensembl releases: 90-93" in capsys.readouterr().out


class FakeFtp:
    """Serves the synthetic sources in place of the Ensembl FTP site."""

    def __init__(self, sources):
        self.files = {download.GTF_URL.format(release=r): p for r, p in sources["gtfs"].items()}
        for table in download.MAPPING_TABLES:
            self.files[download.MYSQL_URL.format(release=93, table=table)] = sources[table]
        self.requested = []

    def fetch(self, url, dest, **_):
        import gzip
        import shutil

        self.requested.append(url)
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = self.files[url]
        if source.suffix == ".gz":
            shutil.copy(source, dest)
        else:
            with gzip.open(dest, "wb") as handle:
                handle.write(source.read_bytes())
        return dest


def test_download_reproduces_the_tables(capsys, monkeypatch, tmp_path, sources, data_dir):
    ftp = FakeFtp(sources)
    monkeypatch.setattr(download, "fetch", ftp.fetch)
    target = tmp_path / "data"
    assert (
        main(["download", "--release", "93", "--from-release", "90", "--data-dir", str(target), "--keep-raw"])
        == 0
    )
    assert len(ftp.requested) == 6
    built = json.loads((target / "MANIFEST.json").read_text())
    original = json.loads((data_dir / "MANIFEST.json").read_text())
    for key in ("genes", "events"):
        assert built["files"][key] == original["files"][key]
    assert "hgnc" not in built["files"]
    assert built["sources"]["gtf_93"]["url"].endswith(
        "release-93/gtf/homo_sapiens/Homo_sapiens.GRCh38.93.gtf.gz"
    )
    assert len(list((target / "raw").iterdir())) == 6
    assert main(["info", "--data-dir", str(target)]) == 0
    assert "hgnc_2024-03.tsv.gz" in capsys.readouterr().out  # HGNC still comes from the bundled data


def test_download_events_only_and_cleanup(monkeypatch, tmp_path, sources):
    ftp = FakeFtp(sources)
    monkeypatch.setattr(download, "fetch", ftp.fetch)
    target = tmp_path / "data"
    assert (
        main(
            [
                "download",
                "--release",
                "93",
                "--from-release",
                "90",
                "--data-dir",
                str(target),
                "--events-only",
            ]
        )
        == 0
    )
    assert len(ftp.requested) == 2
    assert not (target / "raw").exists()
    assert set(json.loads((target / "MANIFEST.json").read_text())["files"]) == {"events"}
    assert main(["download", "--release", "90", "--from-release", "93", "--data-dir", str(target)]) == 2


def test_default_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert download.default_data_dir() == tmp_path / "gene-release-align"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert download.default_data_dir().parts[-2:] == (".cache", "gene-release-align")
