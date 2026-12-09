"""``build_map``: gene names -> :class:`GeneMap`, the composed linear map of all steps with its provenance."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import __version__, steps
from .detect import ReleaseMatch, match_releases
from .reference import Reference, load_reference

OUTPUTS = ("symbol", "ensembl")
UNS_KEY = "gene_release_align"


@dataclass
class GeneMap:
    """The alignment of one list of gene names.

    ``matrix`` has one row per input gene and one column per output gene; its entries are the share of an
    input gene's counts that reaches an output gene (1, or 1/n after even splits, 0.5 for the two columns of
    a PAR pair). ``apply`` transforms a count matrix with it.
    """

    input_names: list[str]
    output_names: list[str]
    matrix: sp.csr_matrix
    source_release: int
    target_release: int
    output: str
    release_match: ReleaseMatch | None
    parameters: dict
    reference: dict
    _steps: list[dict] = field(repr=False, default_factory=list)
    _history: list[list[tuple[str, str]]] = field(repr=False, default_factory=list)
    _par_pairs: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 2), dtype=np.int64))
    _par_matrix: sp.csr_matrix | None = field(repr=False, default=None)
    _ensembl_names: list[str] = field(repr=False, default_factory=list)
    _ensembl_to_output: sp.csr_matrix | None = field(repr=False, default=None)
    _target_gene_names: list[str] = field(repr=False, default_factory=list)  # output="ensembl" only

    def __repr__(self) -> str:
        return (
            f"GeneMap({len(self.input_names)} input genes -> {len(self.output_names)} output genes, "
            f"release {self.source_release} -> {self.target_release}, output={self.output!r})"
        )

    # -- applying ---------------------------------------------------------------------------------------
    def apply(self, X, round: bool = False) -> sp.csr_matrix:
        """Transform a count matrix (cells x input genes) to cells x output genes.

        Computed in float64 and returned as a float32 CSR matrix. The mean of a ``_PAR_Y`` column and its
        partner is rounded half to even before the linear map, as in step 1 of the method. ``round`` rounds
        the result half to even.
        """
        if sp.issparse(X):
            X = sp.csr_matrix(X)
        else:
            X = sp.csr_matrix(np.atleast_2d(np.asarray(X)))
        if X.shape[1] != len(self.input_names):
            raise ValueError(
                f"The matrix has {X.shape[1]} columns but the map was built for {len(self.input_names)} genes"
            )
        X = X.astype(np.float64)
        if X.nnz and not np.all(np.isfinite(X.data)):
            warnings.warn("The matrix holds non-finite values (inf or NaN).", stacklevel=2)
        elif X.nnz and np.any(np.mod(X.data, 1) != 0):
            warnings.warn(
                "The matrix holds non-integer values; the method is defined for raw counts.", stacklevel=2
            )
        Y = X @ self.matrix
        if len(self._par_pairs):
            columns = X.tocsc()
            total = (columns[:, self._par_pairs[:, 0]] + columns[:, self._par_pairs[:, 1]]).tocsr()
            total.data = np.rint(total.data / 2) - total.data / 2  # rounded mean minus exact mean
            total.eliminate_zeros()
            Y = Y + total @ self._par_matrix
        Y = sp.csr_matrix(Y)
        if Y.nnz and np.abs(Y.data).max() > np.finfo(np.float32).max:
            warnings.warn("Values beyond the float32 range become infinite in the result.", stacklevel=2)
        with np.errstate(over="ignore"):
            Y = Y.astype(np.float32)
        if round:
            Y.data = np.rint(Y.data)
        Y.eliminate_zeros()
        Y.sort_indices()
        return Y

    def apply_anndata(self, adata, layers: Iterable[str] | None = None, round: bool = False):
        """Return a new AnnData with the genes aligned.

        ``X`` and the layers named in ``layers`` are transformed. ``obs``, ``obsm``, ``obsp`` and ``uns``
        are kept; ``var`` is rebuilt (Ensembl IDs or gene name, source names, number of sources);
        ``varm``, ``varp``, ``raw`` and the other layers are dropped with a warning. The package version,
        the reference data and the parameters are recorded in ``uns["gene_release_align"]``.
        """
        import anndata as ad

        if getattr(adata, "isbacked", False):
            raise ValueError("Backed AnnData objects are not supported; load the file into memory.")
        if adata.n_vars != len(self.input_names):
            raise ValueError(
                f"The AnnData has {adata.n_vars} genes but the map was built for {len(self.input_names)}"
            )
        layers = [layers] if isinstance(layers, str) else list(layers or [])
        present = [name for name in adata.layers.keys() if name is not None]  # newer anndata lists X as None
        missing = [name for name in layers if name not in present]
        if missing:
            raise KeyError(f"Layer(s) not in the AnnData: {missing}; present: {present}")
        if adata.X is None and not layers:
            raise ValueError("The AnnData has no X; name the layer(s) to transform with `layers`.")
        dropped = [f"layers[{name!r}]" for name in present if name not in layers]
        dropped += [f"varm[{name!r}]" for name in adata.varm] + [f"varp[{name!r}]" for name in adata.varp]
        if adata.raw is not None:
            dropped.append("raw")
        if dropped:
            warnings.warn("Dropped because the gene axis changes: " + ", ".join(dropped), stacklevel=2)

        uns = dict(adata.uns)
        uns[UNS_KEY] = self._record(round=round, layers=layers)
        out = ad.AnnData(
            X=self.apply(adata.X, round=round) if adata.X is not None else None,
            obs=adata.obs.copy(),
            var=self.var_frame(),
            uns=uns,
            obsm={key: value.copy() for key, value in adata.obsm.items()},
            obsp={key: value.copy() for key, value in adata.obsp.items()},
            layers={name: self.apply(adata.layers[name], round=round) for name in layers},
        )
        return out

    def _record(self, **extra) -> dict:
        match = self.release_match
        parameters = {key: ("" if value is None else value) for key, value in self.parameters.items()}
        parameters.update(extra)
        parameters["layers"] = ";".join(parameters.get("layers", []))
        return {
            "version": __version__,
            "source_release": self.source_release,
            "target_release": self.target_release,
            "release_detected": match is not None,
            "release_score": float(match.score) if match is not None else float("nan"),
            "n_input_genes": len(self.input_names),
            "n_output_genes": len(self.output_names),
            "parameters": parameters,
            "reference": json.dumps(self.reference, sort_keys=True),
        }

    # -- tables -----------------------------------------------------------------------------------------
    def var_frame(self) -> pd.DataFrame:
        """One row per output gene: Ensembl ID(s) or gene name, source names and number of sources."""
        by_output = self.matrix.tocsc()
        sources, counts = [], []
        for j in range(by_output.shape[1]):
            members = np.sort(by_output.indices[by_output.indptr[j] : by_output.indptr[j + 1]])
            sources.append(";".join(self.input_names[i] for i in members))
            counts.append(len(members))
        frame = pd.DataFrame(index=pd.Index(self.output_names, name=None))
        if self.output == "symbol":
            link = self._ensembl_to_output.tocsc()
            frame["ensembl_ids"] = [
                ";".join(
                    self._ensembl_names[i] for i in np.sort(link.indices[link.indptr[j] : link.indptr[j + 1]])
                )
                for j in range(link.shape[1])
            ]
        else:
            frame["gene_name"] = self._target_gene_names
        frame["source_names"] = sources
        frame["n_sources"] = np.asarray(counts, dtype=np.int64)
        return frame

    @property
    def provenance(self) -> pd.DataFrame:
        """One row per input gene: fate (kept, partial, dropped), share kept, outputs, rules and steps."""
        kept = np.asarray(self.matrix.sum(axis=1)).ravel()
        n_outputs = np.diff(self.matrix.indptr)
        fate = np.where(n_outputs == 0, "dropped", np.where(np.isclose(kept, 1.0), "kept", "partial"))
        rule, step = self._history_columns()
        return pd.DataFrame(
            {
                "input": self.input_names,
                "fate": fate,
                "share_kept": kept,
                "n_outputs": n_outputs,
                "rule": rule,
                "step": step,
            }
        )

    def _history_columns(self) -> tuple[list[str], list[str]]:
        rule = [";".join(r for _, r in events) if events else "one_to_one" for events in self._history]
        step = [";".join(s.split(" ", 1)[0] for s, _ in events) for events in self._history]
        return rule, step

    def to_frame(self) -> pd.DataFrame:
        """The map as a table: ``input, output, weight, rule, step``.

        One row per pair of input and output gene with a non-zero weight, and one row with an empty output
        and weight 0 per dropped input gene. ``rule`` lists what happened to the input gene (``one_to_one``
        if nothing did) and ``step`` the step numbers, both joined by ``;``. The counts of an output gene
        are the weighted sum of its input genes (the two columns of a PAR pair have weight 0.5; the method
        rounds their mean half to even).
        """
        coo = self.matrix.tocoo()
        dropped = np.flatnonzero(np.diff(self.matrix.indptr) == 0)
        rows = np.concatenate([coo.row, dropped])
        outputs = np.asarray(self.output_names + [""], dtype=object)
        cols = np.concatenate([coo.col, np.full(len(dropped), len(self.output_names))])
        weights = np.concatenate([coo.data, np.zeros(len(dropped))])
        order = np.lexsort((cols, rows))
        rows, cols, weights = rows[order], cols[order], weights[order]
        rule, step = self._history_columns()
        return pd.DataFrame(
            {
                "input": np.asarray(self.input_names, dtype=object)[rows],
                "output": outputs[cols],
                "weight": weights,
                "rule": np.asarray(rule, dtype=object)[rows],
                "step": np.asarray(step, dtype=object)[rows],
            }
        )

    def report(self) -> pd.DataFrame:
        """One row per step: genes before and after, and the number of genes each rule applied to."""
        rules: list[str] = []
        for record in self._steps:
            rules.extend(rule for rule in record["rules"] if rule not in rules)
        rows = []
        for record in self._steps:
            row = {"step": record["label"], "genes_in": record["genes_in"], "genes_out": record["genes_out"]}
            row.update({rule: record["rules"].get(rule, 0) for rule in rules})
            rows.append(row)
        return pd.DataFrame(rows, columns=["step", "genes_in", "genes_out", *rules])

    def lines(self) -> list[str]:
        """A text summary: release scores and the number of genes after each step."""
        out = []
        if self.release_match is not None:
            out.extend(self.release_match.lines())
            out.append(f"Source release: {self.source_release} (detected)")
        else:
            out.append(f"Source release: {self.source_release} (given)")
        out.append(f"Target release: {self.target_release}")
        for record in self._steps:
            detail = ", ".join(f"{rule}: {count}" for rule, count in record["rules"].items())
            out.append(
                f"Step {record['label']}: {record['genes_in']} -> {record['genes_out']} genes"
                + (f" ({detail})" if detail else "")
            )
        fate = self.provenance["fate"].value_counts()
        out.append(
            f"Input genes: {len(self.input_names)} (kept {fate.get('kept', 0)}, partial {fate.get('partial', 0)}, "
            f"dropped {fate.get('dropped', 0)}); output genes: {len(self.output_names)}"
        )
        return out


def build_map(
    names: Iterable[str],
    source_release: int | None = None,
    target_release: int = 110,
    output: str = "symbol",
    hgnc_filter: bool = True,
    duplicates: str = "error",
    reference: Reference | None = None,
) -> GeneMap:
    """Build the map from the gene names of a count matrix to the target Ensembl release.

    Parameters
    ----------
    names
        Gene names in the order of the matrix columns: HGNC symbols, or Ensembl gene IDs with or without
        version suffix and ``_PAR_Y`` duplicates.
    source_release
        Ensembl release of the names. Detected if None.
    target_release
        Release to align to (default 110).
    output
        ``"symbol"`` (gene names of the target release) or ``"ensembl"`` (Ensembl gene IDs).
    hgnc_filter
        For ``output="symbol"``: keep only approved HGNC symbols of the locus groups *protein-coding gene*
        and *non-coding RNA*. Ignored for ``output="ensembl"``.
    duplicates
        ``"error"`` (default) raises if two columns have the same name; ``"sum"`` adds them up.
    reference
        Reference data from :func:`gene_release_align.load_reference`; the bundled data by default.
    """
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}, got {output!r}")
    if duplicates not in ("error", "sum"):
        raise ValueError(f"duplicates must be 'error' or 'sum', got {duplicates!r}")
    reference = reference or load_reference()
    names = steps.check_names(names)
    target = reference.check_release(target_release, "target_release")

    first = steps.normalise(names, duplicates)
    if source_release is None:
        match = match_releases(first.names, reference)
        source = match.release
    else:
        match = None
        source = reference.check_release(source_release, "source_release")
    if source > target:
        raise ValueError(
            f"The source release ({source}) is newer than the target release ({target}); "
            "the method only walks forward."
        )

    chain = [first]
    source_genes = reference.genes(source)
    chain.append(steps.symbols_to_ensembl(chain[-1].names, source_genes))
    chain.append(steps.biotype_filter(chain[-1].names, source_genes, 4))
    for release in range(source, target):
        events = reference.session_events(release, release + 1)
        chain.append(steps.walk_session(chain[-1].names, events, release, release + 1))
    target_genes = reference.genes(target)
    chain.append(steps.biotype_filter(chain[-1].names, target_genes, 6))
    n_ensembl_steps = len(chain)
    if output == "symbol":
        chain.append(steps.to_gene_names(chain[-1].names, target_genes))
        if hgnc_filter:
            chain.append(steps.hgnc_filter(chain[-1].names, reference.hgnc_symbols()))

    # compose, and record for every input gene the rules that applied to it or to a gene it was mapped to
    history: list[list[tuple[str, str]]] = [[] for _ in names]
    records = []
    matrix = None
    after_first = None  # product of the steps after step 1: normalised genes x current genes
    ensembl_names: list[str] = []
    ensembl_to_output = None
    for number, step in enumerate(chain):
        if step.rules:
            if matrix is None:
                for rule, members in step.rules.items():
                    for i in members:
                        history[i].append((step.label, rule))
            else:
                by_gene = matrix.tocsc()
                for rule, members in step.rules.items():
                    for c in members:
                        for i in by_gene.indices[by_gene.indptr[c] : by_gene.indptr[c + 1]]:
                            history[i].append((step.label, rule))
        records.append(
            {
                "label": step.label,
                "genes_in": step.n_in,
                "genes_out": len(step.names),
                "rules": {rule: int(len(members)) for rule, members in step.rules.items()},
            }
        )
        if matrix is None:
            matrix = step.matrix
        else:
            matrix = (matrix @ step.matrix).tocsr()
            after_first = step.matrix if after_first is None else (after_first @ step.matrix).tocsr()
        if number + 1 == n_ensembl_steps:
            ensembl_names = step.names
        elif number + 1 > n_ensembl_steps:
            ensembl_to_output = (
                step.matrix if ensembl_to_output is None else (ensembl_to_output @ step.matrix).tocsr()
            )
    matrix.eliminate_zeros()
    matrix.sort_indices()

    output_names = chain[-1].names
    parameters = {
        "source_release": source_release,
        "target_release": target,
        "output": output,
        "hgnc_filter": bool(hgnc_filter) and output == "symbol",
        "duplicates": duplicates,
    }
    gene_names = [target_genes.name[gene_id] for gene_id in output_names] if output == "ensembl" else []
    par_pairs = np.asarray(first.par_pairs, dtype=np.int64).reshape(-1, 2)
    gene_map = GeneMap(
        input_names=names,
        output_names=output_names,
        matrix=matrix,
        source_release=source,
        target_release=target,
        output=output,
        release_match=match,
        parameters=parameters,
        reference=reference.description,
        _steps=records,
        _history=history,
        _par_pairs=par_pairs,
        _par_matrix=after_first[first.par_columns] if len(par_pairs) else None,
        _ensembl_names=ensembl_names,
        _ensembl_to_output=ensembl_to_output,
        _target_gene_names=gene_names,
    )
    return gene_map
