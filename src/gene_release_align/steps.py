"""The steps of the alignment. Each step maps a list of gene names to a new list through a sparse matrix.

A step is linear: the counts of the genes after the step are ``X @ step.matrix``. The one exception is the
rounding of the PAR mean in step 1, which :class:`gene_release_align.genemap.GeneMap` applies separately.

Column order: a gene that is renamed keeps its position, the first gene that reaches a name claims it, and
names created by a split are appended at the end.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .reference import ReleaseGenes

ENSEMBL_PREFIX = "ENSG"
PAR_SUFFIX = "_PAR_Y"


@dataclass
class Step:
    label: str
    matrix: sp.csr_matrix | None  # genes before the step x genes after the step
    names: list[str]  # gene names after the step
    rules: dict[str, np.ndarray] = field(default_factory=dict)  # rule -> indices of genes before the step
    n_in: int = 0
    # step 1 only: input columns of each PAR pair (partner, PAR copy) and the column of their mean
    par_pairs: list[tuple[int, int]] = field(default_factory=list)
    par_columns: list[int] = field(default_factory=list)


def is_ensembl_id(name: str) -> bool:
    return name.startswith(ENSEMBL_PREFIX)


def excluded_biotype(biotype: str) -> bool:
    """Biotypes removed by the method: ``antisense`` (exact string) and anything containing ``pseudogene``."""
    return biotype == "antisense" or "pseudogene" in biotype


def check_names(names: Iterable[str]) -> list[str]:
    """Return the names as a list of str; raise for missing or non-string entries."""
    if isinstance(names, str):
        raise TypeError("names must be a sequence of gene names, not a single string")
    out = []
    for position, name in enumerate(names):
        if not isinstance(name, str):
            raise TypeError(
                f"Gene name at position {position} is {name!r} ({type(name).__name__}), not a string. "
                "A gene called 'NA' or 'NaN' may have been read as a missing value."
            )
        out.append(str(name))
    if not out:
        raise ValueError("No gene names given")
    return out


def _indices(values: list[int]) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _rules(**groups: list[int]) -> dict[str, np.ndarray]:
    return {rule: _indices(members) for rule, members in groups.items() if members}


def _matrix(rows: list[int], cols: list[int], weights: list[float], shape: tuple[int, int]) -> sp.csr_matrix:
    matrix = sp.coo_matrix((np.asarray(weights, dtype=np.float64), (rows, cols)), shape=shape).tocsr()
    matrix.sum_duplicates()
    return matrix


def _compose(current: list[str], assign: list[tuple[str, ...]]) -> tuple[sp.csr_matrix, list[str]]:
    """Matrix and output names for ``assign[i]``: the names that gene ``i`` is distributed to.

    ``()`` drops the gene, one name moves it, several names split it evenly. Counts that reach the same
    name are summed.
    """
    n = len(current)
    slot_name: list[str | None] = [None] * n
    key_of: dict[str, int] = {}
    for i, targets in enumerate(assign):
        if len(targets) == 1 and targets[0] == current[i]:
            slot_name[i] = current[i]
            key_of[current[i]] = i
    appended: list[str] = []
    rows: list[int] = []
    keys: list[int] = []
    weights: list[float] = []
    for i, targets in enumerate(assign):
        if not targets:
            continue
        if len(targets) == 1:
            target = targets[0]
            key = key_of.get(target)
            if key is None:  # first gene to reach this name: renamed in place
                key = i
                slot_name[i] = target
                key_of[target] = key
            rows.append(i)
            keys.append(key)
            weights.append(1.0)
        else:
            share = 1.0 / len(targets)
            for target in targets:
                key = key_of.get(target)
                if key is None:  # new name created by a split: appended
                    key = n + len(appended)
                    appended.append(target)
                    key_of[target] = key
                rows.append(i)
                keys.append(key)
                weights.append(share)
    position = np.full(n + len(appended), -1, dtype=np.int64)
    names: list[str] = []
    for i, name in enumerate(slot_name):
        if name is not None:
            position[i] = len(names)
            names.append(name)
    for k, name in enumerate(appended):
        position[n + k] = len(names)
        names.append(name)
    cols = position[np.asarray(keys, dtype=np.int64)] if keys else np.empty(0, dtype=np.int64)
    return _matrix(rows, list(cols), weights, (n, len(names))), names


def _select(names: list[str], keep: list[bool]) -> tuple[sp.csr_matrix, list[str]]:
    kept = [i for i, flag in enumerate(keep) if flag]
    matrix = _matrix(kept, list(range(len(kept))), [1.0] * len(kept), (len(names), len(kept)))
    return matrix, [names[i] for i in kept]


# --------------------------------------------------------------------------------------------------------
# Step 1


def _normalised(name: str) -> tuple[str, bool]:
    """Ensembl ID without ``_PAR_Y`` and version suffix, and whether it was a PAR copy. Other names pass."""
    if not is_ensembl_id(name):
        return name, False
    is_par = name.endswith(PAR_SUFFIX)
    if is_par:
        name = name[: -len(PAR_SUFFIX)]
    return name.split(".")[0], is_par


def _example(names: Iterable[str], limit: int = 5) -> str:
    names = list(names)
    text = ", ".join(names[:limit])
    return text + (f", ... ({len(names)} in total)" if len(names) > limit else "")


def normalise(names: list[str], duplicates: str = "error") -> Step:
    """Step 1: average ``_PAR_Y`` columns with their partner, strip version suffixes of Ensembl IDs.

    ``duplicates``: ``"error"`` raises if two columns have the same name (before or after normalisation),
    ``"sum"`` adds them up, ``"keep"`` returns the normalised names only (no matrix; used for detection).
    """
    if duplicates not in ("error", "sum", "keep"):
        raise ValueError("duplicates must be 'error' or 'sum'")
    label = "1 normalise Ensembl IDs"
    n = len(names)
    normalised = [_normalised(name) for name in names]
    plain: dict[str, list[int]] = {}
    par: dict[str, list[int]] = {}
    for i, (name, is_par) in enumerate(normalised):
        (par if is_par else plain).setdefault(name, []).append(i)

    if duplicates == "keep":
        kept = [name for name, is_par in normalised if not (is_par and name in plain)]
        return Step(label, None, kept, n_in=n)

    repeated = {name: members for name, members in plain.items() if len(members) > 1}
    repeated_par = {name: members for name, members in par.items() if len(members) > 1}
    if (repeated or repeated_par) and duplicates == "error":
        raw = Counter(names)
        raw_duplicates = [name for name, count in raw.items() if count > 1]
        if raw_duplicates:
            raise ValueError(
                f"Duplicate gene names in the input: {_example(raw_duplicates)}. "
                "Make the names unique, or pass duplicates='sum' (--duplicates sum) to add these columns up."
            )
        clash = [names[i] for members in (*repeated.values(), *repeated_par.values()) for i in members]
        raise ValueError(
            "Gene names become duplicates after removing the version suffix: "
            f"{_example(clash)}. Pass duplicates='sum' (--duplicates sum) to add these columns up."
        )
    for name in par:
        if name in plain and (len(par[name]) > 1 or len(plain[name]) > 1):
            raise ValueError(
                f"{name} has duplicate columns and a {PAR_SUFFIX} copy; the rounded PAR mean is not defined "
                "for this case. Add up the duplicate columns before the alignment."
            )

    out_names: list[str] = []
    column: dict[tuple[str, bool], int] = {}
    rows, cols, weights = [], [], []
    par_mean, par_alone, summed = [], [], []
    par_pairs, par_columns = [], []
    for i, (name, is_par) in enumerate(normalised):
        if is_par and name in plain:
            continue  # handled with the partner
        key = (name, False)
        if key not in column:
            column[key] = len(out_names)
            out_names.append(name)
        rows.append(i)
        cols.append(column[key])
        if is_par:
            par_alone.append(i)
            weights.append(1.0)
            if len(par[name]) > 1:
                summed.append(i)
        elif name in par:
            partner = par[name][0]
            rows.append(partner)
            cols.append(column[key])
            weights.extend([0.5, 0.5])
            par_mean.extend([i, partner])
            par_pairs.append((i, partner))
            par_columns.append(column[key])
        else:
            weights.append(1.0)
            if len(plain[name]) > 1:
                summed.append(i)
    if par_alone:
        warnings.warn(
            f"{len(par_alone)} {PAR_SUFFIX} column(s) have no partner column and are kept under their "
            f"own Ensembl ID: {_example(names[i] for i in par_alone)}",
            stacklevel=3,
        )
    return Step(
        label,
        _matrix(rows, cols, weights, (n, len(out_names))),
        out_names,
        _rules(par_mean=par_mean, par_without_partner=par_alone, duplicate_summed=summed),
        n_in=n,
        par_pairs=par_pairs,
        par_columns=par_columns,
    )


# --------------------------------------------------------------------------------------------------------
# Steps 3 to 8


def symbols_to_ensembl(names: list[str], genes: ReleaseGenes) -> Step:
    """Step 3: gene names -> Ensembl IDs of the source release. Ensembl IDs pass through."""
    assign: list[tuple[str, ...]] = []
    not_found, only_excluded, split = [], [], []
    for i, name in enumerate(names):
        if is_ensembl_id(name):
            assign.append((name,))
            continue
        candidates = genes.by_name.get(name, ()) if name else ()
        kept = tuple(gene_id for gene_id in candidates if not excluded_biotype(genes.biotype[gene_id]))
        if not candidates:
            not_found.append(i)
        elif not kept:
            only_excluded.append(i)
        elif len(kept) > 1:
            split.append(i)
        assign.append(kept)
    matrix, out = _compose(names, assign)
    rules = _rules(
        symbol_not_found=not_found, symbol_only_antisense_or_pseudogene=only_excluded, symbol_split=split
    )
    return Step(f"3 gene names to Ensembl IDs (release {genes.release})", matrix, out, rules, n_in=len(names))


def biotype_filter(names: list[str], genes: ReleaseGenes, step_number: int) -> Step:
    """Steps 4 and 6: drop IDs that are unknown in the release, ``antisense`` or ``*pseudogene*``."""
    keep = []
    unknown, antisense, pseudogene = [], [], []
    for i, name in enumerate(names):
        biotype = genes.biotype.get(name)
        if biotype is None:
            unknown.append(i)
        elif biotype == "antisense":
            antisense.append(i)
        elif "pseudogene" in biotype:
            pseudogene.append(i)
        keep.append(biotype is not None and not excluded_biotype(biotype))
    matrix, out = _select(names, keep)
    rules = _rules(not_in_release=unknown, antisense=antisense, pseudogene=pseudogene)
    return Step(
        f"{step_number} biotype filter (release {genes.release})", matrix, out, rules, n_in=len(names)
    )


def walk_session(
    names: list[str], events: dict[str, tuple[str, ...]] | None, old_release: int, new_release: int
) -> Step:
    """Step 5, one mapping session: apply the stable-ID events ``old_release -> new_release``.

    ``events`` maps an old ID to its new IDs ("" for a retirement row); None means that Ensembl ran no
    mapping session between the two releases, and every ID passes through.
    """
    label = f"5 release walk {old_release} -> {new_release}"
    n = len(names)
    if events is None:
        return Step(
            label + " (no mapping session)", sp.identity(n, dtype=np.float64, format="csr"), names, n_in=n
        )
    assign: list[tuple[str, ...]] = []
    retired, moved, split = [], [], []
    for i, name in enumerate(names):
        new_ids = events.get(name)
        if new_ids is None:
            assign.append((name,))
            continue
        targets = tuple(new_id for new_id in new_ids if new_id)
        if not targets:
            retired.append(i)
        elif len(targets) == 1:
            moved.append(i)
        else:
            split.append(i)
        assign.append(targets)
    if not (retired or moved or split):
        return Step(label, sp.identity(n, dtype=np.float64, format="csr"), names, n_in=n)
    matrix, out = _compose(names, assign)
    return Step(label, matrix, out, _rules(retired=retired, moved=moved, split=split), n_in=n)


def to_gene_names(names: list[str], genes: ReleaseGenes) -> Step:
    """Step 7: Ensembl IDs -> gene names of the target release; IDs without a name are dropped."""
    assign: list[tuple[str, ...]] = []
    unknown, unnamed = [], []
    for i, gene_id in enumerate(names):
        name = genes.name.get(gene_id)
        if name is None:
            unknown.append(i)
            assign.append(())
        elif name == "":
            unnamed.append(i)
            assign.append(())
        else:
            assign.append((name,))
    matrix, out = _compose([""] * len(names), assign)
    rules = _rules(not_in_release=unknown, no_gene_name=unnamed)
    return Step(f"7 Ensembl IDs to gene names (release {genes.release})", matrix, out, rules, n_in=len(names))


def hgnc_filter(names: list[str], symbols: frozenset[str]) -> Step:
    """Step 8: keep gene names that are approved symbols of the kept HGNC locus groups."""
    keep = [name in symbols for name in names]
    matrix, out = _select(names, keep)
    rules = _rules(not_in_hgnc=[i for i, flag in enumerate(keep) if not flag])
    return Step("8 HGNC filter", matrix, out, rules, n_in=len(names))
