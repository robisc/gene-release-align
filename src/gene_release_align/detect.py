"""Step 2: find the Ensembl release whose gene names or gene IDs match the input best."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .reference import Reference, load_reference
from .steps import check_names, is_ensembl_id, normalise


@dataclass(frozen=True)
class ReleaseMatch:
    """Result of the release detection."""

    release: int  # first release with the strictly highest score
    score: float  # fraction of names found in that release
    scores: dict[int, float]  # score of every release that was checked, in ascending order
    hits: dict[int, int]  # number of names found per release
    n_names: int
    kind: str  # "symbol": names looked up as gene names; "ensembl": looked up as gene IDs

    @property
    def perfect(self) -> bool:
        return self.score == 1.0

    def lines(self) -> list[str]:
        """The score of each release and the chosen release, one text line each."""
        out = [f"Release {release} matches {score!r}" for release, score in self.scores.items()]
        if self.perfect:
            out.append(f"Perfect match found, best match is {self.release} with score {self.score!r}")
        else:
            out.append(f"Best match is {self.release} with score {self.score!r}")
        return out


def match_releases(names: list[str], reference: Reference) -> ReleaseMatch:
    """Score every release in ascending order for names that are already normalised.

    If any name is not an Ensembl ID, all names are looked up as gene names, otherwise as gene IDs. The
    search stops at the first release that matches every name.
    """
    if not names:
        raise ValueError("No gene names given")
    by_name = any(not is_ensembl_id(name) for name in names)
    scores: dict[int, float] = {}
    hits: dict[int, int] = {}
    best_release, best_score = None, 0.0
    for release in reference.releases:
        known = reference.gene_names(release) if by_name else reference.gene_ids(release)
        found = sum(name in known for name in names)
        score = found / len(names)
        hits[release], scores[release] = found, score
        if score > best_score:
            best_release, best_score = release, score
        if score == 1.0:
            break
    if best_release is None:
        raise ValueError(
            "No Ensembl release found: none of the names is a human gene "
            f"{'name' if by_name else 'ID'} in releases {reference.releases[0]}-{reference.releases[-1]}. "
            f"First names: {names[:5]}"
        )
    return ReleaseMatch(
        release=best_release,
        score=best_score,
        scores=scores,
        hits=hits,
        n_names=len(names),
        kind="symbol" if by_name else "ensembl",
    )


def detect_release(names: Iterable[str], reference: Reference | None = None) -> ReleaseMatch:
    """Detect the Ensembl release (80-110 with the bundled data) of a list of gene names.

    Ensembl IDs are normalised first (``_PAR_Y`` duplicates dropped, version suffixes stripped). The first
    release with the strictly highest fraction of names found wins.
    """
    reference = reference or load_reference()
    names = check_names(names)
    normalised = normalise(names, duplicates="keep")
    return match_releases(normalised.names, reference)
