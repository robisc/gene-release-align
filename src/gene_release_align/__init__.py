"""Align the gene identifiers of count matrices to one Ensembl release.

The method detects the Ensembl release of a list of gene names (HGNC symbols or Ensembl gene IDs), maps the
names to Ensembl gene IDs of that release, follows Ensembl's stable-ID history release by release to the
target release (default 110) and returns the result as a sparse linear map with provenance.

    import gene_release_align as gra

    aligned = gra.align(adata)                 # AnnData in, AnnData out
    gene_map = gra.build_map(adata.var_names)  # or work with the map itself
    gene_map.report()
"""

__version__ = "0.1.0"

from .anndata_io import align, read_10x_folder, read_input  # noqa: E402
from .detect import ReleaseMatch, detect_release  # noqa: E402
from .genemap import GeneMap, build_map  # noqa: E402
from .reference import Reference, load_reference  # noqa: E402

__all__ = [
    "GeneMap",
    "Reference",
    "ReleaseMatch",
    "__version__",
    "align",
    "build_map",
    "detect_release",
    "load_reference",
    "read_10x_folder",
    "read_input",
]
