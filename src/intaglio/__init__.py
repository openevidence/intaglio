"""INTAGLIO: Zero-tuning, peak-free single-cell ATAC-seq & Multiome analysis."""
from .aligner import align_fastqs, build_index, detect_chemistry, detect_stream_roles, from_fastqs, inspect_index
from .api import Intaglio
from .differential import differential_accessibility
from .elements import call_accessible_elements
from .embedding import IntaglioEmbedding, compute_same_state_log_bf_knn, fit_embedding
from .export import (
    export_bedgraph,
    export_bigwig,
    export_footprint_beds,
    export_links_bedpe,
    export_links_cicero,
    export_links_interact,
    export_narrowpeak,
    export_tn5_tracks,
    to_anndata,
    to_mudata,
)
from .footprinting import (
    build_leaf_motif_matrices,
    compute_motif_deviations,
    differential_footprinting,
    footprint_tfs,
)
from .fragments import (
    ChromatinDataset,
    FragmentPhysics,
    compute_gene_activity,
    from_anndata,
    from_pbx,
    from_bam,
    from_cram,
    from_tile_matrix,
    ingest_fragments,
    from_fragments_fast,
    ingest_samples,
)
from .gene_activity import GeneActivityMatrix
from .io import (
    MotifPWM,
    compute_exact_pwm_threshold,
    is_mito_chrom,
    load_chrom_sizes,
    load_tss_table,
    parse_meme_motifs,
    recalibrate_motifs_for_gc,
)
from .linking import link_enhancers_to_genes, to_nomos_prior
from .qc import compute_cell_qc
from ._sidecar import load_chrm_pileup, load_snp_pileup
from .store import CompactChromatinStore
from .tn5_bias import Tn5BiasModel, fit_cell_gc_tilts, fit_tn5_bias_model

__version__ = "0.16.4"

__all__ = [
    "Intaglio",
    "IntaglioEmbedding",
    "ChromatinDataset",
    "CompactChromatinStore",
    "FragmentPhysics",
    "Tn5BiasModel",
    "MotifPWM",
    "ingest_fragments",
    "from_fragments_fast",
    "ingest_samples",
    "from_tile_matrix",
    "from_anndata",
    "from_pbx",
    "from_bam",
    "from_cram",
    "compute_cell_qc",
    "is_mito_chrom",
    "export_narrowpeak",
    "export_footprint_beds",
    "export_bedgraph",
    "export_bigwig",
    "export_tn5_tracks",
    "export_links_bedpe",
    "export_links_interact",
    "export_links_cicero",
    "to_anndata",
    "to_mudata",
    "build_index",
    "inspect_index",
    "detect_chemistry",
    "detect_stream_roles",
    "align_fastqs",
    "from_fastqs",
    "load_chrm_pileup",
    "load_snp_pileup",
    "compute_gene_activity",
    "GeneActivityMatrix",
    "fit_tn5_bias_model",
    "fit_cell_gc_tilts",
    "fit_embedding",
    "compute_same_state_log_bf_knn",
    "differential_accessibility",
    "call_accessible_elements",
    "footprint_tfs",
    "differential_footprinting",
    "build_leaf_motif_matrices",
    "compute_motif_deviations",
    "link_enhancers_to_genes",
    "to_nomos_prior",
    "parse_meme_motifs",
    "compute_exact_pwm_threshold",
    "recalibrate_motifs_for_gc",
    "load_chrom_sizes",
    "load_tss_table",
]
