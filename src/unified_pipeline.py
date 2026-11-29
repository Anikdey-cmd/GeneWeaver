
"""Unified CPU-GPU CRISPR off-target detection pipeline for GeneWeaver."""

from functools import partial
from pathlib import Path

from src.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_MAX_MISMATCHES,
)
from src.cpu.cpu_pipeline import run_cpu_pipeline


def run_pipeline(
    fasta_path: str | Path,
    guide: str,
    backend: str = "cpu",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    gpu_batch_size: int = 4096,
    fallback_to_cpu: bool = True,
) -> list[dict]:
    """
    Run GeneWeaver using either CPU or GPU alignment.

    Parameters
    ----------
    fasta_path:
        Path to the genomic FASTA file.

    guide:
        Guide RNA sequence represented using DNA bases.

    backend:
        "cpu" or "gpu". Defaults to "cpu".

    chunk_size:
        Number of nucleotides per genome chunk.

    overlap:
        Number of overlapping nucleotides between chunks.

    max_mismatches:
        Maximum allowed guide-to-target mismatches.

    gpu_batch_size:
        Number of candidates processed per GPU batch.

    fallback_to_cpu:
        If True, use CPU alignment when CUDA is unavailable.

    Returns
    -------
    list[dict]
        Candidate off-target sites with mismatch counts,
        strand information, and genomic coordinates.
    """

    # Step 1: Validate backend selection.
    if not isinstance(backend, str):
        raise TypeError("backend must be a string.")

    if backend not in ("cpu", "gpu"):
        raise ValueError(
            "backend must be either 'cpu' or 'gpu'."
        )

    # Step 2: Execute CPU pipeline directly.
    if backend == "cpu":
        return run_cpu_pipeline(
            fasta_path=fasta_path,
            guide=guide,
            chunk_size=chunk_size,
            overlap=overlap,
            max_mismatches=max_mismatches,
        )

    # Step 3: Validate GPU-specific settings.
    if isinstance(gpu_batch_size, bool) or not isinstance(
        gpu_batch_size, int
    ):
        raise TypeError("gpu_batch_size must be an integer.")

    if gpu_batch_size <= 0:
        raise ValueError("gpu_batch_size must be positive.")

    if not isinstance(fallback_to_cpu, bool):
        raise TypeError(
            "fallback_to_cpu must be a boolean."
        )

    # Step 4: Import GPU code only when GPU mode is requested.
    from src.gpu.gpu_alignment import (
        align_guide_to_candidates_gpu,
    )

    # Step 5: Configure the GPU alignment function.
    gpu_alignment = partial(
        align_guide_to_candidates_gpu,
        batch_size=gpu_batch_size,
        fallback_to_cpu=fallback_to_cpu,
    )

    # Step 6: Reuse the existing genomic pipeline,
    # replacing CPU alignment with GPU alignment.
    return run_cpu_pipeline(
        fasta_path=fasta_path,
        guide=guide,
        chunk_size=chunk_size,
        overlap=overlap,
        max_mismatches=max_mismatches,
        _alignment_function=gpu_alignment,
    )
