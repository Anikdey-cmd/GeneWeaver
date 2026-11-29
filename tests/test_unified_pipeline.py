
"""Tests for the unified CPU-GPU GeneWeaver pipeline."""

import pytest

from src.cpu.cpu_pipeline import run_cpu_pipeline
from src.unified_pipeline import run_pipeline


GUIDE = "A" * 20


@pytest.fixture
def sample_fasta(tmp_path):
    """Create a small genome with a known SpCas9 target."""
    fasta_path = tmp_path / "sample_genome.fasta"

    sequence = "TTTTT" + GUIDE + "AGG" + "TTTTT"

    fasta_path.write_text(
        f">chr_test\n{sequence}\n",
        encoding="utf-8",
    )

    return fasta_path


def test_cpu_backend(sample_fasta):
    """CPU mode should detect the known target."""
    results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="cpu",
    )

    assert isinstance(results, list)
    assert len(results) >= 1

    assert any(
        result["protospacer"] == GUIDE
        and result["mismatches"] == 0
        for result in results
    )


def test_cpu_backend_matches_existing_pipeline(sample_fasta):
    """Unified CPU mode should preserve existing behavior."""
    expected = run_cpu_pipeline(sample_fasta, GUIDE)

    actual = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="cpu",
    )

    assert actual == expected


def test_gpu_backend_matches_cpu(sample_fasta):
    """GPU mode should match CPU results."""
    cpu_results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="cpu",
    )

    gpu_results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="gpu",
        gpu_batch_size=2,
    )

    assert gpu_results == cpu_results


def test_gpu_preserves_coordinates(sample_fasta):
    """Both backends should preserve genomic coordinates."""
    results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="gpu",
    )

    assert len(results) >= 1

    for result in results:
        assert result["chromosome_id"] == "chr_test"
        assert result["start"] >= 0
        assert result["end"] > result["start"]
        assert result["strand"] in ("+", "-")


def test_invalid_backend(sample_fasta):
    """Unknown backends should be rejected."""
    with pytest.raises(ValueError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend="invalid",
        )


def test_backend_type_validation(sample_fasta):
    """Backend selection must be a string."""
    with pytest.raises(TypeError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend=123,
        )


def test_invalid_gpu_batch_size(sample_fasta):
    """GPU batch size must be positive."""
    with pytest.raises(ValueError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend="gpu",
            gpu_batch_size=0,
        )


def test_invalid_gpu_batch_size_type(sample_fasta):
    """GPU batch size cannot be a boolean."""
    with pytest.raises(TypeError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend="gpu",
            gpu_batch_size=True,
        )


def test_invalid_fallback_setting(sample_fasta):
    """CPU fallback setting must be a boolean."""
    with pytest.raises(TypeError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend="gpu",
            fallback_to_cpu="yes",
        )


def test_cpu_fallback_when_cuda_unavailable(
    sample_fasta,
    monkeypatch,
):
    """GPU mode should fall back to CPU when CUDA is unavailable."""
    from numba import cuda

    monkeypatch.setattr(cuda, "is_available", lambda: False)

    cpu_results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="cpu",
    )

    gpu_results = run_pipeline(
        sample_fasta,
        GUIDE,
        backend="gpu",
        fallback_to_cpu=True,
    )

    assert gpu_results == cpu_results


def test_no_fallback_when_cuda_unavailable(
    sample_fasta,
    monkeypatch,
):
    """Disabling fallback should produce a clear error."""
    from numba import cuda

    monkeypatch.setattr(cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError):
        run_pipeline(
            sample_fasta,
            GUIDE,
            backend="gpu",
            fallback_to_cpu=False,
        )
