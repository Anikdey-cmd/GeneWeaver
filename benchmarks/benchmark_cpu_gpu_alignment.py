
"""Compare GeneWeaver CPU and CUDA alignment performance."""

import os
import platform
import sys
import time
from statistics import median

from benchmarks.benchmark_cpu_alignment import (
    generate_candidates,
)
from src.config import DEFAULT_MAX_MISMATCHES
from src.cpu.cpu_alignment import align_guide_to_candidates
from src.gpu.gpu_alignment import align_guide_to_candidates_gpu

GUIDE = "A" * 20

CANDIDATE_COUNTS = [100, 500, 1000]
REPEAT_COUNT = 3
GPU_BATCH_SIZE = 128


def measure_alignment(alignment_function, candidates, **kwargs):
    """Measure alignment time and return the resulting matches."""

    start_time = time.perf_counter()

    results = alignment_function(
        GUIDE,
        candidates,
        max_mismatches=DEFAULT_MAX_MISMATCHES,
        **kwargs,
    )

    elapsed_time = time.perf_counter() - start_time

    return elapsed_time, results


def run_benchmark():
    """Benchmark CPU alignment against CUDA alignment."""

    # Import after the environment has been configured.
    from numba import cuda

    simulation_enabled = (
        os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
    )

    if not cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Enable CUDA simulation "
            "before running this benchmark."
        )

    execution_mode = (
        "CUDA Simulator"
        if simulation_enabled
        else "CUDA Hardware"
    )

    print("\nGeneWeaver CPU vs CUDA Alignment Benchmark")
    print("=" * 65)

    print(f"Python version: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"CUDA execution mode: {execution_mode}")
    print(f"Maximum mismatches: {DEFAULT_MAX_MISMATCHES}")
    print(f"GPU batch size: {GPU_BATCH_SIZE}")
    print(f"Repetitions: {REPEAT_COUNT}")

    if simulation_enabled:
        print(
            "\nWARNING: CUDA simulation does not measure "
            "real GPU performance."
        )

    # Warm up both implementations.
    warmup_candidates = generate_candidates(10)

    align_guide_to_candidates(
        GUIDE,
        warmup_candidates,
        max_mismatches=DEFAULT_MAX_MISMATCHES,
    )

    align_guide_to_candidates_gpu(
        GUIDE,
        warmup_candidates,
        max_mismatches=DEFAULT_MAX_MISMATCHES,
        batch_size=GPU_BATCH_SIZE,
        fallback_to_cpu=False,
    )

    # Benchmark each candidate dataset.
    for count in CANDIDATE_COUNTS:

        candidates = generate_candidates(count)

        cpu_times = []
        cuda_times = []

        expected_matches = sum(
            index % 5 <= DEFAULT_MAX_MISMATCHES
            for index in range(count)
        )

        for _ in range(REPEAT_COUNT):

            # Measure CPU alignment.
            cpu_time, cpu_results = measure_alignment(
                align_guide_to_candidates,
                candidates,
            )

            # Measure CUDA alignment.
            cuda_time, cuda_results = measure_alignment(
                align_guide_to_candidates_gpu,
                candidates,
                batch_size=GPU_BATCH_SIZE,
                fallback_to_cpu=False,
            )

            # Check result counts.
            if len(cpu_results) != expected_matches:
                raise AssertionError(
                    "Incorrect CPU alignment result count."
                )

            if len(cuda_results) != expected_matches:
                raise AssertionError(
                    "Incorrect CUDA alignment result count."
                )

            # Verify that metadata and mismatch counts match.
            if cpu_results != cuda_results:
                raise AssertionError(
                    "CPU and CUDA results do not match."
                )

            cpu_times.append(cpu_time)
            cuda_times.append(cuda_time)

        # Calculate median execution times.
        cpu_median = median(cpu_times)
        cuda_median = median(cuda_times)

        # Calculate throughput.
        cpu_throughput = count / cpu_median
        cuda_throughput = count / cuda_median

        # Speedup above 1 means CUDA is faster.
        speedup = cpu_median / cuda_median

        print("\n" + "-" * 65)
        print(f"Candidates: {count:,}")
        print(f"Matching candidates: {expected_matches:,}")

        print(f"\nCPU median time: {cpu_median:.6f} seconds")
        print(f"CUDA median time: {cuda_median:.6f} seconds")

        print(
            f"\nCPU throughput: "
            f"{cpu_throughput:,.2f} candidates/second"
        )

        print(
            f"CUDA throughput: "
            f"{cuda_throughput:,.2f} candidates/second"
        )

        print(f"\nCUDA speedup over CPU: {speedup:.4f}x")
        print("Result verification: PASSED")

    print("\n" + "=" * 65)
    print("Benchmark completed successfully.")

    if simulation_enabled:
        print(
            "These results describe CUDA simulation only, "
            "not actual GPU acceleration."
        )


if __name__ == "__main__":
    run_benchmark()
