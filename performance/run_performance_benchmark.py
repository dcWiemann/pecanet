"""Performance benchmark script for PECANET simulation.

This script runs benchmarks on all models in the benchmark_models folder,
measures wall time, and logs results to a CSV file.
"""

import csv
import importlib
import sys
import time
from datetime import datetime
from pathlib import Path

# Add the parent directory to the path to allow imports
SCRIPT_DIR = Path(__file__).resolve().parent
PCN_DIR = SCRIPT_DIR.parent
if str(PCN_DIR) not in sys.path:
    sys.path.insert(0, str(PCN_DIR))

from pecanet.engine import Engine, EngineSettings


# Benchmark model modules
BENCHMARK_MODULES = [
    "benchmark_models.benchmark_vsg_vdcc",
    "benchmark_models.benchmark_diode_rectifier",
    "benchmark_models.benchmark_passive_rlc",
]

RESULTS_FILE = SCRIPT_DIR / "results.csv"
T_SPAN = (0, 1)
SOLVER = "LSODA"


def run_benchmark(module_name: str) -> float:
    """Run a benchmark for a single model module with the ``SOLVER`` solver.

    Args:
        module_name: The name of the module to benchmark.

    Returns:
        The wall time in seconds.
    """
    # Import the module
    module = importlib.import_module(module_name, package="performance")

    # Build the models
    control_model, electrical_model = module.build_models()

    # Create and initialize the engine
    engine = Engine(electrical_model, control_model)
    engine.settings = EngineSettings(solver=SOLVER)
    engine.initialize()

    # Run simulation and measure wall time
    start_time = time.perf_counter()
    result = engine.run_simulation(t_span=T_SPAN)
    elapsed_time = time.perf_counter() - start_time

    if not result.get("success", False):
        raise RuntimeError(f"Simulation failed for {module_name}: {result.get('message', 'Unknown error')}")

    return elapsed_time


def append_result(label: str, filename: str, wall_time: float) -> None:
    """Append a benchmark result to the CSV file.

    Args:
        label: The performance test label.
        filename: The benchmark filename.
        wall_time: The wall time in seconds.
    """
    file_exists = RESULTS_FILE.exists()

    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label", "datetime", "filename", "wall_time_seconds"])
        writer.writerow([
            label,
            datetime.now().isoformat(),
            filename,
            f"{wall_time:.6f}",
        ])


def main():
    """Run all benchmarks and log results."""
    # Prompt for test label
    label = input("Performance-Test Label: ").strip()
    if not label:
        label = "unnamed"

    print(f"\nRunning performance benchmarks with label: {label}")
    print(f"Time span: {T_SPAN}")
    print(f"Solver: {SOLVER}")
    print("-" * 60)

    for module_name in BENCHMARK_MODULES:
        filename = module_name.split(".")[-1]
        print(f"Running {filename}...", end=" ", flush=True)

        try:
            wall_time = run_benchmark(module_name)
            print(f"done in {wall_time:.4f}s")
            append_result(label, filename, wall_time)
        except Exception as e:
            print(f"FAILED: {e}")
            append_result(label, filename, -1)

    print("-" * 60)
    print(f"Results appended to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
