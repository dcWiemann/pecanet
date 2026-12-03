# Main function to run circuit simulation using the refactored Engine structure.
# Run it as a module: python3 -m pecanet.run_simulation
import numpy as np
import matplotlib.pyplot as plt
import logging
import json
import sys

if __name__ == "__main__" and not __package__:
    # Started as a file (python3 pecanet/run_simulation.py): pecanet/ is then on sys.path, where
    # pecanet/control/ shadows the python-control package `control`.
    sys.exit("Run this module as: python3 -m pecanet.run_simulation")

from pecanet.io.parser import ParserJson
from pecanet.engine.engine import Engine
from pecanet.electrical.model import ElectricalModel
from pecanet.control.model import ControlModel


def configure_logging():
    """Configure logging for a simulation run started as a script.

    Logs INFO and above to the console and to ``pcn.log`` in the working directory
    (overwritten on each run) and quiets the matplotlib and urllib3 loggers. Only the
    script entry points call this (the ``__main__`` block below and ``main.py``):
    importing pecanet leaves the application's logging configuration alone.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("pcn.log", mode='w'),
            logging.StreamHandler()
        ]
    )

    # Suppress noisy loggers from other libraries
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.ERROR)


def run_simulation_from_file(file_path, t_span=(0, 1.0), plot_results=True):
    """
    Run circuit simulation from JSON file using the modern Engine architecture.

    Args:
        file_path: Path to the JSON circuit file
        t_span: Tuple (t_start, t_end) for simulation time span
        plot_results: Whether to plot the simulation results

    Returns:
        Dictionary with simulation results including 't', 'y', 'out', and metadata
    """
    with open(file_path, 'r') as file:
        circuit_json = json.load(file)
    return run_simulation(circuit_json, t_span, plot_results)


def run_simulation(circuit_json_data, t_span=(0, 1.0), plot_results=True):
    """
    Run circuit simulation using the modern Engine architecture.

    Solver choice, step sizes, and tolerances are taken from the engine's
    default EngineSettings.

    Args:
        circuit_json_data: JSON circuit data
        t_span: Tuple (t_start, t_end) for simulation time span
        plot_results: Whether to plot the simulation results

    Returns:
        Dictionary with simulation results including 't', 'y', 'out', and metadata
    """
    # Parse the circuit using the modern NetworkX parser
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_json_data)

    # Create electrical model and control model, then initialize the Engine
    electrical_model = ElectricalModel("run_simulation_electrical_model", graph)
    control_model = ControlModel("run_simulation_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    # Run the simulation using the new run_simulation method
    result = engine.run_simulation(t_span=t_span)
    
    # Plot the results if requested and outputs exist
    if plot_results and result['success'] and result.get('out') is not None:
        _plot_simulation_results(result, engine)
    
    return result


def _plot_simulation_results(result, engine):
    """
    Plot simulation results for state variables and outputs.
    
    Args:
        result: Simulation result dictionary from Engine.run_simulation()
        engine: Engine instance containing variable information
    """
    t = result['t']
    y = result['y']
    outputs = result['out']
    output_array = np.asarray(outputs) if outputs is not None else None
    has_output_data = (
        output_array is not None
        and output_array.ndim == 2
        and output_array.shape[0] > 0
        and output_array.shape[1] >= 2
    )
    
    # Determine subplot layout
    n_states = len(engine.electrical_model.components.state_vars)
    n_outputs = len(engine.electrical_model.components.output_vars) if has_output_data else 0
    total_plots = n_states + n_outputs
    
    if total_plots == 0:
        print("No variables to plot")
        return
        
    # Create subplots
    fig, axes = plt.subplots(total_plots, 1, figsize=(10, 2*total_plots), squeeze=False)
    axes = axes.flatten()
    
    plot_idx = 0
    
    # Plot state variables
    for i, state_var in enumerate(engine.electrical_model.components.state_vars):
        axes[plot_idx].plot(t, y[i], 'b-', linewidth=2, label=f'State: {state_var}')
        axes[plot_idx].set_ylabel('Value')
        axes[plot_idx].grid(True, alpha=0.3)
        axes[plot_idx].legend()
        plot_idx += 1
    
    # Plot output variables
    if has_output_data:
        t_out = output_array[:, 0]
        for i, output_var in enumerate(engine.electrical_model.components.output_vars):
            col_idx = i + 1
            if col_idx >= output_array.shape[1]:
                continue
            axes[plot_idx].plot(t_out, output_array[:, col_idx], 'r-', linewidth=2, label=f'Output: {output_var}')
            axes[plot_idx].set_ylabel('Value')
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend()
            plot_idx += 1
    
    # Set x-label on the bottom plot
    axes[-1].set_xlabel('Time (s)')
    
    plt.suptitle('Circuit Simulation Results', fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage with the modern Engine architecture
    configure_logging()
    run_simulation_from_file('test_data/test_rlc.json', t_span=(0, 2.0))
