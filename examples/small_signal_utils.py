"""Small-signal analysis helpers for example scripts."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from pecanet.system import SystemODE, SmallSignalModel


def compute_small_signal_eigenvalues(build_models_fn, *, state_names=None, **build_kwargs):
    """Compute small-signal eigenvalues for models constructed by build_models_fn.

    Args:
        build_models_fn: Callable that returns (ControlModel, ElectricalModel).
        state_names (list[str] | None): Optional state names to constrain at steady state.
        **build_kwargs: Keyword arguments forwarded to build_models_fn.

    Returns:
        np.ndarray: Eigenvalues of the linearized system matrix.
    """
    control_model, electrical_model = build_models_fn(**build_kwargs)
    small_signal_model = SmallSignalModel(control_model, electrical_model)
    small_signal_model.initialize()
    system_ode = small_signal_model.ode
    if not isinstance(system_ode, SystemODE):
        raise TypeError("Expected SystemODE for control/electrical small-signal model")
    source_inputs = system_ode.evaluate_sources(0.0, as_dict=True)
    operating_point = small_signal_model.find_steady_state(
        source_inputs,
        state_names=state_names,
    )
    ssm = small_signal_model.linearize(operating_point)
    return np.linalg.eigvals(ssm.A)


def plot_eigenvalue_trajectories(
    eigenvalues_by_parameter,
    parameter_values,
    parameter_label="k_P",
    title="Small-signal eigenvalue trajectories",
):
    """Plot eigenvalue locations on the complex plane across a parameter sweep."""
    parameter_values = np.asarray(parameter_values, dtype=float)
    if parameter_values.size == 0:
        raise ValueError("parameter_values is empty")
    if len(eigenvalues_by_parameter) != parameter_values.size:
        raise ValueError(
            "eigenvalues_by_parameter length must match parameter_values length"
        )

    order = np.argsort(parameter_values)
    parameter_values = parameter_values[order]
    eig_sets = [np.asarray(eigenvalues_by_parameter[idx]) for idx in order]
    if any(eigvals.size == 0 for eigvals in eig_sets):
        raise ValueError("Eigenvalue sets must be non-empty")

    sorted_sets = []
    for eigvals in eig_sets:
        # Sort to keep mode ordering consistent across the parameter sweep.
        sort_idx = np.lexsort((eigvals.imag, eigvals.real))
        sorted_sets.append(eigvals[sort_idx])

    n_modes = sorted_sets[0].size
    if any(eigvals.size != n_modes for eigvals in sorted_sets):
        raise ValueError("Eigenvalue set sizes are inconsistent across the sweep")

    eig_matrix = np.vstack([eigvals.reshape(1, -1) for eigvals in sorted_sets])
    fig, ax = plt.subplots(figsize=(7, 6))

    norm = colors.Normalize(vmin=parameter_values.min(), vmax=parameter_values.max())
    cmap = plt.get_cmap("viridis")
    for idx, param_value in enumerate(parameter_values):
        ax.scatter(
            eig_matrix[idx, :].real,
            eig_matrix[idx, :].imag,
            color=cmap(norm(param_value)),
            s=18,
            linewidths=0.0,
        )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(parameter_label)

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imag")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.show()
