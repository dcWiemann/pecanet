"""Example droop-controlled source connected to an infinite bus with local dq frames and a phase jump."""

import logging
from math import pi, sqrt

import matplotlib.pyplot as plt
import numpy as np

from pecanet.electrical import Ammeter, DQInductor, Resistor, VoltageSource, ElectricalModel
from pecanet.control import (
    Constant,
    Cos,
    Gain,
    InPort,
    Integrator,
    Mux,
    OutPort,
    Product,
    Sin,
    Step,
    Sum,
    ControlModel,
)
from pecanet.engine import Engine
from pecanet.system import SmallSignalModel

from small_signal_utils import (
    compute_small_signal_eigenvalues,
    plot_eigenvalue_trajectories,
)

# set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_models(k_p=None):
    """Build the control and electrical models for a droop-controlled infinite bus example with
    global-frame power computation and a VSG frequency system output.

    Args:
        k_p (float | None): Droop gain k_P. Defaults to 0.1 * w_n when None.

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    w_n = 50 * 2 * pi

    # Parameters
    # Base values
    S_n_VA = 5e6
    V_n_V = 110e3
    I_n_A = S_n_VA / 3 / V_n_V  # per line
    Z_n_ohm = V_n_V / I_n_A  # per line

    # --- % Grid parameters % --- %
    scr = 1  # short circuit ratio
    X_to_R = 8  # X/R ratio grid
    Z_scr_ohm = V_n_V**2 / (scr * S_n_VA / 3)
    Z_scr_pu = Z_scr_ohm / Z_n_ohm

    Z_g_pu = Z_scr_pu
    R_g_pu = np.sqrt(Z_g_pu**2 / (1 + X_to_R**2))
    X_g_pu = R_g_pu * X_to_R
    L_g_pu = X_g_pu / w_n

    # % --- % DUT parameters % --- %
    # DC-Link
    C_dc = 0.1

    # Droop control
    if k_p is None:
        k_p = 0.1 * w_n / 1

    # % Q/V Droop
    k_Q = 0.1 / 1  # delta V_d/Q

    # Output impedance
    L_f = 0.01 / w_n  # Filter X_f = 1% Z_base
    R_v = 1  # virtual resistance

    em = ElectricalModel(
        "elec",
        n_phases=2,
        ref_frame="synchronous",
        w_n=w_n,
    )
    em.add_node(0, is_ground=True)

    resistor = Resistor("R", resistance=(R_g_pu+R_v)/5)
    v_vsg = VoltageSource("V_VSG", control_port_name="port_v_vsg")
    inductor = DQInductor("L", inductance=(L_g_pu+L_f)/5)
    ammeter = Ammeter(name="I_VSG", control_port_name="port_i_vsg")
    v_inf = VoltageSource("V_inf", control_port_name="port_v_inf")

    em.add_component(v_vsg, [1, 0])
    em.add_component(resistor, [1, 2])
    em.add_component(inductor, [2, 3])
    em.add_component(ammeter, [3, 4])
    em.add_component(v_inf, [4, 0])

    cm = ControlModel("ctrl")

    # Blocks
    port_v_inf = OutPort(name="port_v_inf")
    port_v_vsg = OutPort(name="port_v_vsg")
    port_i_vsg = InPort(name="port_i_vsg")

    const_v_vsg_d = Constant(name="const_v_vsg_d", value=sqrt(2))
    const_v_vsg_q = Constant(name="const_v_vsg_q", value=0.0)
    const_v_inf_d = Constant(name="const_v_inf_d", value=sqrt(2))
    const_v_inf_q = Constant(name="const_v_inf_q", value=0.0)

    const_w_g = Constant(name="const_w_g", value=w_n) # reference frequency for global frame
    const_w_inf = Constant(name="const_w_inf", value=w_n) # frequency of infinite bus
    sum_delta_w_inf = Sum(name="sum_delta_w_inf", signs="+-", n_inports=2) # sum of frequency deviation of inf bus to global frame
    sum_delta_w_vsg = Sum(name="sum_delta_w_vsg", signs="+-", n_inports=2) # sum of frequency deviation of vsg to global frame
    integ_delta_wt_inf = Integrator(name="wt_inf", x_init=0.0) # infinite bus angle difference to global frame
    integ_delta_wt_vsg = Integrator(name="wt_vsg", x_init=0.0) # VSG angle difference to global frame
    step_wt_inf = Step(name="step_wt_inf", t0=0.05, initial_value=0.0, final_value=pi / 12)
    sum_step_wt_inf = Sum(name="sum_step_wt_inf", signs="++", n_inports=2)
    cos_delta = Cos(name="cos_delta")
    sin_delta = Sin(name="sin_delta")
    cos_vsg = Cos(name="cos_vsg")
    sin_vsg = Sin(name="sin_vsg")

    sum_p_ref = Sum(name="sum_p_ref", signs="+-", n_inports=2)
    gain_k_p = Gain(name="gain_k_p", gain=k_p)
    sum_w_vsg = Sum(name="sum_w_vsg", signs="++", n_inports=2)
    const_p_ref = Constant(name="const_p_ref", value=1.0)

    prod_vd_cos = Product(name="prod_vd_cos", n_inports=2)
    prod_vq_sin = Product(name="prod_vq_sin", n_inports=2)
    sum_vd_global = Sum(name="sum_vd_global", signs="+-", n_inports=2)

    prod_vd_sin = Product(name="prod_vd_sin", n_inports=2)
    prod_vq_cos = Product(name="prod_vq_cos", n_inports=2)
    sum_vq_global = Sum(name="sum_vq_global", signs="++", n_inports=2)

    prod_vsg_vd_cos = Product(name="prod_vsg_vd_cos", n_inports=2)
    prod_vsg_vq_sin = Product(name="prod_vsg_vq_sin", n_inports=2)
    sum_vsg_vd_global = Sum(name="sum_vsg_vd_global", signs="+-", n_inports=2)

    prod_vsg_vd_sin = Product(name="prod_vsg_vd_sin", n_inports=2)
    prod_vsg_vq_cos = Product(name="prod_vsg_vq_cos", n_inports=2)
    sum_vsg_vq_global = Sum(name="sum_vsg_vq_global", signs="++", n_inports=2)

    mux_v_inf = Mux(name="mux_v_inf", n_inports=2)
    mux_v_vsg = Mux(name="mux_v_vsg", n_inports=2)

    prod_p = Product(name="prod_P", n_inports=2)
    sum_p = Sum(name="sum_P", signs="+", n_inports=1)
    gain_p = Gain(name="gain_P", gain=3 / 2)
    out_p = OutPort(name="out_p", is_system_output=True)
    out_w_vsg = OutPort(name="out_w_vsg", is_system_output=True)

    cm.add(
        port_v_inf,
        port_v_vsg,
        port_i_vsg,
        const_v_vsg_d,
        const_v_vsg_q,
        const_v_inf_d,
        const_v_inf_q,
        const_w_g,
        const_w_inf,
        integ_delta_wt_inf,
        integ_delta_wt_vsg,
        step_wt_inf,
        sum_step_wt_inf,
        cos_delta,
        sin_delta,
        cos_vsg,
        sin_vsg,
        sum_p_ref,
        gain_k_p,
        sum_w_vsg,
        sum_delta_w_vsg,
        sum_delta_w_inf,
        const_p_ref,
        prod_vd_cos,
        prod_vq_sin,
        sum_vd_global,
        prod_vd_sin,
        prod_vq_cos,
        sum_vq_global,
        prod_vsg_vd_cos,
        prod_vsg_vq_sin,
        sum_vsg_vd_global,
        prod_vsg_vd_sin,
        prod_vsg_vq_cos,
        sum_vsg_vq_global,
        mux_v_inf,
        mux_v_vsg,
        prod_p,
        sum_p,
        gain_p,
        out_p,
        out_w_vsg,
    )
    with cm:
        # Connections
        
        # infinite bus frequency with step change
        const_w_inf.out[0] >> sum_delta_w_inf.inp[0]
        const_w_g.out[0] >> sum_delta_w_inf.inp[1]
        sum_delta_w_inf.out[0] >> integ_delta_wt_inf.inp[0]
        integ_delta_wt_inf.out[0] >> sum_step_wt_inf.inp[0]
        step_wt_inf.out[0] >> sum_step_wt_inf.inp[1]
        sum_step_wt_inf.out[0] >> cos_delta.inp[0]
        sum_step_wt_inf.out[0] >> sin_delta.inp[0]

        # Droop control for VSG frequency
        const_p_ref.out[0] >> sum_p_ref.inp[0]
        gain_p.out[0] >> sum_p_ref.inp[1]
        sum_p_ref.out[0] >> gain_k_p.inp[0]
        gain_k_p.out[0] >> sum_w_vsg.inp[0]
        const_w_g.out[0] >> sum_w_vsg.inp[1]
        sum_w_vsg.out[0] >> out_w_vsg.inp[0] # output VSG frequency for monitoring
        sum_w_vsg.out[0] >> sum_delta_w_vsg.inp[0] # frequency deviation of VSG to global frame
        const_w_g.out[0] >> sum_delta_w_vsg.inp[1]
        
        sum_delta_w_vsg.out[0] >> integ_delta_wt_vsg.inp[0]

        integ_delta_wt_vsg.out[0] >> cos_vsg.inp[0]
        integ_delta_wt_vsg.out[0] >> sin_vsg.inp[0]

        const_v_inf_d.out[0] >> prod_vd_cos.inp[0]
        cos_delta.out[0] >> prod_vd_cos.inp[1]
        const_v_inf_q.out[0] >> prod_vq_sin.inp[0]
        sin_delta.out[0] >> prod_vq_sin.inp[1]
        prod_vd_cos.out[0] >> sum_vd_global.inp[0]
        prod_vq_sin.out[0] >> sum_vd_global.inp[1]

        const_v_inf_d.out[0] >> prod_vd_sin.inp[0]
        sin_delta.out[0] >> prod_vd_sin.inp[1]
        const_v_inf_q.out[0] >> prod_vq_cos.inp[0]
        cos_delta.out[0] >> prod_vq_cos.inp[1]
        prod_vd_sin.out[0] >> sum_vq_global.inp[0]
        prod_vq_cos.out[0] >> sum_vq_global.inp[1]

        sum_vd_global.out[0] >> mux_v_inf.inp[0]
        sum_vq_global.out[0] >> mux_v_inf.inp[1]
        mux_v_inf.out[0] >> port_v_inf.inp[0]

        const_v_vsg_d.out[0] >> prod_vsg_vd_cos.inp[0]
        cos_vsg.out[0] >> prod_vsg_vd_cos.inp[1]
        const_v_vsg_q.out[0] >> prod_vsg_vq_sin.inp[0]
        sin_vsg.out[0] >> prod_vsg_vq_sin.inp[1]
        prod_vsg_vd_cos.out[0] >> sum_vsg_vd_global.inp[0]
        prod_vsg_vq_sin.out[0] >> sum_vsg_vd_global.inp[1]

        const_v_vsg_d.out[0] >> prod_vsg_vd_sin.inp[0]
        sin_vsg.out[0] >> prod_vsg_vd_sin.inp[1]
        const_v_vsg_q.out[0] >> prod_vsg_vq_cos.inp[0]
        cos_vsg.out[0] >> prod_vsg_vq_cos.inp[1]
        prod_vsg_vd_sin.out[0] >> sum_vsg_vq_global.inp[0]
        prod_vsg_vq_cos.out[0] >> sum_vsg_vq_global.inp[1]

        sum_vsg_vd_global.out[0] >> mux_v_vsg.inp[0]
        sum_vsg_vq_global.out[0] >> mux_v_vsg.inp[1]
        mux_v_vsg.out[0] >> port_v_vsg.inp[0]

        # Compute power using global v_dq setpoint and measured i_dq in global frame.
        mux_v_vsg.out[0] >> prod_p.inp[0]
        port_i_vsg.out[0] >> prod_p.inp[1]

        prod_p.out[0] >> sum_p.inp[0]
        sum_p.out[0] >> gain_p.inp[0]
        gain_p.out[0] >> out_p.inp[0]

    return cm, em


def plot_results(result, engine):
    """Plot ammeter currents, power P, and VSG frequency stacked in one figure."""
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))

    data = result.get("data")
    if data is None or data.empty:
        raise ValueError("Simulation completed without output data")
    if "t" not in data.columns:
        raise ValueError("Output data missing 't' column")

    t = data["t"].to_numpy()
    out_p_labels = [
        col for col in data.columns
        if isinstance(col, str)
        and (col.lower() == "out_p" or col.lower().startswith("out_p__"))
    ]
    out_w_vsg_labels = [
        col for col in data.columns
        if isinstance(col, str)
        and (col.lower() == "out_w_vsg" or col.lower().startswith("out_w_vsg__"))
    ]
    ammeter_labels = [
        col for col in data.columns
        if col not in out_p_labels and col not in out_w_vsg_labels and col != "t"
    ]

    if not ammeter_labels:
        raise ValueError("No ammeter outputs found in results data")
    if not out_p_labels:
        raise ValueError("No out_p outputs found in results data")
    if not out_w_vsg_labels:
        raise ValueError("No out_w_vsg outputs found in results data")

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), squeeze=False)
    axes = axes.flatten()

    for label in ammeter_labels:
        axes[0].plot(t, data[label], label=label)
    axes[0].set_ylabel("Ammeter current")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for label in out_p_labels:
        axes[1].plot(t, data[label], label=label)
    axes[1].set_ylabel("Power P")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for label in out_w_vsg_labels:
        axes[2].plot(t, data[label], label=label)
    axes[2].set_ylabel("VSG frequency")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    axes[2].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def plot_eigenvalues(eigenvalues, title="Small-signal eigenvalues"):
    """Plot eigenvalues on the complex plane."""
    eigvals = np.asarray(eigenvalues)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(eigvals.real, eigvals.imag, marker="x", color="tab:blue")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imag")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.show()

def log_debug_info(control_model, engine):
    """Log the control block IO shapes and the SystemODE IO system for troubleshooting."""
    logging.debug("Control block IO shapes:")
    for block in control_model.blocks.items:
        sim_info = getattr(block, "sim_info", None)
        if sim_info is None:
            logging.debug("  %s: sim_info=None", block.name)
            continue
        logging.debug(
            "  %s: inport_shapes=%s outport_shapes=%s",
            block.name,
            sim_info.inport_shapes,
            sim_info.outport_shapes,
        )

    logging.debug("Control inports: %s", [port.name for port in control_model.blocks.inports])
    logging.debug("Control outports: %s", [port.name for port in control_model.blocks.outports])

    logging.debug("Electrical input ports: %s", getattr(engine, "_elec_input_port_names", None))
    logging.debug("Electrical ports: %s", getattr(engine, "_elec_port_names", None))

    system_ode = getattr(engine, "system_ode", None)
    io_system = getattr(system_ode, "io_system", None) if system_ode is not None else None
    if io_system is None:
        logging.debug("SystemODE IO system is not available yet")
        return

    logging.debug(
        "SystemODE IO system: ninputs=%s noutputs=%s nstates=%s",
        getattr(io_system, "ninputs", None),
        getattr(io_system, "noutputs", None),
        getattr(io_system, "nstates", None),
    )
    logging.debug("SystemODE IO input labels: %s", getattr(io_system, "input_labels", None))
    logging.debug("SystemODE IO output labels: %s", getattr(io_system, "output_labels", None))
    logging.debug("SystemODE IO state labels: %s", getattr(io_system, "state_labels", None))


def main():
    """Build models, run the droop-controlled simulation, and plot eigenvalue trajectories."""
    w_n = 50 * 2 * pi
    base_k_p = 0.1 * w_n

    control_model, electrical_model = build_models(k_p=base_k_p)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    log_debug_info(control_model, engine)

    result = engine.run_simulation(t_span=(0.0, 0.1))
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))
    data = result.get("data")
    if data is None:
        raise ValueError("Simulation completed without output data")
    print(data)
    plot_results(result, engine)

    ssm = SmallSignalModel(control_model, electrical_model)
    ssm.initialize()
    input_values = ssm.ode.evaluate_sources(0.0, as_dict=True)
    op = ssm.find_steady_state(input_values)
    logging.info("Operating point:\n%s", op)
    statespace = ssm.linearize(op)
    eigenvalues = np.linalg.eigvals(statespace.A)
    plot_eigenvalues(eigenvalues, title="Droop small-signal eigenvalues")

    # k_p_values = w_n * np.linspace(0.05, 0.2, 7)
    # eigenvalues_by_kp = [
    #     compute_small_signal_eigenvalues(build_models, k_p=k_p) for k_p in k_p_values
    # ]
    # plot_eigenvalue_trajectories(
    #     eigenvalues_by_kp,
    #     k_p_values,
    #     parameter_label="k_P",
    #     title="Droop small-signal eigenvalue trajectories vs k_P",
    # )

if __name__ == "__main__":
    main()
