"""Example VSG connected to an infinite bus with local dq frames, a phase jump, and VSG dynamics."""

from math import pi, sqrt
import logging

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

# set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_models():
    """Build the control and electrical models for a VSG infinite bus example with VSG dynamics,
    delta-frequency angle tracking, and global-frame power computation.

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

    # GFM control
    dFact = 1  # scaling factor for damping coefficient
    jFact = 1  # scaling factor for inertia coefficient
    k_dc_P = 1
    k_dc_I = 0
    D = dFact * 1 / (0.05 * w_n**2)  # damping vsg
    tau_f = 2e-3  # time constant VSG
    J = jFact / dFact * D * tau_f  # inertia VSG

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

    resistor = Resistor("R", resistance=R_v/10)
    v_vsg = VoltageSource("V_VSG", control_port_name="port_v_vsg")
    inductor = DQInductor("L", inductance=L_f/10)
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

    const_w_g = Constant(name="const_w_g", value=w_n)  # reference frequency for global frame
    const_w_inf = Constant(name="const_w_inf", value=w_n)  # frequency of infinite bus
    sum_delta_w_inf = Sum(name="sum_delta_w_inf", signs="+-", n_inports=2)
    sum_delta_w_vsg = Sum(name="sum_delta_w_vsg", signs="+-", n_inports=2)
    integ_delta_wt_inf = Integrator(name="wt_inf", x_init=0.0)
    integ_delta_wt_vsg = Integrator(name="wt_vsg", x_init=0.0)
    step_wt_inf = Step(name="step_wt_inf", t0=0.05, initial_value=0.0, final_value=pi / 8)
    sum_step_wt_inf = Sum(name="sum_step_wt_inf", signs="++", n_inports=2)
    cos_delta = Cos(name="cos_delta")
    sin_delta = Sin(name="sin_delta")
    cos_vsg = Cos(name="cos_vsg")
    sin_vsg = Sin(name="sin_vsg")

    sum_p_ref = Sum(name="sum_p_ref", signs="+-", n_inports=2)
    gain_inv_w = Gain(name="gain_inv_w", gain=1 / w_n)
    gain_damp = Gain(name="gain_damp", gain=D)
    sum_T_vsg = Sum(name="sum_T_vsg", signs="++", n_inports=2)
    gain_inv_j = Gain(name="gain_inv_j", gain=1 / J)
    integ_dwdt_vsg = Integrator(name="integ_dwdt_vsg", x_init=w_n)
    sum_w_vsg = Sum(name="sum_w_vsg", signs="+-", n_inports=2)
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
        sum_delta_w_inf,
        sum_delta_w_vsg,
        integ_delta_wt_inf,
        integ_delta_wt_vsg,
        step_wt_inf,
        sum_step_wt_inf,
        cos_delta,
        sin_delta,
        cos_vsg,
        sin_vsg,
        sum_p_ref,
        gain_inv_w,
        gain_damp,
        sum_T_vsg,
        gain_inv_j,
        integ_dwdt_vsg,
        sum_w_vsg,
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
        # Infinite bus frequency with step change.
        const_w_inf.out[0] >> sum_delta_w_inf.inp[0]
        const_w_g.out[0] >> sum_delta_w_inf.inp[1]
        sum_delta_w_inf.out[0] >> integ_delta_wt_inf.inp[0]
        integ_delta_wt_inf.out[0] >> sum_step_wt_inf.inp[0]
        step_wt_inf.out[0] >> sum_step_wt_inf.inp[1]
        sum_step_wt_inf.out[0] >> cos_delta.inp[0]
        sum_step_wt_inf.out[0] >> sin_delta.inp[0]

        const_p_ref.out[0] >> sum_p_ref.inp[0]
        gain_p.out[0] >> sum_p_ref.inp[1]
        sum_p_ref.out[0] >> gain_inv_w.inp[0] # reference torque
        gain_inv_w.out[0] >> sum_T_vsg.inp[0]

        sum_w_vsg.out[0] >> gain_damp.inp[0]
        gain_damp.out[0] >> sum_T_vsg.inp[1]
        
        sum_T_vsg.out[0] >> gain_inv_j.inp[0]
        gain_inv_j.out[0] >> integ_dwdt_vsg.inp[0]
        integ_dwdt_vsg.out[0] >> out_w_vsg.inp[0]
        const_w_g.out[0] >> sum_w_vsg.inp[0] # w_g - w_vsg for damping term
        integ_dwdt_vsg.out[0] >> sum_w_vsg.inp[1]
        
        integ_dwdt_vsg.out[0] >> sum_delta_w_vsg.inp[0] # w_vsg - w_g for frame transformation
        const_w_g.out[0] >> sum_delta_w_vsg.inp[1]
        
        sum_delta_w_vsg.out[0] >> integ_delta_wt_vsg.inp[0] # angle tracking to convert to global frame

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
    """Plot VSG frequency, i_dq currents, and power P stacked in one figure."""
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

    for label in out_w_vsg_labels:
        axes[0].plot(t, data[label], label=label)
    axes[0].set_ylabel("VSG frequency")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for label in ammeter_labels:
        axes[1].plot(t, data[label], label=label)
    axes[1].set_ylabel("i_dq current")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for label in out_p_labels:
        axes[2].plot(t, data[label], label=label)
    axes[2].set_ylabel("Power P")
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
    """Build models, initialize engine, and plot small-signal eigenvalues."""
    control_model, electrical_model = build_models()
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    log_debug_info(control_model, engine)
    
    small_signal_model = SmallSignalModel(control_model, electrical_model)
    small_signal_model.initialize()
    source_inputs = small_signal_model.ode.evaluate_sources(0.0, as_dict=True)
    logging.info("Small-signal model source inputs at t=0: %s", source_inputs)
    op_init_values = {name: 0.0 for name in small_signal_model.get_op().state_names}
    op_init_values["elec_elec__L__i_d(t)"] = -1.0 
    op_init_values["elec_elec__L__i_q(t)"] = 3.0
    operating_point = small_signal_model.find_steady_state(source_inputs)
    logging.info("Small-signal model operating point: \n\n%s\n", operating_point)
    ssm = small_signal_model.linearize(operating_point)
    logging.info("Small-signal model A matrix:\n%s", ssm.A)
    logging.info("Small-signal model B matrix:\n%s", ssm.B)
    logging.info("Small-signal model C matrix:\n%s", ssm.C)
    logging.info("Small-signal model D matrix:\n%s", ssm.D)
    eigenvalues = np.linalg.eigvals(ssm.A)
    logging.info("Small-signal model eigenvalues:\n%s", eigenvalues)
    plot_eigenvalues(eigenvalues, title="VSG small-signal eigenvalues")

    result = engine.run_simulation(t_span=(0.0, 0.1))
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))
    data = result.get("data")
    if data is None:
        raise ValueError("Simulation completed without output data")
    print(data)
    plot_results(result, engine)


if __name__ == "__main__":
    main()
