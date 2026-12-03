"""Example VSG connected to an infinite bus with local dq frames, VSG dynamics,
and a DC-link voltage PI controller."""

from math import pi, sqrt
import logging
import time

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
    Sum,
    ControlModel,
)
from pecanet.engine import Engine
from pecanet.system import SmallSignalModel
import small_signal_utils as ssu

# set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_models():
    """Build the control and electrical models for a VSG infinite bus example with VSG dynamics,
    delta-frequency angle tracking, global-frame power computation, and DC-link voltage control.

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
    C_dc = 1

    # GFM control
    dFact = 1  # scaling factor for damping coefficient
    jFact = 1  # scaling factor for inertia coefficient
    k_dc_P = 1
    k_dc_I = 0.5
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

    resistor = Resistor("R", resistance=(R_g_pu+R_v)/10)
    v_vsg = VoltageSource("V_VSG", control_port_name="port_v_vsg")
    inductor = DQInductor("L", inductance=(L_g_pu+L_f)/10)
    ammeter = Ammeter(name="I_VSG", control_port_name="port_i_vsg")
    v_inf = VoltageSource("V_inf", control_port_name="port_v_inf")

    em.add_component(v_vsg, [1, 0])
    em.add_component(resistor, [1, 2])
    em.add_component(inductor, [2, 3])
    em.add_component(ammeter, [3, 4])
    em.add_component(v_inf, [4, 0])

    cm = ControlModel("ctrl")
    with cm:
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
        cos_delta = Cos(name="cos_delta")
        sin_delta = Sin(name="sin_delta")
        cos_vsg = Cos(name="cos_vsg")
        sin_vsg = Sin(name="sin_vsg")

        sum_p_ref = Sum(name="sum_p_ref", signs="+-+", n_inports=3)
        gain_inv_w = Gain(name="gain_inv_w", gain=1 / w_n)
        gain_damp = Gain(name="gain_damp", gain=D)
        sum_T_vsg = Sum(name="sum_T_vsg", signs="++", n_inports=2)
        gain_inv_j = Gain(name="gain_inv_j", gain=1 / J)
        integ_dwdt_vsg = Integrator(name="integ_dwdt_vsg", x_init=w_n)
        sum_w_vsg = Sum(name="sum_w_vsg", signs="+-", n_inports=2)
        const_p_ref = Constant(name="const_p_ref", value=1.0)
        gain_inv_c_dc = Gain(name="gain_inv_c_dc", gain=1 / C_dc)
        integ_v_dc2 = Integrator(name="integ_v_dc2", x_init=1.0)
        const_v_dc_n2 = Constant(name="const_v_dc_n2", value=1.0)
        sum_vdc_err = Sum(name="sum_vdc_err", signs="+-", n_inports=2)
        gain_dc_p = Gain(name="gain_dc_p", gain=k_dc_P)
        integ_vdc_err = Integrator(name="integ_vdc_err", x_init=0.0)
        gain_dc_i = Gain(name="gain_dc_i", gain=k_dc_I)
        sum_dc_pi = Sum(name="sum_dc_pi", signs="++", n_inports=2)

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
        out_v_dc2 = OutPort(name="out_v_dc2", is_system_output=True)
        out_dc_ctrl = OutPort(name="out_dc_ctrl", is_system_output=True)

    
        # Connections
        # Infinite bus angle tracking for global-frame transformation.
        const_w_inf.out[0] >> sum_delta_w_inf.inp[0]
        const_w_g.out[0] >> sum_delta_w_inf.inp[1]
        sum_delta_w_inf.out[0] >> integ_delta_wt_inf.inp[0]
        integ_delta_wt_inf.out[0] >> cos_delta.inp[0]
        integ_delta_wt_inf.out[0] >> sin_delta.inp[0]

        # Swing equation torque balance (P_ref - P_ac)/w_n with damping.
        const_p_ref.out[0] >> sum_p_ref.inp[0]
        gain_p.out[0] >> sum_p_ref.inp[1]
        sum_p_ref.out[0] >> gain_inv_w.inp[0] # reference torque
        gain_inv_w.out[0] >> sum_T_vsg.inp[0]

        sum_w_vsg.out[0] >> gain_damp.inp[0]
        gain_damp.out[0] >> sum_T_vsg.inp[1]

        # DC-link energy balance: d(V_dc^2)/dt = (P_ref - P_ac)/C_dc.
        sum_pDC_pAC = Sum(name="sum_pDC_pAC", signs="+-", n_inports=2)
        const_p_ref.out[0] >> sum_pDC_pAC.inp[0]
        gain_p.out[0] >> sum_pDC_pAC.inp[1]
        sum_pDC_pAC.out[0] >> gain_inv_c_dc.inp[0]
        gain_inv_c_dc.out[0] >> integ_v_dc2.inp[0]
        integ_v_dc2.out[0] >> out_v_dc2.inp[0]
        integ_v_dc2.out[0] >> sum_vdc_err.inp[0]
        const_v_dc_n2.out[0] >> sum_vdc_err.inp[1]
        sum_vdc_err.out[0] >> gain_dc_p.inp[0]
        sum_vdc_err.out[0] >> integ_vdc_err.inp[0]
        integ_vdc_err.out[0] >> gain_dc_i.inp[0]
        gain_dc_p.out[0] >> sum_dc_pi.inp[0]
        gain_dc_i.out[0] >> sum_dc_pi.inp[1]
        sum_dc_pi.out[0] >> out_dc_ctrl.inp[0]
        sum_dc_pi.out[0] >> sum_p_ref.inp[2] # add DC control action to VSG frequency reference for power modulation

        # Swing equation integration to obtain VSG frequency.
        sum_T_vsg.out[0] >> gain_inv_j.inp[0]
        gain_inv_j.out[0] >> integ_dwdt_vsg.inp[0]
        integ_dwdt_vsg.out[0] >> out_w_vsg.inp[0]
        const_w_g.out[0] >> sum_w_vsg.inp[0] # w_g - w_vsg for damping term
        integ_dwdt_vsg.out[0] >> sum_w_vsg.inp[1]
        
        # VSG angle tracking for dq-to-global transforms.
        integ_dwdt_vsg.out[0] >> sum_delta_w_vsg.inp[0] # w_vsg - w_g for frame transformation
        const_w_g.out[0] >> sum_delta_w_vsg.inp[1]
        
        sum_delta_w_vsg.out[0] >> integ_delta_wt_vsg.inp[0] # angle tracking to convert to global frame

        integ_delta_wt_vsg.out[0] >> cos_vsg.inp[0]
        integ_delta_wt_vsg.out[0] >> sin_vsg.inp[0]

        # Infinite bus dq setpoint rotated into global frame.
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

        # VSG dq setpoint rotated into global frame.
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

        # Compute active power P_ac using v_dq setpoint and measured i_dq in dq frame.
        mux_v_vsg.out[0] >> prod_p.inp[0]
        port_i_vsg.out[0] >> prod_p.inp[1]

        prod_p.out[0] >> sum_p.inp[0]
        sum_p.out[0] >> gain_p.inp[0]
        gain_p.out[0] >> out_p.inp[0]

    return cm, em


def plot_results(result, engine):
    """Plot VSG frequency, i_dq currents, power P, DC-link voltage, and PI output."""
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
    out_v_dc2_labels = [
        col for col in data.columns
        if isinstance(col, str)
        and (col.lower() == "out_v_dc2" or col.lower().startswith("out_v_dc2__"))
    ]
    out_dc_ctrl_labels = [
        col for col in data.columns
        if isinstance(col, str)
        and (col.lower() == "out_dc_ctrl" or col.lower().startswith("out_dc_ctrl__"))
    ]
    ammeter_labels = [
        col for col in data.columns
        if col not in out_p_labels
        and col not in out_w_vsg_labels
        and col not in out_v_dc2_labels
        and col not in out_dc_ctrl_labels
        and col != "t"
    ]

    if not ammeter_labels:
        raise ValueError("No ammeter outputs found in results data")
    if not out_p_labels:
        raise ValueError("No out_p outputs found in results data")
    if not out_w_vsg_labels:
        raise ValueError("No out_w_vsg outputs found in results data")
    if not out_v_dc2_labels:
        raise ValueError("No out_v_dc2 outputs found in results data")
    if not out_dc_ctrl_labels:
        raise ValueError("No out_dc_ctrl outputs found in results data")

    fig, axes = plt.subplots(5, 1, figsize=(10, 10), squeeze=False)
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

    for label in out_v_dc2_labels:
        axes[3].plot(t, data[label], label=label)
    axes[3].set_ylabel("V_dc^2")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend()

    for label in out_dc_ctrl_labels:
        axes[4].plot(t, data[label], label=label)
    axes[4].set_ylabel("DC link PI output")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend()

    axes[4].set_xlabel("Time (s)")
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
    """Build models, find a single operating point, then sweep C_dc and plot eigenvalue trajectories."""
    control_model, electrical_model = build_models()
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    log_debug_info(control_model, engine)

    start_time = time.perf_counter()
    result = engine.run_simulation(t_span=(0.0, 0.1))
    elapsed_time = time.perf_counter() - start_time
    logging.info("Simulation wall time: %.4f seconds", elapsed_time)
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))
    data = result.get("data")
    if data is None:
        raise ValueError("Simulation completed without output data")
    plot_results(result, engine)

    small_signal_model = SmallSignalModel(control_model, electrical_model)
    small_signal_model.initialize()
    source_inputs = small_signal_model.ode.evaluate_sources(0.0, as_dict=True)
    logging.info("Small-signal model source inputs at t=0: %s", source_inputs)
    op = small_signal_model.find_steady_state(source_inputs)
    logging.info("Small-signal model operating point: \n\n%s\n", op)

    gain_inv_c_dc = next(b for b in control_model.blocks.items if b.name == "gain_inv_c_dc")

    C_dc_values = np.linspace(0.02, 1, 10).tolist()
    eigenvalues_by_parameter = []
    for C_dc in C_dc_values:
        gain_inv_c_dc.gain = 1 / C_dc
        ssm = small_signal_model.linearize(op)
        eigenvalues_by_parameter.append(np.linalg.eigvals(ssm.A))
        logging.info("C_dc=%.4g  eigenvalues: %s", C_dc, eigenvalues_by_parameter[-1])

    ssu.plot_eigenvalue_trajectories(
        eigenvalues_by_parameter,
        C_dc_values,
        parameter_label="C_dc",
        title="VSG eigenvalue trajectory vs C_dc",
    )

if __name__ == "__main__":
    main()
