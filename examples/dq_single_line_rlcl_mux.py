"""Example VSG connected to an infinite bus through an R-L-C-L filter in the synchronous d-q frame."""

from math import pi

import matplotlib.pyplot as plt
import numpy as np

from pecanet.electrical import (
    Ammeter,
    DQCapacitor,
    DQInductor,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.control import Constant, Gain, InPort, Mux, OutPort, Product, Sum, ControlModel
from pecanet.engine import Engine


def build_models():
    """Build the control and electrical models for a VSG infinite bus R-L-C-L example."""
    w_n = 50 * 2 * pi

    em = ElectricalModel(
        "elec",
        n_phases=2,
        ref_frame="synchronous",
        w_n=w_n,
    )
    em.add_node(0, is_ground=True)

    resistor = Resistor("R", resistance=0.14)
    v_vsg = VoltageSource("V_VSG", control_port_name="port_v_vsg")
    inductor_1 = DQInductor("L1", inductance=0.01 / w_n)
    ammeter = Ammeter(name="I_VSG", control_port_name="port_i_vsg")
    capacitor = DQCapacitor("C_shunt", capacitance=0.2)
    voltmeter = Voltmeter(name="V_C", control_port_name="port_v_cap")
    inductor_2 = DQInductor("L2", inductance=0.025 / w_n)
    v_inf = VoltageSource("V_inf", control_port_name="port_v_inf")

    em.add_component(v_vsg, [1, 0])
    em.add_component(resistor, [1, 2])
    em.add_component(inductor_1, [2, 3])
    em.add_component(ammeter, [3, 4])
    em.add_component(capacitor, [4, 0])
    em.add_component(voltmeter, [4, 0])
    em.add_component(inductor_2, [4, 5])
    em.add_component(v_inf, [5, 0])

    # Parameters
    # Base values
    S_n_VA  = 5e6
    V_n_V   = 110e3
    I_n_A   = S_n_VA/3/V_n_V # per line
    Z_n_ohm = V_n_V/I_n_A # per line

    # --- % Grid parameters % --- %
    scr         = 1 # short circuit ratio
    X_to_R      = 8 # X/R ratio grid
    Z_scr_ohm   = V_n_V**2/(scr*S_n_VA/3)
    Z_scr_pu    = Z_scr_ohm/Z_n_ohm

    Z_g_pu  	= Z_scr_pu
    R_g_pu  	= np.sqrt(Z_g_pu**2/(1+X_to_R**2))
    X_g_pu  	= R_g_pu*X_to_R
    L_g_pu  	= X_g_pu/w_n

    # % --- % DUT parameters % --- %
    # DC-Link
    C_dc 		= 0.1

    # GFM control
    dFact = 1 # scaling factor for damping coefficient
    jFact = 1 # scaling factor for inertia coefficient
    k_dc_P = 1
    k_dc_I = 0
    D = dFact*1/(0.05*w_n**2) # damping vsg
    tau_f = 2e-3 # time constant VSG
    J = jFact/dFact*D*tau_f # inertia VSG

    # % Q/V Droop
    k_Q = 0.1/1 # delta V_d/Q

    # Output impedance
    L_f = 0.01/w_n # Filter X_f = 1% Z_base
    R_v = 1 # virtual resistance

    cm = ControlModel("ctrl")

    # Blocks
    port_v_inf = OutPort(name="port_v_inf")
    port_v_vsg = OutPort(name="port_v_vsg")
    port_i_vsg = InPort(name="port_i_vsg")
    port_v_cap = InPort(name="port_v_cap")

    const_v_vsg_d = Constant(name="const_v_vsg_d", value=1.0)
    const_v_vsg_q = Constant(name="const_v_vsg_q", value=0.0)
    const_v_inf_d = Constant(name="const_v_inf_d", value=1.0)
    const_v_inf_q = Constant(name="const_v_inf_q", value=0.2)
    mux_v_vsg = Mux(name="mux_v_vsg", n_inports=2)
    mux_v_inf = Mux(name="mux_v_inf", n_inports=2)
    prod_p = Product(name="prod_P", n_inports=2)
    sum_p = Sum(name="sum_P", signs='+', n_inports=1)
    gain_p = Gain(name="gain_P", gain=3/2)
    out_p = OutPort(name="out_p", is_system_output=True)

    sum_drp = Sum(name="sum_drp", signs='+-', n_inports=2)
    gain_drp = Gain(name="gain_drp", gain=0.1)
    sum_w_ff_drp = Sum(name="sum_w_ff_drp", signs='++', n_inports=2)
    out_drp = OutPort(name="out_drp", is_system_output=True)

    cm.add(
        port_v_inf,
        port_v_vsg,
        port_i_vsg,
        port_v_cap,
        const_v_vsg_d,
        const_v_vsg_q,
        const_v_inf_d,
        const_v_inf_q,
        mux_v_vsg,
        mux_v_inf,
        prod_p,
        sum_p,
        gain_p,
        out_p,
    )
    with cm:
        # Connections
        const_v_vsg_d.out[0] >> mux_v_vsg.inp[0]
        const_v_vsg_q.out[0] >> mux_v_vsg.inp[1]
        mux_v_vsg.out[0] >> port_v_vsg.inp[0]

        const_v_inf_d.out[0] >> mux_v_inf.inp[0]
        const_v_inf_q.out[0] >> mux_v_inf.inp[1]
        mux_v_inf.out[0] >> port_v_inf.inp[0]

        port_v_cap.out[0] >> prod_p.inp[0]
        port_i_vsg.out[0] >> prod_p.inp[1]

        prod_p.out[0] >> sum_p.inp[0]
        sum_p.out[0] >> gain_p.inp[0]
        gain_p.out[0] >> out_p.inp[0]

    return cm, em


def plot_results(result, engine):
    """Plot ammeter currents, capacitor voltage, and power P (out_p) stacked in one figure."""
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
    current_labels = [
        col for col in data.columns
        if col not in out_p_labels and col != "t" and col.startswith("port_i_")
    ]
    voltage_labels = [
        col for col in data.columns
        if col not in out_p_labels and col != "t" and col.startswith("port_v_")
    ]

    if not current_labels:
        raise ValueError("No ammeter outputs found in results data")
    if not voltage_labels:
        raise ValueError("No voltmeter outputs found in results data")
    if not out_p_labels:
        raise ValueError("No out_p outputs found in results data")

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), squeeze=False)
    axes = axes.flatten()

    for label in current_labels:
        axes[0].plot(t, data[label], label=label)
    axes[0].set_ylabel("Ammeter current")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for label in voltage_labels:
        axes[1].plot(t, data[label], label=label)
    axes[1].set_ylabel("Capacitor voltage")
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


def main():
    """Build models, run the VSG infinite bus simulation, print data, and plot results."""
    control_model, electrical_model = build_models()
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    result = engine.run_simulation(t_span=(0.0, 1))
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))
    data = result.get("data")
    if data is None:
        raise ValueError("Simulation completed without output data")
    print(data)
    plot_results(result, engine)


if __name__ == "__main__":
    main()
