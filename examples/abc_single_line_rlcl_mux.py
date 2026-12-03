"""Example VSG connected to an infinite bus through an R-L-C-L filter in the natural abc frame."""

from math import atan2, hypot, pi

import matplotlib.pyplot as plt

from pecanet.electrical import (
    Ammeter,
    Capacitor,
    Inductor,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.control import CosineSource, InPort, Mux, OutPort, ControlModel
from pecanet.engine import Engine


def build_models():
    """Build the control and electrical models for a 3-phase VSG infinite bus R-L-C-L example.

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    w_n = 50 * 2 * pi

    em = ElectricalModel(
        "elec",
        n_phases=3,
        ref_frame="natural",
        w_n=w_n,
    )
    em.add_node(0, is_ground=True)

    resistor = Resistor("R", resistance=0.14)
    v_vsg = VoltageSource("V_VSG", control_port_name="port_v_vsg")
    inductor_1 = Inductor("L1", inductance=0.01 / w_n)
    ammeter = Ammeter(name="I_VSG", control_port_name="port_i_vsg")
    capacitor = Capacitor("C_shunt", capacitance=0.2)
    voltmeter = Voltmeter(name="V_C", control_port_name="port_v_cap")
    inductor_2 = Inductor("L2", inductance=0.025 / w_n)
    v_inf = VoltageSource("V_inf", control_port_name="port_v_inf")

    em.add_component(v_vsg, [1, 0])
    em.add_component(resistor, [1, 2])
    em.add_component(inductor_1, [2, 3])
    em.add_component(ammeter, [3, 4])
    em.add_component(capacitor, [4, 0])
    em.add_component(voltmeter, [4, 0])
    em.add_component(inductor_2, [4, 5])
    em.add_component(v_inf, [5, 0])

    inf_amp = hypot(1.0, 0.2)
    inf_phi_offset = atan2(0.2, 1.0)

    cm = ControlModel("ctrl")

    # Blocks
    port_v_inf = OutPort(name="port_v_inf")
    port_v_vsg = OutPort(name="port_v_vsg")
    port_i_vsg = InPort(name="port_i_vsg")
    port_v_cap = InPort(name="port_v_cap")

    vsg_a = CosineSource(name="vsg_a", amplitude=1.0, omega=w_n, phase=0.0)
    vsg_b = CosineSource(name="vsg_b", amplitude=1.0, omega=w_n, phase=-2 * pi / 3)
    vsg_c = CosineSource(name="vsg_c", amplitude=1.0, omega=w_n, phase=2 * pi / 3)

    inf_a = CosineSource(name="inf_a", amplitude=inf_amp, omega=w_n, phase=0.0 + inf_phi_offset)
    inf_b = CosineSource(name="inf_b", amplitude=inf_amp, omega=w_n, phase=-2 * pi / 3 + inf_phi_offset)
    inf_c = CosineSource(name="inf_c", amplitude=inf_amp, omega=w_n, phase=2 * pi / 3 + inf_phi_offset)

    mux_vsg = Mux(name="mux_v_vsg", n_inports=3)
    mux_inf = Mux(name="mux_v_inf", n_inports=3)

    cm.add(
        port_v_inf,
        port_v_vsg,
        port_i_vsg,
        port_v_cap,
        vsg_a,
        vsg_b,
        vsg_c,
        inf_a,
        inf_b,
        inf_c,
        mux_vsg,
        mux_inf,
    )
    with cm:
        # Connections
        vsg_a.out[0] >> mux_vsg.inp[0]
        vsg_b.out[0] >> mux_vsg.inp[1]
        vsg_c.out[0] >> mux_vsg.inp[2]
        mux_vsg.out[0] >> port_v_vsg.inp[0]

        inf_a.out[0] >> mux_inf.inp[0]
        inf_b.out[0] >> mux_inf.inp[1]
        inf_c.out[0] >> mux_inf.inp[2]
        mux_inf.out[0] >> port_v_inf.inp[0]

    return cm, em


def plot_results(result):
    """Plot ammeter currents and capacitor voltage stacked in one figure."""
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))

    data = result.get("data")
    if data is None or data.empty:
        raise ValueError("Simulation completed without output data")
    if "t" not in data.columns:
        raise ValueError("Output data missing 't' column")

    t = data["t"].to_numpy()
    current_labels = [
        col for col in data.columns
        if col != "t" and col.startswith("port_i_")
    ]
    voltage_labels = [
        col for col in data.columns
        if col != "t" and col.startswith("port_v_")
    ]

    if not current_labels:
        raise ValueError("No ammeter outputs found in results data")
    if not voltage_labels:
        raise ValueError("No voltmeter outputs found in results data")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), squeeze=False)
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

    axes[1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def main():
    """Build models, run the VSG infinite bus simulation, print data, and plot results."""
    control_model, electrical_model = build_models()
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    result = engine.run_simulation(t_span=(0.0, 1.0))
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))
    data = result.get("data")
    if data is None:
        raise ValueError("Simulation completed without output data")
    print(data)
    plot_results(result)


if __name__ == "__main__":
    main()
