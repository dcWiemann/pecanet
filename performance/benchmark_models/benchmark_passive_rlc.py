"""Benchmark model 3: Passive electrical model (no control model).

This is a purely passive RLC network with voltage sources driven by
simple sine wave signals. Three voltage sources with different phases
create a multi-source test circuit.
"""

from math import pi

from typing import Tuple

from pecanet.electrical import (
    Ammeter,
    Capacitor,
    Inductor,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.control import CosineSource, OutPort, ControlModel


def build_models() -> Tuple[ControlModel, ElectricalModel]:
    """Build the passive RLC models for benchmark.

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    # =========================================================================
    # Electrical Model: Passive RLC network with three voltage sources
    # =========================================================================
    em = ElectricalModel("passive_rlc_benchmark")

    # -------------------------------------------------------------------------
    # Node Definitions
    # -------------------------------------------------------------------------
    em.add_node(0, is_ground=True)  # Ground reference
    em.add_node(1)  # Source V output
    em.add_node(2)  # Between R1 and L1
    em.add_node(3)  # Between L1 and R2 (also V1 connection)
    em.add_node(4)  # Between R2 and L2
    em.add_node(5)  # Between L2 and Am1 (capacitor connection)
    em.add_node(6)  # Between Am1 and R3
    em.add_node(7)  # Source V2 connection

    # -------------------------------------------------------------------------
    # Voltage Sources (controlled by sine waves from control model)
    # -------------------------------------------------------------------------
    v = VoltageSource(name="V", control_port_name="V_port")
    v1 = VoltageSource(name="V1", control_port_name="V1_port")
    v2 = VoltageSource(name="V2", control_port_name="V2_port")

    # -------------------------------------------------------------------------
    # Passive Components
    # -------------------------------------------------------------------------
    # First RL stage
    r1 = Resistor(name="R1", resistance=1.0)
    l1 = Inductor(name="L1", inductance=0.01)

    # Second RL stage
    r2 = Resistor(name="R2", resistance=1.0)
    l2 = Inductor(name="L2", inductance=0.02)

    # Filter capacitor
    c1 = Capacitor(name="C1", capacitance=1e-3)

    # Output resistor
    r3 = Resistor(name="R3", resistance=0.1)

    # -------------------------------------------------------------------------
    # Measurement Components
    # -------------------------------------------------------------------------
    vm1 = Voltmeter(name="Vm1")  # Voltage at capacitor
    am1 = Ammeter(name="Am1")  # Current through output branch

    # -------------------------------------------------------------------------
    # Circuit Wiring
    # -------------------------------------------------------------------------
    # First branch: V -> R1 -> L1 -> V1 (to ground)
    em.add_component(v, p=1, n=0)
    em.add_component(r1, p=1, n=2)
    em.add_component(l1, p=2, n=3)
    em.add_component(v1, p=3, n=0)

    # Second branch: continues from node 3 -> R2 -> L2 -> C1
    em.add_component(r2, p=3, n=4)
    em.add_component(l2, p=4, n=5)
    em.add_component(c1, p=5, n=0)

    # Measurement and output: Vm1 across C1, Am1 in series to R3 -> V2
    em.add_component(vm1, p=5, n=0)
    em.add_component(am1, p=5, n=6)
    em.add_component(r3, p=6, n=7)
    em.add_component(v2, p=7, n=0)

    # =========================================================================
    # Control Model: Three sine wave sources with different phases
    # =========================================================================
    cm = ControlModel("passive_rlc_control")

    with cm:
        # ---------------------------------------------------------------------
        # Cosine Source Generators
        # ---------------------------------------------------------------------
        # Using cosine with -pi/2 phase offset to match original sine behavior
        # sin(wt + phi) = cos(wt + phi - pi/2)

        # Source V: 1 V amplitude, 50 Hz, 0 deg phase (original sine)
        v_source = CosineSource(
            name="V_source",
            amplitude=1.0,
            omega=50.0 * 2 * pi,  # 50 Hz in rad/s
            phase=-pi / 2,  # -90 deg to match sin(wt)
        )

        # Source V1: 1 V amplitude, 50 Hz, 10 deg phase lead (original sine)
        v1_source = CosineSource(
            name="V1_source",
            amplitude=1.0,
            omega=50.0 * 2 * pi,  # 50 Hz in rad/s
            phase=10.0 * pi / 180.0 - pi / 2,  # 10 deg - 90 deg
        )

        # Source V2: 1.1 V amplitude, 50 Hz, 10 deg phase lead (original sine)
        v2_source = CosineSource(
            name="V2_source",
            amplitude=1.1,
            omega=50.0 * 2 * pi,  # 50 Hz in rad/s
            phase=10.0 * pi / 180.0 - pi / 2,  # 10 deg - 90 deg
        )

        # ---------------------------------------------------------------------
        # Output Ports (connect to electrical model voltage sources)
        # ---------------------------------------------------------------------
        v_port = OutPort(name="V_port")
        v1_port = OutPort(name="V1_port")
        v2_port = OutPort(name="V2_port")

        # ---------------------------------------------------------------------
        # Connections
        # ---------------------------------------------------------------------
        # Connect each cosine source to its corresponding voltage source port
        v_source.out[0] >> v_port.inp[0]
        v1_source.out[0] >> v1_port.inp[0]
        v2_source.out[0] >> v2_port.inp[0]

    return cm, em
