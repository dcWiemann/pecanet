"""Benchmark model 2: Diode rectifier (no control model).

This is a power electronics model with diodes, inductor, and capacitor
but no active control logic. The control model provides a simple sine
wave voltage source to drive the AC input.
"""

from math import pi

from typing import Tuple

from pecanet.electrical import (
    Ammeter,
    Capacitor,
    Diode,
    Inductor,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.control import CosineSource, OutPort, ControlModel


def build_models() -> Tuple[ControlModel, ElectricalModel]:
    """Build the diode rectifier models for benchmark.

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    # =========================================================================
    # Electrical Model: Full-bridge diode rectifier with LC filter
    # =========================================================================
    em = ElectricalModel("diode_rectifier_benchmark")

    # Define nodes
    em.add_node(0, is_ground=True)  # Ground reference
    em.add_node(1)  # AC terminal A (positive half-cycle)
    em.add_node(2)  # AC terminal B (negative half-cycle)
    em.add_node(3)  # Bridge positive output (before filter)
    em.add_node(4)  # Filtered DC+ (after inductor)
    em.add_node(5)  # Load side (after ammeter)

    # -------------------------------------------------------------------------
    # AC Voltage Source
    # -------------------------------------------------------------------------
    # Controlled voltage source driven by sine wave from control model
    v_ac = VoltageSource(name="V_ac", control_port_name="Vac_port")

    # AC input voltmeter (measures input voltage)
    vm_ac = Voltmeter(name="Vm2")

    # -------------------------------------------------------------------------
    # Full-Bridge Diode Rectifier
    # -------------------------------------------------------------------------
    # D1 and D2: upper diodes (conduct during positive half-cycle)
    # D3 and D4: lower diodes (conduct during negative half-cycle)
    d1 = Diode(name="D1")  # AC terminal A to DC+
    d2 = Diode(name="D2")  # AC terminal B to DC+
    d3 = Diode(name="D3")  # Ground to AC terminal A
    d4 = Diode(name="D4")  # Ground to AC terminal B

    # -------------------------------------------------------------------------
    # LC Filter and Load
    # -------------------------------------------------------------------------
    l1 = Inductor(name="L1", inductance=0.0023)  # Filter inductor
    r1 = Resistor(name="R1", resistance=1000.0)  # Snubber/damping resistor
    c1 = Capacitor(name="C1", capacitance=1e-2)  # Filter capacitor
    am = Ammeter(name="Am1")  # Output current measurement
    vm_dc = Voltmeter(name="Vm1")  # DC output voltage measurement

    # -------------------------------------------------------------------------
    # Circuit Wiring
    # -------------------------------------------------------------------------
    # AC source and input measurement
    em.add_component(v_ac, p=1, n=2)
    em.add_component(vm_ac, p=1, n=2)

    # Full-bridge diode configuration
    em.add_component(d1, p=1, n=3)  # D1: node 1 -> node 3
    em.add_component(d2, p=2, n=3)  # D2: node 2 -> node 3
    em.add_component(d3, p=0, n=1)  # D3: ground -> node 1
    em.add_component(d4, p=0, n=2)  # D4: ground -> node 2

    # Filter and load
    em.add_component(l1, p=3, n=4)  # Filter inductor
    em.add_component(r1, p=3, n=0)  # Damping resistor to ground
    em.add_component(am, p=4, n=5)  # Ammeter
    em.add_component(c1, p=5, n=0)  # Filter capacitor to ground
    em.add_component(vm_dc, p=5, n=0)  # DC voltmeter to ground

    # =========================================================================
    # Control Model: Simple sine wave source for AC voltage
    # =========================================================================
    cm = ControlModel("diode_rectifier_control")

    with cm:
        # ---------------------------------------------------------------------
        # Cosine Source Generator
        # ---------------------------------------------------------------------
        # Generate a 50 Hz cosine wave with 1.0 V amplitude
        # Using cosine with -pi/2 phase to match original sine behavior
        vac_source = CosineSource(
            name="Vac_source",
            amplitude=1.0,
            omega=50.0 * 2 * pi,  # 50 Hz in rad/s
            phase=-pi / 2,  # -90 deg to match sin(wt) = cos(wt - pi/2)
        )

        # Output port to electrical model voltage source
        vac_port = OutPort(name="Vac_port")

        # ---------------------------------------------------------------------
        # Connections
        # ---------------------------------------------------------------------
        # Connect cosine source output to voltage source port
        vac_source.out[0] >> vac_port.inp[0]

    return cm, em
