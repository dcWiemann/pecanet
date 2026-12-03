"""Example interconnection of a control model and an electrical model."""

from math import pi, sin

import matplotlib.pyplot as plt
import numpy as np

from pecanet.electrical import (
    Ammeter,
    DQInductor,
    Inductor,
    Resistor,
    VoltageSource,
    ElectricalJunction,
    ElectricalModel,
)
from pecanet.control import (
    Constant,
    Gain,
    InPort,
    OutPort,
    Product,
    Sum,
    Sin,
    Integrator,
    ControlModel,
)
from pecanet.engine import Engine
from pecanet.system import System


def build_test_system(name: str) -> System:
    """Builds a test system with a control model and an electrical model."""
    sys = System(name=name)
    
    # Electrical model
    
    # Components
    R = Resistor(name='R', resistance=1)
    L = Inductor(name='L', inductance=1)
    V1 = VoltageSource(name='V1', control_port_name='V1_port')
    V2 = VoltageSource(name='V2', control_port_name='V2_port')
    
    # Junctions
    sys.electrical_model.add_node(0, is_ground=True) # Ground node
    sys.electrical_model.add_node(1) # Junction for V1+ and R
    sys.electrical_model.add_node(2) # Junction for R and L
    sys.electrical_model.add_node(3) # Junction for L and V2+

    sys.add_component(V1, [1, 0])
    sys.add_component(R, [1, 2])
    sys.add_component(L, [2, 3])
    sys.add_component(V2, [3, 0])

    # Control model
    w_n = 2*np.pi*50
    const_w = Constant(name='const', value=w_n)
    sin1 = Sin(name='sin1')
    sin2 = Sin(name='sin2')
    sum_phi = Sum(name='sum_phi', n_inports=2, signs='+-')
    phi2 = Constant(name='phi2', value=pi/4)
    integ = Integrator(name='integ')
    V1_port = OutPort(name='V1_port')
    V2_port = OutPort(name='V2_port')
    # sys.add(const_w, sin1, integ, V1_port, V2_port)
    
    # Control connections
    # sine wave for V1, with frequency w_n
    sys.connect(const_w.outports[0], integ.inports[0])
    sys.connect(integ.outports[0], sin1.inports[0])
    sys.connect(sin1.outports[0], V1_port.inports[0])

    # sine wave for V2, with frequency w_n and phase shift phi2
    sys.connect(integ.outports[0], sum_phi.inports[0])
    sys.connect(phi2.outports[0], sum_phi.inports[1])
    sys.connect(sum_phi.outports[0], sin2.inports[0])
    sys.connect(sin2.outports[0], V2_port.inports[0])

    return sys


def main():
    """Build models, run the VSG infinite bus simulation, and plot results."""
    sys = build_test_system('sys')
    em = sys.electrical_model
    cm = sys.control_model
    engine = Engine(em, cm)
    engine.initialize()
    result = engine.run_simulation(t_span=(0.0, 0.1))

if __name__ == "__main__":
    main()
