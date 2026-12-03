import control
import math
import pytest

from pecanet.control.sim_info import ControlSimInfo
from pecanet.electrical.sim_info import ElectricalSimInfo
from pecanet.base import SimInfo


def test_sim_info_normalizes_path_to_tuple():
    assert SimInfo(name="n1", path="p").path == ("p",)
    assert SimInfo(name="n2", path=["a", "b"]).path == ("a", "b")
    assert SimInfo(name="n3", path=("a", "b")).path == ("a", "b")
    assert SimInfo(name="n4", path=123).path == ("123",)


def test_elec_sim_info_defaults_and_overrides():
    info = ElectricalSimInfo(name="j1", path="junction")
    assert info.control_value is None
    assert info.w is None
    assert info.ref_frame == "natural"
    assert info.path == ("junction",)
    assert info.n_phases == 1

    info2 = ElectricalSimInfo(
        name="c1",
        path=("component", "SW1"),
        control_value=True,
        ref_frame="dq",
        w=60*2*math.pi,
        n_phases=2,
    )
    assert info2.control_value is True
    assert info2.ref_frame == "dq"
    assert info2.w == 60*2*math.pi
    assert info2.n_phases == 2


def test_elec_sim_info_rejects_invalid_n_phases():
    with pytest.raises(ValueError):
        ElectricalSimInfo(name="bad", path="p", n_phases=0)

def test_ctrl_sim_info_defaults_and_io_system():
    info = ControlSimInfo(name="sig1", path="signal")
    assert info.control_value is None
    assert info.signal_var is None
    assert info.inport_shapes is None
    assert info.outport_shapes is None
    assert info.io_system is None
    assert info.path == ("signal",)

    ss = control.StateSpace([[-1.0]], [[1.0]], [[1.0]], [[0.0]])
    io_sys = control.LinearIOSystem(ss) if hasattr(control, "LinearIOSystem") else ss
    info2 = ControlSimInfo(
        name="blk1",
        path=("block", "G"),
        inport_shapes=[(1,)],
        outport_shapes=[(1,)],
        io_system=io_sys,
    )
    assert info2.inport_shapes == [(1,)]
    assert info2.outport_shapes == [(1,)]
    assert isinstance(info2.io_system, control.InputOutputSystem)
