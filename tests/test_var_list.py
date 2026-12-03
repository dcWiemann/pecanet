import pytest

from pecanet.electrical import (
    Capacitor,
    Diode,
    ElectricalJunction,
    Inductor,
    PowerSwitch,
    Resistor,
    VoltageSource,
    Voltmeter,
)
from pecanet.control import ControlBlock, Constant, Gain, InPort, OutPort, Step, Sum, ControlSignal
from pecanet.control.var_list import ControlVarList
from pecanet.electrical.var_list import ElectricalVarList
from pecanet.base import VarList


def test_add_var_tracks_ids_and_items():
    var_list = VarList()

    resistor = Resistor(name="R1", resistance=10.0)
    junction = ElectricalJunction(name=1)
    block = ControlBlock(name="G")
    signal = ControlSignal(name="sig")

    for item in (resistor, junction, block, signal):
        var_list.add_var(item)

    assert var_list.ids == ["R1", "1", "G", "sig"]
    assert var_list.items == [resistor, junction, block, signal]


def test_add_var_rejects_duplicate_id():
    var_list = VarList()

    var_list.add_var(Resistor(name="R2", resistance=5.0))

    with pytest.raises(ValueError, match="already exists"):
        var_list.add_var(Resistor(name="R2", resistance=7.5))


def test_rm_var_removes_entries():
    var_list = VarList()

    resistor = Resistor(name="R3", resistance=15.0)
    junction = ElectricalJunction(name=2)

    var_list.add_var(resistor)
    var_list.add_var(junction)

    var_list.rm_var("R3")

    assert var_list.ids == ["2"]
    assert var_list.items == [junction]

    with pytest.raises(KeyError, match="not found"):
        var_list.rm_var("missing")


def test_elec_var_list_from_items_builds_ids_and_indices():
    items = [
        Resistor(name="R1", resistance=10.0),
        PowerSwitch(name="S1", switch_time=0.5),
        Diode(name="D1"),
        Inductor(name="L1", inductance=1.2),
        Capacitor(name="C1", capacitance=1e-6),
        VoltageSource(name="V1", voltage=5.0),
        Voltmeter(name="VM1"),
    ]

    var_list = ElectricalVarList(items)

    assert var_list.ids == [item.name for item in items]
    assert var_list.switches_idx == [1]
    assert var_list.diodes_idx == [2]
    assert var_list.states_idx == [3, 4]
    assert var_list.inputs_idx == [5]
    assert var_list.outputs_idx == [6]
    assert [item.name for item in var_list.switches] == ["S1"]
    assert [item.name for item in var_list.diodes] == ["D1"]
    assert [item.name for item in var_list.state_items] == ["L1", "C1"]
    assert [item.name for item in var_list.input_items] == ["V1"]
    assert [item.name for item in var_list.output_items] == ["VM1"]


def test_ctrl_var_list_from_items_builds_ids_and_indices():
    items = [
        Gain(name="G1", gain=2.0),
        Step(name="S1"),
        InPort(name="IN1"),
        Sum(name="SUM1"),
        OutPort(name="OUT1"),
        Constant(name="C1", value=3.0),
        OutPort(name="OUT_SYS", is_system_output=True),
    ]

    var_list = ControlVarList(items)

    assert var_list.ids == [item.name for item in items]
    assert var_list.linear_blocks_idx == [0, 3]
    assert var_list.sources_idx == [1, 5]
    assert var_list.inports_idx == [2]
    assert var_list.outports_idx == [4, 6]
    assert [item.name for item in var_list.linear_blocks] == ["G1", "SUM1"]
    assert [item.name for item in var_list.sources] == ["S1", "C1"]
    assert [item.name for item in var_list.inports] == ["IN1"]
    assert [item.name for item in var_list.outports] == ["OUT1", "OUT_SYS"]
    assert [item.name for item in var_list.system_outputs] == ["OUT1", "OUT_SYS"]
