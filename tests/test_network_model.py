import networkx as nx
import pytest
from pydantic import ValidationError

from pecanet.network import (
    NetworkModel,
    Bus,
    Line,
    Generator,
    GeneratorUnit,
    Load,
    LoadUnit,
    BusSolution,
    BranchSolution,
    InjectionSolution,
    NetworkModel as NetworkModelPkg,
    Bus as BusPkg,
    Line as LinePkg,
    Generator as GeneratorPkg,
    GeneratorUnit as GeneratorUnitPkg,
    Load as LoadPkg,
    LoadUnit as LoadUnitPkg,
    BusSolution as BusSolutionPkg,
    BranchSolution as BranchSolutionPkg,
    InjectionSolution as InjectionSolutionPkg,
)


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------
def test_package_exports_network_classes():
    assert NetworkModelPkg is NetworkModel
    assert BusPkg is Bus
    assert LinePkg is Line
    assert GeneratorPkg is Generator
    assert GeneratorUnitPkg is GeneratorUnit
    assert LoadPkg is Load
    assert LoadUnitPkg is LoadUnit
    assert BusSolutionPkg is BusSolution
    assert BranchSolutionPkg is BranchSolution
    assert InjectionSolutionPkg is InjectionSolution


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def test_construction_defaults():
    net = NetworkModel("grid")
    assert net.name == "grid"
    assert isinstance(net.graph, nx.MultiDiGraph)
    assert net.buses == []
    assert net.lines == []
    assert net.generator_units == []
    assert net.load_units == []
    assert net.generator_types == []
    assert net.load_types == []
    assert net.slack_buses == []


def test_construction_with_existing_graph():
    graph = nx.MultiDiGraph()
    net = NetworkModel("grid", graph=graph)
    assert net.graph is graph


# ---------------------------------------------------------------------------
# add_bus
# ---------------------------------------------------------------------------
def test_add_bus_by_name():
    net = NetworkModel("grid")
    bus = net.add_bus("B1", base_kV=110.0, base_MVA=250.0, is_slack=True)
    assert isinstance(bus, Bus)
    assert (bus.base_kV, bus.base_MVA, bus.is_slack) == (110.0, 250.0, True)
    assert net.get_bus("B1") is bus


def test_add_bus_by_instance():
    net = NetworkModel("grid")
    bus = Bus(name="B1", base_kV=20.0)
    assert net.add_bus(bus) is bus
    assert bus.base_MVA == 100.0


def test_add_bus_by_name_requires_base_kv():
    net = NetworkModel("grid")
    with pytest.raises(ValueError, match="base_kV is required"):
        net.add_bus("B1")


def test_add_bus_duplicate_name_raises():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    with pytest.raises(ValueError, match="already exists"):
        net.add_bus("B1", base_kV=110.0)


@pytest.mark.parametrize("generators, loads, error", [
    pytest.param([GeneratorUnit(name="Gx", generator=Generator(name="NEW"))],
                 [LoadUnit(name="G1", load=Load(name="NEW_L"))],
                 "Unit 'G1' already exists", id="unit-name-clash"),
    pytest.param([GeneratorUnit(name="Gx", generator=Generator(name="NEW"))],
                 [LoadUnit(name="Ldx", load=Load(name="PQ"))],
                 "A different load type named 'PQ'", id="type-clash-with-network"),
    pytest.param([GeneratorUnit(name="Gx", generator=Generator(name="NEW")),
                  GeneratorUnit(name="Gy", generator=Generator(name="NEW"))],
                 [],
                 "A different generator type named 'NEW'", id="type-clash-within-bus"),
])
def test_rejected_add_bus_leaves_network_unchanged(generators, loads, error):
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="A")))
    net.add_load("B1", LoadUnit(name="Ld1", load=Load(name="PQ")))
    with pytest.raises(ValueError, match=error):
        net.add_bus("B2", base_kV=110.0, generators=generators, loads=loads)
    assert [b.name for b in net.buses] == ["B1"]
    assert [t.name for t in net.generator_types] == ["A"]
    assert [t.name for t in net.load_types] == ["PQ"]


def test_add_bus_invalid_name_raises():
    net = NetworkModel("grid")
    with pytest.raises(ValidationError):
        net.add_bus(Bus(name="1bad", base_kV=110.0))


@pytest.mark.parametrize("bad_name", ["1bad", "B__1", "__B", "bad-name", "with space"])
def test_names_reject_invalid_identifiers(bad_name):
    with pytest.raises(ValidationError):
        Bus(name=bad_name, base_kV=110.0)
    with pytest.raises(ValidationError):
        Line(name=bad_name, length_km=1.0, R=0.1, X=0.1)
    with pytest.raises(ValidationError):
        Generator(name=bad_name)
    with pytest.raises(ValidationError):
        Load(name=bad_name)
    with pytest.raises(ValidationError):
        GeneratorUnit(name=bad_name, generator=Generator(name="T"))
    with pytest.raises(ValidationError):
        LoadUnit(name=bad_name, load=Load(name="T"))


@pytest.mark.parametrize("ok_name", ["B1", "Bus_1", "G1a", "trailing_"])
def test_names_accept_valid_identifiers(ok_name):
    assert Bus(name=ok_name, base_kV=110.0).name == ok_name


# ---------------------------------------------------------------------------
# add_line
# ---------------------------------------------------------------------------
def _two_bus_net(kv1=110.0, kv2=110.0):
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=kv1)
    net.add_bus("B2", base_kV=kv2)
    return net


def test_add_line_by_name():
    net = _two_bus_net()
    line = net.add_line("L1", "B1", "B2", length_km=10.0, R=0.1, X=0.4, B=3e-6, G=1e-7)
    assert isinstance(line, Line)
    assert net.line_endpoints("L1") == ("B1", "B2")
    assert net.get_line("L1") is line


def test_add_line_by_instance():
    net = _two_bus_net()
    line = Line(name="L1", length_km=5.0, R=0.2, X=0.3)
    assert net.add_line(line, "B1", "B2") is line
    assert net.lines == [line]


def test_add_line_accepts_bus_instances_as_endpoints():
    net = NetworkModel("grid")
    b1 = net.add_bus("B1", base_kV=110.0)
    b2 = net.add_bus("B2", base_kV=110.0)
    net.add_line("L1", b1, b2, length_km=1.0, R=0.1, X=0.1)
    assert net.line_endpoints("L1") == ("B1", "B2")


def test_add_line_missing_bus_raises():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    with pytest.raises(KeyError, match="B2"):
        net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)


def test_add_line_different_voltage_level_raises():
    net = _two_bus_net(kv1=110.0, kv2=20.0)
    with pytest.raises(ValueError, match="same voltage level"):
        net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)


def test_add_line_voltage_check_uses_stored_buses():
    net = NetworkModel("grid")
    b1 = net.add_bus("B1", base_kV=110.0)
    b2 = net.add_bus("B2", base_kV=20.0)
    with pytest.raises(ValueError, match="same voltage level"):
        net.add_line("L1", b1, b2, length_km=1.0, R=0.1, X=0.1)


def test_add_line_by_name_requires_params():
    net = _two_bus_net()
    with pytest.raises(ValueError, match="length_km, R and X are required"):
        net.add_line("L1", "B1", "B2")


def test_add_line_duplicate_name_raises():
    net = _two_bus_net()
    net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)
    with pytest.raises(ValueError, match="already exists"):
        net.add_line("L1", "B1", "B2", length_km=2.0, R=0.2, X=0.2)


def test_parallel_lines_between_same_buses_allowed():
    net = _two_bus_net()
    net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)
    net.add_line("L2", "B1", "B2", length_km=2.0, R=0.2, X=0.3)
    assert {l.name for l in net.lines} == {"L1", "L2"}
    assert net.get_line("L1").length_km == 1.0
    assert net.get_line("L2").length_km == 2.0


def test_bus_line_name_conflict_raises():
    net = _two_bus_net()
    net.add_line("X1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)
    with pytest.raises(ValueError, match="conflicts with an existing line"):
        net.add_bus("X1", base_kV=110.0)


# ---------------------------------------------------------------------------
# Types: Generator / Load
# ---------------------------------------------------------------------------
def test_generator_type_fields():
    g = Generator(name="VSG", p_n_MW=50.0, q_n_MVAr=10.0, v_n_pu=1.02, emt_system={"vsg": {"J": 2.0}})
    assert (g.p_n_MW, g.q_n_MVAr, g.v_n_pu) == (50.0, 10.0, 1.02)
    assert g.emt_system == {"vsg": {"J": 2.0}}


def test_emt_system_defaults_empty_and_independent():
    g1, g2 = Generator(name="G1"), Generator(name="G2")
    assert g1.emt_system == {} and g2.emt_system == {}
    g1.emt_system["vsg"] = {"J": 2.0}
    assert g2.emt_system == {}
    l1, l2 = Load(name="L1"), Load(name="L2")
    l1.emt_system["const_pq"] = {}
    assert l2.emt_system == {}


# ---------------------------------------------------------------------------
# Units: set-point resolution / fallback
# ---------------------------------------------------------------------------
def test_generator_unit_setpoints_default_to_type_nominal():
    gtype = Generator(name="T", p_n_MW=50.0, q_n_MVAr=5.0, v_n_pu=1.01)
    unit = GeneratorUnit(name="G1", generator=gtype)
    assert unit.p_set_MW is None and unit.q_set_MVAr is None and unit.v_set_pu is None
    # resolved effective values fall back to the type's nominal values
    assert unit.p_MW == 50.0
    assert unit.q_MVAr == 5.0
    assert unit.v_pu == 1.01


def test_generator_unit_setpoint_override_wins():
    gtype = Generator(name="T", p_n_MW=50.0)
    unit = GeneratorUnit(name="G1", generator=gtype, p_set_MW=12.0)
    assert unit.p_MW == 12.0


def test_generator_unit_nominal_fallback_is_live():
    # editing the type's nominal updates units that did not override it
    gtype = Generator(name="T", p_n_MW=50.0)
    inherited = GeneratorUnit(name="G1", generator=gtype)
    overridden = GeneratorUnit(name="G2", generator=gtype, p_set_MW=10.0)
    gtype.p_n_MW = 80.0
    assert inherited.p_MW == 80.0    # follows the type
    assert overridden.p_MW == 10.0   # override sticks


def test_load_unit_setpoints_default_to_type_nominal():
    ltype = Load(name="T", p_n_MW=30.0, q_n_MVAr=12.0)
    unit = LoadUnit(name="Ld1", load=ltype)
    assert unit.p_MW == 30.0
    assert unit.q_MVAr == 12.0
    unit.p_set_MW = 5.0
    assert unit.p_MW == 5.0


# ---------------------------------------------------------------------------
# Bus.add_generator / add_load + per-bus uniqueness
# ---------------------------------------------------------------------------
def test_bus_add_generator_and_load_methods():
    net = NetworkModel("grid")
    bus = net.add_bus("B1", base_kV=110.0)
    g = bus.add_generator(GeneratorUnit(name="G1", generator=Generator(name="Tg")))
    l = bus.add_load(LoadUnit(name="Ld1", load=Load(name="Tl")))
    assert bus.generators == [g]
    assert bus.loads == [l]
    assert bus.unit_names() == {"G1", "Ld1"}


def test_bus_add_duplicate_unit_name_raises():
    bus = Bus(name="B1", base_kV=110.0)
    bus.add_generator(GeneratorUnit(name="G1", generator=Generator(name="T")))
    with pytest.raises(ValueError, match="already exists on bus"):
        bus.add_generator(GeneratorUnit(name="G1", generator=Generator(name="T2")))
    with pytest.raises(ValueError, match="already exists on bus"):
        bus.add_load(LoadUnit(name="G1", load=Load(name="Tl")))  # gen + load share the per-bus namespace


def test_bus_validator_rejects_duplicate_unit_names_at_construction():
    with pytest.raises(ValueError, match="Duplicate unit name"):
        Bus(
            name="B1",
            base_kV=110.0,
            generators=[
                GeneratorUnit(name="G1", generator=Generator(name="T")),
                GeneratorUnit(name="G1", generator=Generator(name="T")),
            ],
        )


# ---------------------------------------------------------------------------
# NetworkModel.add_generator / add_load
# ---------------------------------------------------------------------------
def test_add_generator_and_load_delegate_to_bus():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    g = net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="Tg", p_n_MW=50.0)))
    l = net.add_load("B1", LoadUnit(name="Ld1", load=Load(name="Tl", p_n_MW=20.0)))
    assert net.get_bus("B1").generators == [g]
    assert net.get_bus("B1").loads == [l]
    assert net.generator_units == [g]
    assert net.load_units == [l]


def test_add_generator_missing_bus_raises():
    net = NetworkModel("grid")
    with pytest.raises(KeyError):
        net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="T")))


def test_unit_name_unique_network_wide():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    t = Generator(name="T")
    net.add_generator("B1", GeneratorUnit(name="G1", generator=t))
    # same unit name on another bus is rejected (a device belongs to one bus)
    with pytest.raises(ValueError, match="Unit 'G1' already exists"):
        net.add_generator("B2", GeneratorUnit(name="G1", generator=t))


def test_unit_name_namespace_shared_between_generators_and_loads():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    net.add_generator("B1", GeneratorUnit(name="D1", generator=Generator(name="Tg")))
    with pytest.raises(ValueError, match="Unit 'D1' already exists"):
        net.add_load("B2", LoadUnit(name="D1", load=Load(name="Tl")))


# ---------------------------------------------------------------------------
# Type sharing (the core feature)
# ---------------------------------------------------------------------------
def test_same_type_connected_twice_to_same_bus():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    turbine = Generator(name="VSG_50MW", p_n_MW=50.0, emt_system={"vsg": {"J": 2.0}})
    net.add_generator("B1", GeneratorUnit(name="B1_G1", generator=turbine))
    net.add_generator("B1", GeneratorUnit(name="B1_G2", generator=turbine))

    units = net.get_bus("B1").generators
    assert [u.name for u in units] == ["B1_G1", "B1_G2"]
    assert units[0].generator is units[1].generator is turbine
    # editing the shared type propagates to both units
    turbine.emt_system["vsg"]["J"] = 9.9
    assert all(u.generator.emt_system["vsg"]["J"] == 9.9 for u in net.generator_units)
    # only one unique type
    assert net.generator_types == [turbine]


def test_same_type_connected_to_different_buses():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    turbine = Generator(name="T", p_n_MW=40.0)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=turbine))
    net.add_generator("B2", GeneratorUnit(name="G2", generator=turbine))
    turbine.p_n_MW = 77.0
    # both units inherit the updated nominal
    assert net.get_bus("B1").generators[0].p_MW == 77.0
    assert net.get_bus("B2").generators[0].p_MW == 77.0
    assert net.generator_types == [turbine]


def test_different_type_object_same_name_rejected():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="T", p_n_MW=1.0)))
    with pytest.raises(ValueError, match="A different generator type named 'T'"):
        net.add_generator("B2", GeneratorUnit(name="G2", generator=Generator(name="T", p_n_MW=2.0)))


def test_add_generator_type_registration_and_guard():
    net = NetworkModel("grid")
    t = net.add_generator_type(Generator(name="T", p_n_MW=10.0))
    assert net.generator_types == [t]
    # re-registering the same object is fine
    assert net.add_generator_type(t) is t
    # a different object with the same name is rejected
    with pytest.raises(ValueError, match="A different generator type named 'T'"):
        net.add_generator_type(Generator(name="T", p_n_MW=99.0))


def test_add_load_type_registration_and_guard():
    net = NetworkModel("grid")
    t = net.add_load_type(Load(name="T"))
    assert net.load_types == [t]
    with pytest.raises(ValueError, match="A different load type named 'T'"):
        net.add_load_type(Load(name="T", p_n_MW=5.0))


def test_renamed_type_is_listed_once_and_round_trips():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    gen_type = Generator(name="T", p_n_MW=10.0)
    load_type = Load(name="PQ", p_n_MW=5.0)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=gen_type))
    net.add_load("B1", LoadUnit(name="Ld1", load=load_type))
    gen_type.name = "T_renamed"
    load_type.name = "PQ_renamed"

    assert net.generator_types == [gen_type]
    assert net.load_types == [load_type]
    net.validate()
    data = net.to_dict()
    assert [t["name"] for t in data["generator_types"]] == ["T_renamed"]
    assert [t["name"] for t in data["load_types"]] == ["PQ_renamed"]
    assert NetworkModel.from_dict(data).to_dict() == data


TYPE_REGISTRATION = [
    pytest.param(Generator, NetworkModel.add_generator_type, "generator", id="generator"),
    pytest.param(Load, NetworkModel.add_load_type, "load", id="load"),
]


@pytest.mark.parametrize("type_cls, register, kind", TYPE_REGISTRATION)
def test_renamed_type_frees_its_old_name(type_cls, register, kind):
    net = NetworkModel("grid")
    renamed = register(net, type_cls(name="T"))
    renamed.name = "T_renamed"
    newcomer = register(net, type_cls(name="T"))
    assert getattr(net, f"{kind}_types") == [renamed, newcomer]


@pytest.mark.parametrize("type_cls, register, kind", TYPE_REGISTRATION)
def test_validate_detects_type_renamed_onto_another_types_name(type_cls, register, kind):
    net = NetworkModel("grid")
    register(net, type_cls(name="A"))
    other = register(net, type_cls(name="B"))
    other.name = "A"  # a rename bypasses registration, so validate() must catch it
    with pytest.raises(ValueError, match=f"Two different {kind} types share the name 'A'"):
        net.validate()


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------
def test_bus_of_lookup():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    g = net.add_generator("B2", GeneratorUnit(name="G1", generator=Generator(name="T")))
    assert net.bus_of("G1").name == "B2"
    assert net.bus_of(g).name == "B2"
    with pytest.raises(KeyError):
        net.bus_of("nope")


def test_slack_buses_accessor():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0, is_slack=True)
    net.add_bus("B2", base_kV=110.0)
    net.add_bus("B3", base_kV=110.0, is_slack=True)
    assert {b.name for b in net.slack_buses} == {"B1", "B3"}


def test_get_line_and_bus_missing_raise():
    net = NetworkModel("grid")
    with pytest.raises(KeyError):
        net.get_bus("nope")
    with pytest.raises(KeyError):
        net.get_line("nope")
    with pytest.raises(KeyError):
        net.line_endpoints("nope")


# ---------------------------------------------------------------------------
# Line electrical convenience
# ---------------------------------------------------------------------------
def test_line_total_quantities():
    line = Line(name="L1", length_km=10.0, R=0.1, X=0.4, B=3e-6, G=1e-7)
    assert line.r_total == pytest.approx(1.0)
    assert line.x_total == pytest.approx(4.0)
    assert line.b_total == pytest.approx(3e-5)
    assert line.g_total == pytest.approx(1e-6)
    assert line.series_impedance == pytest.approx(complex(1.0, 4.0))
    assert line.shunt_admittance == pytest.approx(complex(1e-6, 3e-5))


def test_line_defaults_bg_zero():
    line = Line(name="L1", length_km=5.0, R=0.1, X=0.2)
    assert line.B == 0.0 and line.G == 0.0
    assert line.b_total == 0.0 and line.g_total == 0.0


def test_line_negative_params_rejected():
    with pytest.raises(ValidationError):
        Line(name="L1", length_km=1.0, R=-0.1, X=0.1)
    with pytest.raises(ValidationError):
        Line(name="L1", length_km=0.0, R=0.1, X=0.1)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
def test_to_from_dict_roundtrip():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0, is_slack=True)
    net.add_bus("B2", base_kV=110.0)
    net.add_generator("B1", GeneratorUnit(
        name="G1", generator=Generator(name="VSG", p_n_MW=50.0, emt_system={"vsg": {"J": 2.0}})))
    net.add_load("B2", LoadUnit(name="Ld1", load=Load(name="PQ", p_n_MW=30.0), q_set_MVAr=10.0))
    net.add_line("L1", "B1", "B2", length_km=10.0, R=0.1, X=0.4, B=3e-6)

    data = net.to_dict()
    assert [t["name"] for t in data["generator_types"]] == ["VSG"]
    assert [t["name"] for t in data["load_types"]] == ["PQ"]

    restored = NetworkModel.from_dict(data)
    restored.validate()
    assert restored.to_dict() == data
    assert restored.get_bus("B1").generators[0].generator.emt_system == {"vsg": {"J": 2.0}}
    assert restored.get_bus("B2").loads[0].q_MVAr == 10.0
    assert restored.get_bus("B2").loads[0].p_MW == 30.0  # inherited from type


def test_roundtrip_preserves_shared_type_identity():
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0)
    turbine = Generator(name="VSG", p_n_MW=50.0)
    net.add_generator("B1", GeneratorUnit(name="B1_G1", generator=turbine))
    net.add_generator("B1", GeneratorUnit(name="B1_G2", generator=turbine))

    data = net.to_dict()
    assert len(data["generator_types"]) == 1  # the shared type is written once

    restored = NetworkModel.from_dict(data)
    u1, u2 = restored.get_bus("B1").generators
    assert u1.generator is u2.generator  # one shared object rebuilt
    assert restored.to_dict() == data
    # editing the restored shared type propagates
    u1.generator.p_n_MW = 99.0
    assert u2.p_MW == 99.0


def test_from_dict_unknown_type_reference_raises():
    data = {
        "name": "grid",
        "generator_types": [],
        "load_types": [],
        "buses": [
            {"name": "B1", "base_kV": 110.0, "base_MVA": 100.0, "is_slack": False,
             "generators": [{"name": "G1", "generator": "MISSING", "p_set_MW": None,
                             "q_set_MVAr": None, "v_set_pu": None}],
             "loads": []},
        ],
        "lines": [],
    }
    with pytest.raises(ValueError, match="unknown type 'MISSING'"):
        NetworkModel.from_dict(data)


def test_from_dict_duplicate_type_name_raises():
    data = {
        "name": "grid",
        "generator_types": [
            {"name": "T", "p_n_MW": 1.0, "q_n_MVAr": None, "v_n_pu": None, "emt_system": {}},
            {"name": "T", "p_n_MW": 2.0, "q_n_MVAr": None, "v_n_pu": None, "emt_system": {}},
        ],
        "load_types": [],
        "buses": [],
        "lines": [],
    }
    with pytest.raises(ValueError, match="A different generator type named 'T'"):
        NetworkModel.from_dict(data)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_validate_passes_for_valid_network():
    net = _two_bus_net()
    net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="T")))
    net.validate()


def test_validate_detects_voltage_mismatch_after_mutation():
    net = _two_bus_net()
    net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.1)
    net.get_bus("B2").base_kV = 20.0
    with pytest.raises(ValueError, match="same voltage level"):
        net.validate()


def test_validate_detects_unit_name_collision_from_direct_bus_add():
    net = NetworkModel("grid")
    b1 = net.add_bus("B1", base_kV=110.0)
    b2 = net.add_bus("B2", base_kV=110.0)
    t = Generator(name="T")
    b1.add_generator(GeneratorUnit(name="G1", generator=t))     # bypasses network guard
    b2.add_generator(GeneratorUnit(name="G1", generator=t))
    with pytest.raises(ValueError, match="Duplicate unit name 'G1' across buses"):
        net.validate()


def test_validate_detects_different_type_sharing_name_from_direct_bus_add():
    net = NetworkModel("grid")
    b1 = net.add_bus("B1", base_kV=110.0)
    b2 = net.add_bus("B2", base_kV=110.0)
    b1.add_generator(GeneratorUnit(name="G1", generator=Generator(name="T", p_n_MW=1.0)))
    b2.add_generator(GeneratorUnit(name="G2", generator=Generator(name="T", p_n_MW=2.0)))
    with pytest.raises(ValueError, match="Two different generator types share the name 'T'"):
        net.validate()


def test_validate_accepts_shared_type_reused_across_buses():
    net = NetworkModel("grid")
    b1 = net.add_bus("B1", base_kV=110.0)
    b2 = net.add_bus("B2", base_kV=110.0)
    t = Generator(name="T")
    b1.add_generator(GeneratorUnit(name="G1", generator=t))
    b2.add_generator(GeneratorUnit(name="G2", generator=t))
    net.validate()


# ---------------------------------------------------------------------------
# Generator active-power limits
# ---------------------------------------------------------------------------
def test_generator_limits_default_none_and_roundtrip():
    gen = Generator(name="G", p_n_MW=50.0)
    assert gen.p_min_MW is None and gen.p_max_MW is None
    gen = Generator(name="G", p_n_MW=50.0, p_min_MW=10.0, p_max_MW=80.0)
    assert Generator(**gen.model_dump()) == gen


def test_generator_limits_min_above_max_rejected():
    with pytest.raises(ValidationError, match="p_min_MW"):
        Generator(name="G", p_min_MW=80.0, p_max_MW=10.0)
    gen = Generator(name="G", p_min_MW=10.0, p_max_MW=80.0)
    with pytest.raises(ValidationError, match="p_min_MW"):
        gen.p_min_MW = 90.0  # validate_assignment re-runs the model validator


def test_generator_limits_one_sided_allowed():
    assert Generator(name="G", p_max_MW=80.0).p_min_MW is None
    assert Generator(name="G", p_min_MW=-20.0).p_max_MW is None


# ---------------------------------------------------------------------------
# Load-flow solution slots
# ---------------------------------------------------------------------------
def _solved_network() -> NetworkModel:
    net = NetworkModel("grid")
    net.add_bus("B1", base_kV=110.0, is_slack=True)
    net.add_bus("B2", base_kV=110.0)
    net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="T", p_n_MW=20.0, v_n_pu=1.0)))
    net.add_load("B2", LoadUnit(name="Ld1", load=Load(name="PQ", p_n_MW=20.0, q_n_MVAr=10.0)))
    net.add_line("L1", "B1", "B2", length_km=10.0, R=0.1, X=0.4)
    net.get_bus("B1").solution = BusSolution(v_pu=1.0, angle_deg=0.0, v_kV=110.0)
    net.get_bus("B2").solution = BusSolution(v_pu=0.99, angle_deg=-0.5, v_kV=108.9)
    net.get_line("L1").solution = BranchSolution(p1_MW=20.04, q1_MVAr=10.17, p2_MW=-20.0, q2_MVAr=-10.0)
    net.get_bus("B1").generators[0].solution = InjectionSolution(p_MW=20.04, q_MVAr=10.17)
    net.get_bus("B2").loads[0].solution = InjectionSolution(p_MW=20.0, q_MVAr=10.0)
    return net


def test_solution_defaults_to_none():
    net = NetworkModel("grid")
    bus = net.add_bus("B1", base_kV=110.0)
    net.add_bus("B2", base_kV=110.0)
    line = net.add_line("L1", "B1", "B2", length_km=1.0, R=0.1, X=0.4)
    gen = net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="T")))
    load = net.add_load("B2", LoadUnit(name="Ld1", load=Load(name="PQ")))
    assert bus.solution is None and line.solution is None
    assert gen.solution is None and load.solution is None


def test_branch_solution_losses():
    sol = BranchSolution(p1_MW=20.04, q1_MVAr=10.17, p2_MW=-20.0, q2_MVAr=-10.0)
    assert sol.p_loss_MW == pytest.approx(0.04)


def test_clear_solution_resets_every_element():
    net = _solved_network()
    net.clear_solution()
    assert all(b.solution is None for b in net.buses)
    assert all(l.solution is None for l in net.lines)
    assert all(u.solution is None for u in (*net.generator_units, *net.load_units))


def test_to_from_dict_roundtrip_with_solution_and_limits():
    net = _solved_network()
    net.get_bus("B1").generators[0].generator.p_min_MW = 0.0
    net.get_bus("B1").generators[0].generator.p_max_MW = 100.0

    data = net.to_dict()
    assert data["buses"][1]["solution"] == {"v_pu": 0.99, "angle_deg": -0.5, "v_kV": 108.9}
    assert data["lines"][0]["solution"]["p1_MW"] == 20.04
    assert data["buses"][0]["generators"][0]["solution"] == {"p_MW": 20.04, "q_MVAr": 10.17}
    assert data["generator_types"][0]["p_max_MW"] == 100.0

    restored = NetworkModel.from_dict(data)
    restored.validate()
    assert restored.to_dict() == data
    assert restored.get_bus("B2").solution.v_pu == 0.99
    assert restored.get_line("L1").solution.p_loss_MW == pytest.approx(0.04)
    assert restored.get_bus("B2").loads[0].solution.q_MVAr == 10.0
    assert restored.generator_types[0].p_min_MW == 0.0


def test_from_dict_without_solution_keys_is_unsolved():
    data = _solved_network().to_dict()
    for bus in data["buses"]:
        bus.pop("solution")
        for unit in (*bus["generators"], *bus["loads"]):
            unit.pop("solution")
    for line in data["lines"]:
        line.pop("solution")
    restored = NetworkModel.from_dict(data)
    assert all(b.solution is None for b in restored.buses)
    assert all(l.solution is None for l in restored.lines)
    assert all(u.solution is None for u in (*restored.generator_units, *restored.load_units))


def test_loadflow_wrappers_require_pypowsybl_adapter(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "pypowsybl", None)  # simulate a missing optional dependency
    net = _solved_network()
    with pytest.raises(ImportError, match="powsybl"):
        net.to_powsybl()
    with pytest.raises(ImportError, match="powsybl"):
        net.run_loadflow()
