import networkx as nx
import pytest

from pecanet.control import (
    Constant,
    ControlBlock,
    Gain,
    InPort,
    Integrator,
    LinearControlBlock,
    Mux,
    OutPort,
    Product,
    Sin,
    StateSpaceModel,
    Sum,
    ControlModel,
    ControlODE,
    ControlSignal,
)
from pecanet.control.sim_info import ControlSimInfo


def _build_model_with_two_sources() -> ControlModel:
    """
    Build a small ControlModel with two sources (V5=5.0, I1=1.0).

    Intentionally uses only the ControlModel API (no parser, no JSON files).
    """
    model = ControlModel("test_control_model")

    for name, value in [("V5", 5.0), ("I1", 1.0)]:
        signal_source = Constant(name=f"{name}Source", outport_names=[f"{name}Out"], value=value)
        port_name = f"{name}Port"
        port_block = OutPort(name=port_name)
        model.add_block([signal_source, port_block])
        # with model:
        #     signal_source.outports[0] >> port_block.inports[f"{port_name}In"]
        
        model.connect(
            from_block=signal_source,
            from_outport=f"{name}Out",
            to_block=port_block,
            to_inport=0,
            signal=ControlSignal(f"{name}_signal", value), # TODO: Do not use expression of Signal in Engine
        )

    return model


def _snapshot_control_model_state(model: ControlModel) -> dict:
    """Capture ControlModel state without triggering lazy initialization."""
    nodes = {}
    for node_name, node_data in model.graph.nodes(data=True):
        block = node_data.get("block")
        nodes[node_name] = {
            "block_id": id(block) if block is not None else None,
            "block_name": getattr(block, "name", None),
            "block_sim_info": getattr(block, "sim_info", None),
            "node_sim_info": node_data.get("sim_info"),
        }

    edges = {}
    for src, dst, key, edge_data in model.graph.edges(keys=True, data=True):
        signal = edge_data.get("signal")
        edges[(src, dst, key)] = {
            "signal_id": id(signal) if signal is not None else None,
            "signal_name": getattr(signal, "name", None),
            "signal_sim_info": getattr(signal, "sim_info", None),
            "edge_sim_info": edge_data.get("sim_info"),
        }

    return {
        "nodes": nodes,
        "edges": edges,
        "initialized": model.initialized,
        "blocks_cached": model._blocks is not None,
        "signals_cached": model._signals is not None,
        "compiled": model._compiled,
        "input_function_is_none": model._input_function is None,
        "port_order": list(model._port_order),
    }


def test_control_signal_breaks_alg_loop_flag():
    model = ControlModel("test_control_model")

    src = ControlBlock(name="SrcBreak", n_outports=1, n_inports=0, outport_names=["SrcOut"])
    dst = ControlBlock(name="DstBreak", n_inports=1, n_outports=0, inport_names=["DstIn"])
    model.add(src, dst)

    sig = ControlSignal("sig_breaker", breaks_alg_loop=True)
    result = model.connect(src, "SrcOut", dst, "DstIn", signal=sig)

    assert result.breaks_alg_loop is True
    edge_data = model.graph.get_edge_data("SrcBreak", "DstBreak")
    assert edge_data["sig_breaker"]["signal"].breaks_alg_loop is True

    default_sig = ControlSignal("default_sig")
    assert default_sig.breaks_alg_loop is False


def test_control_model_submodels_keyword():
    """`submodels=` sets the Model field; with extra="allow", a keyword the field does not match
    would be kept as an extra attribute instead."""
    child = ControlModel("child")
    parent = ControlModel("parent", submodels=[child])
    assert parent.submodels == [child]
    assert "submodels" not in parent.model_extra
    assert ControlModel("no_children").submodels == []


def test_control_model_initialize_populates_block_lists():
    model = ControlModel("test_control_model")
    linear = LinearControlBlock(name="G", n_inports=0, n_outports=1, outport_names=["y"], outport_shapes=[(1,)])
    generic = ControlBlock(
        name="Vsrc",
        n_inports=0,
        n_outports=1,
        outport_names=["VsrcOut"],
        outport_shapes=[(1,)],
    )

    model.add_block([linear, generic])
    model.initialize()

    assert [b.name for b in model.blocks.items] == ["G", "Vsrc"]
    assert model.blocks.linear_blocks == [linear]
    assert model.blocks.sources == []
    assert model.blocks.inports == []
    assert model.blocks.outports == []
    assert model.inports.items == []
    assert model.outports.items == []


def test_control_model_initialize_attaches_sim_info():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"], outport_shapes=[(1,)])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])
    model.add(src, dst)

    sig = model.connect(src, "SrcOut", dst, "DstIn", signal=ControlSignal("sig", 1.0))
    model.initialize()

    src_info = src.sim_info
    dst_info = dst.sim_info
    sig_info = sig.sim_info

    assert src_info.path == ("test_control_model",)
    assert dst_info.path == ("test_control_model",)
    assert sig_info.path == ("test_control_model",)
    assert src_info.name == "Src"
    assert dst_info.name == "Dst"
    assert sig_info.name == "sig"

    assert src_info.inport_shapes == []
    assert src_info.outport_shapes == src.outport_shapes
    assert dst_info.inport_shapes == src.outport_shapes
    assert dst_info.outport_shapes == dst.outport_shapes
    assert sig_info.inport_shapes == -1
    assert sig_info.outport_shapes == -1

    assert "sim_info" not in model.graph.nodes["Src"]
    assert "sim_info" not in model.graph.nodes["Dst"]
    assert "sim_info" not in model.graph.get_edge_data("Src", "Dst")[sig.name]


def test_control_model_reset_restores_original_state():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"], outport_shapes=[(1,)])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])
    model.add(src, dst)
    model.connect(src, "SrcOut", dst, "DstIn", signal=ControlSignal("sig", 1.0))

    original_state = _snapshot_control_model_state(model)

    model.initialize()

    for _, node_data in model.graph.nodes(data=True):
        block = node_data.get("block")
        if isinstance(block, ControlBlock):
            assert block.sim_info is not None

    for _, _, _, edge_data in model.graph.edges(keys=True, data=True):
        signal = edge_data.get("signal")
        if isinstance(signal, ControlSignal):
            assert signal.sim_info is not None

    model.reset()

    assert _snapshot_control_model_state(model) == original_state


def test_control_model_initialize_propagates_signal_shapes():
    model = ControlModel("test_control_model")
    source = Constant(name="Src", value=[1.0, 2.0, 3.0])
    gain = Gain(name="G", gain=2.0)
    sink = OutPort(name="Sink")
    model.add(source, gain, sink)

    sig_src_gain = model.connect(source.outports[0], gain.inports[0], signal=ControlSignal("sig_src_gain"))
    sig_gain_sink = model.connect(gain.outports[0], sink.inports[0], signal=ControlSignal("sig_gain_sink"))

    model.initialize()

    assert source.sim_info.outport_shapes == [(3,)]
    assert sig_src_gain.sim_info.signal_shape == [(3,)]
    assert gain.sim_info.inport_shapes == [(3,)]
    assert gain.sim_info.outport_shapes == [(3,)]
    assert sig_gain_sink.sim_info.signal_shape == [(3,)]
    assert sink.sim_info.inport_shapes == [(3,)]


@pytest.mark.parametrize(
    "shape, expected",
    [
        ([(3,)], [(3,)]),
        ([(2, 4)], [(2, 4)]),
    ],
)
def test_control_model_set_inport_shape_accepts_shape_list(shape, expected):
    model = ControlModel("test_control_model")
    inport = InPort(name="Meas")
    model.add(inport)

    model.set_inport_shape("Meas", shape)

    assert inport.sim_info is not None
    assert inport.sim_info.outport_shapes == expected


@pytest.mark.parametrize(
    "shape, expected",
    [
        ([(1,)], [(1,)]),
        ([(4, 2)], [(4, 2)]),
    ],
)
def test_control_model_set_outport_shape_accepts_shape_list(shape, expected):
    model = ControlModel("test_control_model")
    outport = OutPort(name="Cmd")
    model.add(outport)

    model.set_outport_shape("Cmd", shape)

    assert outport.sim_info is not None
    assert outport.sim_info.inport_shapes == expected


def test_control_model_initialize_overwrites_existing_sim_info():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"], outport_shapes=[(1,)])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])
    model.add(src, dst)
    sig = model.connect(src, "SrcOut", dst, "DstIn", signal=ControlSignal("sig", 1.0))

    src.sim_info = ControlSimInfo(
        name="old_src",
        path=("old_model",),
        control_value=True,
        signal_var="old",
        inport_shapes=[(99,)],
        outport_shapes=[(98,)],
        io_system="old_io",
    )
    sig.sim_info = ControlSimInfo(
        name="old_sig",
        path=("old_model",),
        control_value=True,
        signal_var="old_sig",
        inport_shapes=[(5,)],
        outport_shapes=[(6,)],
    )
    model.graph["Src"]["Dst"][sig.name]["sim_info"] = ControlSimInfo(
        name="old_edge",
        path=("old_model",),
        control_value=True,
        signal_var="old_edge",
        inport_shapes=[(1,)],
        outport_shapes=[(2,)],
    )

    model.initialize()

    src_info = src.sim_info
    sig_info = sig.sim_info

    assert src_info.name == "Src"
    assert src_info.path == ("test_control_model",)
    assert src_info.control_value is None
    assert src_info.signal_var is None
    assert src_info.inport_shapes == []
    assert src_info.outport_shapes == src.outport_shapes

    assert sig_info.name == "sig"
    assert sig_info.path == ("test_control_model",)
    assert sig_info.control_value is None
    assert sig_info.signal_var is None
    assert sig_info.inport_shapes == -1
    assert sig_info.outport_shapes == -1

    assert "sim_info" not in model.graph.nodes["Src"]
    assert "sim_info" not in model.graph.nodes["Dst"]
    assert "sim_info" not in model.graph["Src"]["Dst"][sig.name]


def test_control_model_construction_defaults():
    model = ControlModel("test_control_model")
    assert isinstance(model.graph, nx.MultiDiGraph)
    assert len(model.graph.nodes) == 0
    assert len(model.graph.edges) == 0
    assert model.initialized is False


def test_control_model_topological_condenses_cycles_and_orders():
    graph = nx.MultiDiGraph()
    graph.add_edges_from(
        [
            ("A", "B"),
            ("B", "A"),  # cycle 1
            ("B", "C"),
            ("C", "D"),
            ("D", "E"),
            ("E", "D"),  # cycle 2
            ("E", "F"),
        ]
    )

    model = ControlModel("test_control_model", graph)
    condensation = model.topological()

    assert isinstance(condensation, nx.DiGraph)

    expected_nodes = {("A", "B"), ("C",), ("D", "E"), ("F",)}
    assert set(condensation.nodes) == expected_nodes

    expected_edges = {
        (("A", "B"), ("C",)),
        (("C",), ("D", "E")),
        (("D", "E"), ("F",)),
    }
    assert set(condensation.edges) == expected_edges

    assert condensation.graph["topological_order"] == [
        ("A", "B"),
        ("C",),
        ("D", "E"),
        ("F",),
    ]

    assert condensation.graph["mapping"] == {
        "A": ("A", "B"),
        "B": ("A", "B"),
        "C": ("C",),
        "D": ("D", "E"),
        "E": ("D", "E"),
        "F": ("F",),
    }
    assert set(condensation.nodes[("A", "B")]["members"]) == {"A", "B"}


def test_control_model_add_block_and_get_block_errors():
    model = ControlModel("test_control_model")
    port = ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut"])
    model.add_block(port)

    assert model.get_block("P") is port
    assert model.blocks.items == [port]

    with pytest.raises(ValueError, match="already exists"):
        model.add_block(ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut"]))

    with pytest.raises(KeyError, match="not found"):
        model.get_block("missing")

    model.graph.add_node("junk", block="not a block")
    with pytest.raises(TypeError, match="does not contain a ControlBlock"):
        model.get_block("junk")


def test_control_model_add_block_rejects_duplicate_block_names():
    model = ControlModel("test_control_model")
    b1 = ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut"])
    b2 = ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut2"])

    model.add_block(b1)
    with pytest.raises(ValueError, match="Control block 'P' already exists"):
        model.add_block(b2)


def test_control_model_add_block_allows_existing_instance():
    model = ControlModel("test_control_model")
    block = ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut"])

    model.add_block(block)
    model.add_block(block)

    assert model.get_block("P") is block


def test_control_model_initialize_rejects_duplicate_block_names():
    b1 = ControlBlock(name="P1", n_inports=0, n_outports=1, outport_names=["POut"])
    b2 = ControlBlock(name="P1", n_inports=0, n_outports=1, outport_names=["POut2"])

    graph = nx.MultiDiGraph()
    graph.add_node("node_a", block=b1)
    graph.add_node("node_b", block=b2)

    model = ControlModel("test_control_model", graph)
    with pytest.raises(ValueError, match="Duplicate control block name 'P1'"):
        model.initialize()


def test_control_model_connect_creates_edge_and_signal_metadata():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="V1Source", n_inports=0, n_outports=1, outport_names=["V1Out"])
    dst = ControlBlock(name="V1Port", n_inports=1, n_outports=0, inport_names=["V1PortIn"])
    model.add_block([src, dst])

    signal = model.connect(
        from_block=src,
        from_outport="V1Out",
        to_block=dst,
        to_inport="V1PortIn",
        signal=ControlSignal("V1Signal", 1.0),
    )
    assert signal.name == "V1Signal"
    assert signal.src_block_name == "V1Source"
    assert signal.dst_block_name == "V1Port"
    assert signal.src_port_idx == 0
    assert signal.dst_port_idx == 0

    edge_data = model.graph.get_edge_data("V1Source", "V1Port")
    assert edge_data is not None
    assert signal.name in edge_data
    assert edge_data[signal.name]["signal"] is signal


def test_control_model_connect_adds_missing_blocks():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])

    signal = model.connect(src, "SrcOut", dst, "DstIn")

    assert model.graph.nodes["Src"]["block"] is src
    assert model.graph.nodes["Dst"]["block"] is dst
    assert model.graph.has_edge("Src", "Dst", key=signal.name)


def test_control_model_connect_rejects_duplicate_signal_names():
    model = ControlModel("test_control_model")
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])
    model.add(src, dst)

    model.connect(src, "SrcOut", dst, "DstIn", signal=ControlSignal("sig", 1.0))
    with pytest.raises(ValueError, match="Control signal 'sig' already exists"):
        model.connect(src, "SrcOut", dst, "DstIn", signal=ControlSignal("sig", 2.0))


def test_control_model_initialize_rejects_duplicate_signal_names():
    src = ControlBlock(name="Src", n_inports=0, n_outports=1, outport_names=["SrcOut"])
    dst = ControlBlock(name="Dst", n_inports=1, n_outports=0, inport_names=["DstIn"])
    sig1 = ControlSignal("dup_sig", 1.0)
    sig2 = ControlSignal("dup_sig", 2.0)

    graph = nx.MultiDiGraph()
    graph.add_node(src.name, block=src)
    graph.add_node(dst.name, block=dst)
    graph.add_edge(src.name, dst.name, key="e1", signal=sig1)
    graph.add_edge(src.name, dst.name, key="e2", signal=sig2)

    model = ControlModel("test_control_model", graph)
    with pytest.raises(ValueError, match="Duplicate control signal name 'dup_sig'"):
        model.initialize()


def test_control_model_initialize_ignores_nodes_without_control_blocks():
    model = ControlModel("test_control_model")
    model.graph.add_node("junk", block="not a block")
    model.add_block(ControlBlock(name="P", n_inports=0, n_outports=1, outport_names=["POut"], outport_shapes=[(1,)]))
    model.initialize()

    assert [b.name for b in model.blocks.items] == ["P"]


def test_control_model_compile_input_function_builds_u_vector_from_signals():
    model = _build_model_with_two_sources()

    model.compile_input_function(["V5Port", "I1Port"])
    assert model.get_port_order() == ["V5Port", "I1Port"]

    u0 = model.get_input_vector(0.0)
    u1 = model.get_input_vector(123.0)

    assert u0.shape == (2,)
    assert u0.tolist() == [5.0, 1.0]
    assert u1.tolist() == [5.0, 1.0]


def test_control_model_compile_input_function_rejects_multiple_drivers():
    model = ControlModel("test_control_model")
    dst = ControlBlock(name="P", n_inports=1, n_outports=0, inport_names=["PIn"])
    s1 = ControlBlock(name="S1", n_inports=0, n_outports=1, outport_names=["S1Out"])
    s2 = ControlBlock(name="S2", n_inports=0, n_outports=1, outport_names=["S2Out"])
    model.add_block([dst, s1, s2])

    model.connect(
        from_block=s1,
        from_outport="S1Out",
        to_block=dst,
        to_inport="PIn",
        signal=ControlSignal("sig1", 1.0),
    )
    model.connect(
        from_block=s2,
        from_outport="S2Out",
        to_block=dst,
        to_inport="PIn",
        signal=ControlSignal("sig2", 2.0),
    )

    with pytest.raises(ValueError, match="multiple driving signals"):
        model.compile_input_function(["P"])


def test_control_model_get_input_vector_requires_compile():
    model = ControlModel("test_control_model")
    with pytest.raises(RuntimeError, match="compile_input_function"):
        model.get_input_vector(0.0)


def test_control_model_interconnect_fanout_inputs():
    model = ControlModel("fanout_input_model")

    meas = InPort(name="U", outport_shapes=[(1,)])
    bias = Constant(name="Bias", value=1.5)
    gain_a = Gain(name="GainA", gain=2.0)
    gain_b = Gain(name="GainB", gain=-1.0)
    gain_c = Gain(name="GainC", gain=0.5)
    gain_d = Gain(name="GainD", gain=3.0)
    out_a = OutPort(name="OutA")
    out_b = OutPort(name="OutB")
    out_c = OutPort(name="OutC")
    out_d = OutPort(name="OutD")

    model.add(meas, bias, gain_a, gain_b, gain_c, gain_d, out_a, out_b, out_c, out_d)

    with model:
        meas.outports[0] >> gain_a.inports[0]
        meas.outports[0] >> gain_b.inports[0]
        bias.outports[0] >> gain_c.inports[0]
        bias.outports[0] >> gain_d.inports[0]
        gain_a.outports[0] >> out_a.inports[0]
        gain_b.outports[0] >> out_b.inports[0]
        gain_c.outports[0] >> out_c.inports[0]
        gain_d.outports[0] >> out_d.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert overall.ninputs == 2
    assert set(overall.input_labels) == {"U", "Bias"}


def test_control_model_unconnected_inports_returns_missing_indices():
    model = ControlModel("test_control_model")

    sum4 = Sum(name="Sum4", n_inports=4, signs=[1, 1, 1, 1])
    prod5 = Product(name="Prod5", n_inports=5)
    fully_connected = Sum(name="Sum2", n_inports=2)
    floating_out = OutPort(name="OutFree")

    sum_src_0 = Constant(name="SumSrc0", value=1.0)
    sum_src_1 = Constant(name="SumSrc1", value=2.0)
    sum_src_3 = Constant(name="SumSrc3", value=3.0)

    prod_src_0 = Constant(name="ProdSrc0", value=1.0)
    prod_src_2 = Constant(name="ProdSrc2", value=2.0)
    prod_src_4 = Constant(name="ProdSrc4", value=3.0)

    full_src_0 = Constant(name="FullSrc0", value=1.0)
    full_src_1 = Constant(name="FullSrc1", value=2.0)

    model.add(
        sum4,
        prod5,
        fully_connected,
        floating_out,
        sum_src_0,
        sum_src_1,
        sum_src_3,
        prod_src_0,
        prod_src_2,
        prod_src_4,
        full_src_0,
        full_src_1,
    )

    model.connect(sum_src_0.outports[0], sum4.inports[0])
    model.connect(sum_src_1.outports[0], sum4.inports[1])
    model.connect(sum_src_3.outports[0], sum4.inports[3])

    model.connect(prod_src_0.outports[0], prod5.inports[0])
    model.connect(prod_src_2.outports[0], prod5.inports[2])
    model.connect(prod_src_4.outports[0], prod5.inports[4])

    model.connect(full_src_0.outports[0], fully_connected.inports[0])
    model.connect(full_src_1.outports[0], fully_connected.inports[1])

    unconnected = model.unconnected_inports()

    names = [block.name for block in unconnected.items]
    assert set(names) == {"Sum4", "Prod5"}

    idx_by_name = {block.name: idx for block, idx in zip(unconnected.items, unconnected.idx)}
    assert idx_by_name["Sum4"] == [2]
    assert idx_by_name["Prod5"] == [1, 3]


def test_control_model_io_ref_connections_with_available_blocks():
    model = ControlModel("test_control_model")

    meas = InPort(name="Meas")
    command = OutPort(name="Cmd")
    summer = Sum(name="Summer", signs=[1, -1], n_inports=2)
    integrator = Integrator(name="Int", x_init=0.0)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[2.0]], C=[[3.0]], D=[[4.0]])
    bias = Constant(name="Bias", value=0.25)

    model.add(meas, command, summer, integrator, plant, bias)

    sig_meas = model.connect(meas.outports[0], summer.inports[0], signal=ControlSignal("sig_meas"))
    with model:
        sig_bias = bias.outports[0] >> summer.inports[1]
        sig_sum_int = summer.outports[0] >> integrator.inports[0]
        sig_int_plant = integrator.outports[0] >> plant.inports[0]
        sig_plant_cmd = plant.outports[0] >> command.inports[0]

    assert sig_meas.src_block_name == "Meas"
    assert sig_meas.dst_block_name == "Summer"
    assert sig_meas.dst_port_name == "u1"
    assert sig_bias.src_port_name == "y"
    assert sig_bias.dst_port_name == "u2"
    assert sig_sum_int.dst_block_name == "Int"
    assert sig_int_plant.dst_port_idx == 0
    assert sig_plant_cmd.dst_port_name == "u"


def test_control_model_auto_add_blocks_in_context():
    model = ControlModel("test_control_model")

    with model:
        src = Constant(name="Src", value=1.0)
        dst = OutPort(name="Out")
        src.outports[0] >> dst.inports[0]

    assert model.get_block("Src") is src
    assert model.get_block("Out") is dst


def test_propagate_signal_shapes_dag():
    model = ControlModel("test_control_model")

    source = Constant(name="Src", value=[[1.0], [2.0]])
    gain = Gain(name="G", gain=[[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]], elementwise=False)
    sink = OutPort(name="Sink")
    model.add(source, gain, sink)

    sig_src_gain = model.connect(source.outports[0], gain.inports[0], signal=ControlSignal("sig_src_gain"))
    sig_gain_sink = model.connect(gain.outports[0], sink.inports[0], signal=ControlSignal("sig_gain_sink"))

    model.propagate_signal_shapes()

    assert source.sim_info.outport_shapes == [(2, 1)]
    assert sig_src_gain.sim_info.signal_shape == [(2, 1)]
    assert gain.sim_info.inport_shapes == [(2, 1)]
    assert gain.sim_info.outport_shapes == [(3, 1)]
    assert sig_gain_sink.sim_info.signal_shape == [(3, 1)]
    assert sink.sim_info.inport_shapes == [(3, 1)]


def test_propagate_signal_shapes_resolves_simple_loop():
    """Shapes resolve around a feedback loop; the Integrator keeps it free of algebraic loops."""
    model = ControlModel("test_control_model")

    summer = Sum(name="Summer", signs="+", n_inports=1)
    gain = Gain(name="Gain", gain=2.0)
    integrator = Integrator(name="Int")
    model.add(summer, gain, integrator)

    sig_sum_gain = model.connect(
        summer.outports[0],
        gain.inports[0],
        signal=ControlSignal("sig_sum_gain"),
    )
    sig_gain_int = model.connect(
        gain.outports[0],
        integrator.inports[0],
        signal=ControlSignal("sig_gain_int"),
    )
    sig_int_sum = model.connect(
        integrator.outports[0],
        summer.inports[0],
        signal=ControlSignal("sig_int_sum"),
    )

    model.propagate_signal_shapes()

    for block in (summer, gain, integrator):
        assert block.sim_info.inport_shapes == [(1,)]
        assert block.sim_info.outport_shapes == [(1,)]
    for signal in (sig_sum_gain, sig_gain_int, sig_int_sum):
        assert signal.sim_info.signal_shape == [(1,)]


def test_propagate_signal_shapes_requires_outport_shapes_on_start_block():
    model = ControlModel("test_control_model")

    start = ControlBlock(name="Start", n_inports=0, n_outports=1, outport_names=["y"])
    sink = OutPort(name="Sink")
    model.add(start, sink)

    model.connect(start.outports[0], sink.inports[0], signal=ControlSignal("sig_start_sink"))

    with pytest.raises(ValueError, match="ControlBlock"):
        model.propagate_signal_shapes()


def test_propagate_signal_shapes_validates_input_shape_mismatch():
    model = ControlModel("test_control_model")

    source = Constant(name="Src", value=[1.0, 2.0, 3.0])
    dst = ControlBlock(
        name="Dst",
        n_inports=1,
        n_outports=1,
        inport_shapes=[(2,)],
        outport_shapes=[(2,)],
        inport_names=["u"],
        outport_names=["y"],
    )
    model.add(source, dst)

    model.connect(source.outports[0], dst.inports[0], signal=ControlSignal("sig_src_dst"))

    with pytest.raises(AssertionError, match="Inport shape mismatch"):
        model.propagate_signal_shapes()


def test_propagate_signal_shapes_scalar_constant_matrix_gain():
    model = ControlModel("test_control_model")

    source = Constant(name="Src", value=3.14)
    gain = Gain(name="G", gain=[[1.0, 0.0], [0.0, 1.0]], elementwise=False)
    sink = OutPort(name="Sink")
    model.add(source, gain, sink)

    sig_src_gain = model.connect(source.outports[0], gain.inports[0], signal=ControlSignal("sig_src_gain"))
    sig_gain_sink = model.connect(gain.outports[0], sink.inports[0], signal=ControlSignal("sig_gain_sink"))

    model.propagate_signal_shapes()

    assert source.sim_info.outport_shapes == [(1,)]
    assert sig_src_gain.sim_info.signal_shape == [(1,)]
    assert gain.sim_info.inport_shapes == [(1,)]
    assert gain.sim_info.outport_shapes == [(2, 2)]
    assert sig_gain_sink.sim_info.signal_shape == [(2, 2)]
    assert sink.sim_info.inport_shapes == [(2, 2)]


def test_propagate_signal_shapes_matrix_constant_scalar_gain():
    model = ControlModel("test_control_model")

    source = Constant(name="Src", value=[[1.0, 2.0], [3.0, 4.0]])
    gain = Gain(name="G", gain=2.0)  # scalar gain, elementwise default True
    sink = OutPort(name="Sink")
    model.add(source, gain, sink)

    sig_src_gain = model.connect(source.outports[0], gain.inports[0], signal=ControlSignal("sig_src_gain"))
    sig_gain_sink = model.connect(gain.outports[0], sink.inports[0], signal=ControlSignal("sig_gain_sink"))

    model.propagate_signal_shapes()

    assert source.sim_info.outport_shapes == [(2, 2)]
    assert sig_src_gain.sim_info.signal_shape == [(2, 2)]
    assert gain.sim_info.inport_shapes == [(2, 2)]
    assert gain.sim_info.outport_shapes == [(2, 2)]
    assert sig_gain_sink.sim_info.signal_shape == [(2, 2)]
    assert sink.sim_info.inport_shapes == [(2, 2)]


# --- VarList order: blocks and signals in evaluation order ---------------------------------


def _assert_evaluation_order(model):
    """Every block comes after the blocks that drive it through direct feedthrough."""
    position = {name: idx for idx, name in enumerate(model.blocks.names)}
    blocks = model.blocks.name_to_item_map
    for signal in model.signals:
        if blocks[signal.dst_block_name].direct_feedthrough:
            assert position[signal.src_block_name] < position[signal.dst_block_name], signal.name


def test_direct_feedthrough_of_blocks():
    assert Gain(name="G").direct_feedthrough
    assert Sum(name="S").direct_feedthrough
    assert Mux(name="M").direct_feedthrough
    assert Product(name="P").direct_feedthrough
    assert Sin(name="Sn").direct_feedthrough
    assert OutPort(name="O").direct_feedthrough  # its input is the system output
    assert not InPort(name="I", outport_shapes=[(1,)]).direct_feedthrough
    assert not Constant(name="C", value=1.0).direct_feedthrough
    assert not Integrator(name="Int").direct_feedthrough
    assert not StateSpaceModel(name="P0", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]]).direct_feedthrough
    assert StateSpaceModel(name="P1", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.5]]).direct_feedthrough


def test_blocks_varlist_is_in_evaluation_order():
    """Blocks added against the signal flow are reordered; ties keep the order of adding."""
    model = ControlModel("order_test")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    sin_block = Sin(name="Sin")
    plant = StateSpaceModel(name="Plant", A=[[-2.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]])
    out = OutPort(name="Out")
    model.add(out, plant, sin_block, ref)
    with model:
        ref.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    # Plant (D = 0) needs no earlier block and was added before Ref; Out reads Plant, Sin reads Ref.
    assert model.blocks.names == ["Plant", "Out", "Ref", "Sin"]
    assert model.signals.names == ["Plant__y__Out__u", "Ref__y__Sin__u", "Sin__y__Plant__u"]
    _assert_evaluation_order(model)


def test_blocks_varlist_keeps_an_order_that_is_already_valid():
    model = ControlModel("order_kept")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    gain = Gain(name="G", gain=2.0)
    sin_block = Sin(name="Sin")
    out = OutPort(name="Out")
    model.add(ref, gain, sin_block, out)
    with model:
        sin_block.outports[0] >> out.inports[0]
        gain.outports[0] >> sin_block.inports[0]
        ref.outports[0] >> gain.inports[0]
    model.initialize()

    assert model.blocks.names == ["Ref", "G", "Sin", "Out"]
    assert model.signals.names == ["Ref__y__G__u", "G__y__Sin__u", "Sin__y__Out__u"]


def test_signals_varlist_ordered_by_source_block_then_port():
    model = ControlModel("signal_order")
    a = InPort(name="A", outport_shapes=[(1,)])
    b = InPort(name="B", outport_shapes=[(1,)])
    mux = Mux(name="M", n_inports=2)
    summer = Sum(name="S", signs="++")
    out_mux = OutPort(name="OutM")
    out_sum = OutPort(name="OutS")
    model.add(a, b, mux, summer, out_mux, out_sum)
    with model:
        summer.outports[0] >> out_sum.inports[0]
        mux.outports[0] >> out_mux.inports[0]
        b.outports[0] >> summer.inports[1]
        b.outports[0] >> mux.inports[1]
        a.outports[0] >> summer.inports[0]
        a.outports[0] >> mux.inports[0]
    model.initialize()

    assert model.blocks.names == ["A", "B", "M", "S", "OutM", "OutS"]
    assert model.signals.names == [
        "A__y__M__u1",
        "A__y__S__u1",
        "B__y__M__u2",
        "B__y__S__u2",
        "M__y__OutM__u",
        "S__y__OutS__u",
    ]


def test_feedback_loop_through_a_state_block_is_accepted():
    """A loop closed through a block without direct feedthrough is not an algebraic loop."""
    model = ControlModel("feedback_ok")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="S", signs="+-")
    controller = Gain(name="K", gain=3.0)
    plant = Integrator(name="Plant")
    out = OutPort(name="Out")
    model.add(ref, summer, controller, plant, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        summer.outports[0] >> controller.inports[0]
        controller.outports[0] >> plant.inports[0]
        plant.outports[0] >> summer.inports[1]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    assert model.blocks.names == ["Ref", "Plant", "S", "K", "Out"]
    _assert_evaluation_order(model)


def _algebraic_loop_model(loop_block):
    """Ref -> Sum -> loop_block -> Sum (feedback) -> Out."""
    model = ControlModel("algebraic_loop")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="S", signs="++", outport_shapes=[(1,)])
    out = OutPort(name="Out")
    model.add(ref, summer, loop_block, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        summer.outports[0] >> loop_block.inports[0]
        loop_block.outports[0] >> summer.inports[1]
        summer.outports[0] >> out.inports[0]
    return model


@pytest.mark.parametrize(
    "loop_block",
    [
        Gain(name="G", gain=0.5),
        Sin(name="Sn"),
        StateSpaceModel(name="P", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.5]]),
    ],
    ids=["gain", "sin", "state_space_with_feedthrough"],
)
def test_algebraic_loop_is_rejected(loop_block):
    model = _algebraic_loop_model(loop_block)
    with pytest.raises(ValueError, match=rf"Algebraic loop .*\[S, {loop_block.name}\]"):
        model.initialize()


def test_algebraic_self_loop_is_rejected():
    model = ControlModel("self_loop")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="S", signs="++", outport_shapes=[(1,)])
    model.add(ref, summer)
    with model:
        ref.outports[0] >> summer.inports[0]
        summer.outports[0] >> summer.inports[1]
    with pytest.raises(ValueError, match=r"Algebraic loop .*\[S\]"):
        model.initialize()



def test_control_model_x_init_follows_the_block_varlist():
    """x_init holds one value per state, block by block in the order of blocks.state_items."""
    model = ControlModel("x_init_order")
    # "lead" is added first, but it has direct feedthrough from "integ", so the
    # block VarList (evaluation order) puts it after "integ".
    lead = StateSpaceModel("lead", A=-1.0, B=1.0, C=1.0, D=1.0, x_init=5.0)
    integ = Integrator("integ", x_init=2.0)
    src = Constant("src", value=1.0)
    gain = Gain("gain", gain=1.0)  # no states: no entry
    out = OutPort("out")
    filt = StateSpaceModel(
        "filt", A=[[-1.0, 0.0], [0.0, -2.0]], B=[[1.0], [1.0]], C=[[1.0, 1.0]], D=[[0.0]], x_init=[3.0, 4.0]
    )
    out_filt = OutPort("out_filt")
    model.add(lead, integ, src, gain, out, filt, out_filt)
    with model:
        src.outports[0] >> integ.inports[0]
        integ.outports[0] >> lead.inports[0]
        lead.outports[0] >> gain.inports[0]
        gain.outports[0] >> out.inports[0]
        src.outports[0] >> filt.inports[0]
        filt.outports[0] >> out_filt.inports[0]
    model.initialize()

    assert [block.name for block in model.blocks.state_items] == ["integ", "lead", "filt"]
    assert model.x_init == [2.0, 5.0, 3.0, 4.0]


def test_control_model_x_init_is_zero_without_block_x_init_and_checks_its_size():
    """A block with states but no x_init starts at zero; an x_init of the wrong size is rejected."""
    model = ControlModel("x_init_custom")
    block = ControlBlock(name="custom", n_states=2)
    model.add(block)
    assert model.x_init == [0.0, 0.0]

    block.x_init = [1.0]  # one value for two states
    with pytest.raises(ValueError, match="'custom' has 2 state"):
        _ = model.x_init
