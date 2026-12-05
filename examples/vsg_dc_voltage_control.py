"""VSG swing equation with a DC-link voltage PI controller, as a standalone control diagram.

The block diagram built here is pure control (no electrical model):

    inputs : P_ref, P_ac, V_dc_sq        (InPorts)
    outputs: w, theta                    (OutPorts)

    V_dc_sq - V_dc_n_sq -> PI (k_dc_P + k_dc_I/s)  -> P_dc
    (P_ref - P_ac + P_dc) / w_n                    -> T_ref
    T_ref + D * (w_n - w)                          -> T_sum
    T_sum / J -> 1/s -> w -> 1/s -> theta

``w`` feeds back into the damping term, so the only algebraic path is broken by
the two integrators.
"""

from math import pi

import matplotlib.pyplot as plt
import numpy as np
import control as ct

from pecanet.control import (
    Constant,
    ControlModel,
    ControlODE,
    Gain,
    InPort,
    Integrator,
    OutPort,
    Sum,
)


def build_control_model(
    *,
    w_n: float = 2 * pi * 50,
    J: float = None,
    D: float = None,
    k_dc_P: float = 1.0,
    k_dc_I: float = 0.5,
    v_dc_n_sq: float = 1.0,
    w_init: float = None,
    theta_init: float = 0.0,
) -> ControlModel:
    """Build the VSG / DC-link voltage control diagram.

    Args:
        w_n: Nominal angular frequency in rad/s; also sets the ``1/w`` gain.
        J: VSG inertia constant. Defaults to ``D * 2e-3`` (filter time constant).
        D: VSG damping constant. Defaults to ``1 / (0.05 * w_n**2)``.
        k_dc_P: Proportional gain of the DC-link voltage controller.
        k_dc_I: Integral gain of the DC-link voltage controller.
        v_dc_n_sq: Squared nominal DC-link voltage (the ``1`` constant).
        w_init: Initial frequency of the swing integrator. Defaults to ``w_n``.
        theta_init: Initial angle of the angle integrator.

    Returns:
        ControlModel: The initialized control model.
    """
    if D is None:
        D = 1 / (0.05 * w_n**2)
    if J is None:
        J = D * 2e-3
    if w_init is None:
        w_init = w_n

    cm = ControlModel("vsg_dc_voltage_control")
    with cm:
        # --- Boundary ports ---
        in_p_ref = InPort(name="P_ref", outport_shapes=[(1,)])
        in_p_ac = InPort(name="P_ac", outport_shapes=[(1,)])
        in_v_dc_sq = InPort(name="V_dc_sq", outport_shapes=[(1,)])
        out_w = OutPort(name="w", is_system_output=True)
        out_theta = OutPort(name="theta", is_system_output=True)

        # --- DC-link voltage PI controller ---
        const_v_dc_n_sq = Constant(name="V_dc_n_sq", value=v_dc_n_sq)
        sum_v_dc_err = Sum(name="sum_v_dc_err", signs="+-", n_inports=2)
        gain_dc_p = Gain(name="gain_k_dc_P", gain=k_dc_P)
        integ_v_dc_err = Integrator(name="integ_v_dc_err", x_init=0.0)
        gain_dc_i = Gain(name="gain_k_dc_I", gain=k_dc_I)
        sum_dc_pi = Sum(name="sum_dc_pi", signs="++", n_inports=2)

        # --- Swing equation ---
        sum_p = Sum(name="sum_p", signs="+-+", n_inports=3)
        gain_inv_w = Gain(name="gain_inv_w", gain=1 / w_n)
        const_w_n = Constant(name="const_w_n", value=w_n)
        sum_delta_w = Sum(name="sum_delta_w", signs="+-", n_inports=2)
        gain_damp = Gain(name="gain_D", gain=D)
        sum_torque = Sum(name="sum_torque", signs="++", n_inports=2)
        gain_inv_j = Gain(name="gain_inv_J", gain=1 / J)
        integ_w = Integrator(name="integ_w", x_init=w_init)
        integ_theta = Integrator(name="integ_theta", x_init=theta_init)

        # --- Connections: DC-link voltage PI ---
        in_v_dc_sq.out[0] >> sum_v_dc_err.inp[0]
        const_v_dc_n_sq.out[0] >> sum_v_dc_err.inp[1]
        sum_v_dc_err.out[0] >> gain_dc_p.inp[0]
        sum_v_dc_err.out[0] >> integ_v_dc_err.inp[0]
        integ_v_dc_err.out[0] >> gain_dc_i.inp[0]
        gain_dc_p.out[0] >> sum_dc_pi.inp[0]
        gain_dc_i.out[0] >> sum_dc_pi.inp[1]

        # --- Connections: power balance -> reference torque ---
        in_p_ref.out[0] >> sum_p.inp[0]
        in_p_ac.out[0] >> sum_p.inp[1]
        sum_dc_pi.out[0] >> sum_p.inp[2]
        sum_p.out[0] >> gain_inv_w.inp[0]
        gain_inv_w.out[0] >> sum_torque.inp[0]

        # --- Connections: damping ---
        const_w_n.out[0] >> sum_delta_w.inp[0]
        integ_w.out[0] >> sum_delta_w.inp[1]
        sum_delta_w.out[0] >> gain_damp.inp[0]
        gain_damp.out[0] >> sum_torque.inp[1]

        # --- Connections: swing integration and angle ---
        sum_torque.out[0] >> gain_inv_j.inp[0]
        gain_inv_j.out[0] >> integ_w.inp[0]
        integ_w.out[0] >> out_w.inp[0]
        integ_w.out[0] >> integ_theta.inp[0]
        integ_theta.out[0] >> out_theta.inp[0]

    cm.initialize()
    return cm


def simulate(model: ControlModel, t, u_ext, **solver_options):
    """Simulate the standalone control model with python-control.

    Args:
        model: An initialized ControlModel.
        t: 1D time vector.
        u_ext: External inputs, shape (n_inports, len(t)), in the order of the
            model's InPorts (``model.blocks.inports``).
        **solver_options: Passed to ``control.input_output_response`` (e.g.
            ``rtol`` / ``atol``). The swing loop has a time constant of J/D, so
            the solver defaults (rtol=1e-3) visibly drift; the caller should
            tighten them.

    Returns:
        control.TimeResponseData: The response, with outputs in OutPort order.
    """
    ode = ControlODE(model)
    overall = ode.interconnect_overall_io_system()

    n_ext = len(model.blocks.inports)
    u_ext = np.atleast_2d(np.asarray(u_ext, dtype=float))
    if u_ext.shape != (n_ext, len(t)):
        raise ValueError(f"u_ext must have shape {(n_ext, len(t))}, got {u_ext.shape}")

    # The overall system's inputs are the InPorts followed by the internal sources.
    internal = np.stack(
        [
            np.concatenate([np.ravel(v, order="C") for v in ode.evaluate_internal_sources(ti)])
            for ti in t
        ],
        axis=1,
    )
    u = np.vstack((u_ext, internal))
    return ct.input_output_response(overall, t, u, X0=ode.x_init, squeeze=False,
                                    solve_ivp_kwargs=solver_options or None)


def main():
    """Simulate a P_ref step and a DC-link voltage dip, then plot w and theta."""
    model = build_control_model()

    t = np.linspace(0.0, 2.0, 2001)
    p_ref = np.where(t >= 0.5, 1.0, 0.0)
    p_ac = np.zeros_like(t)
    v_dc_sq = np.where(t >= 1.0, 0.9, 1.0)

    response = simulate(model, t, np.vstack((p_ref, p_ac, v_dc_sq)), rtol=1e-9, atol=1e-10)

    print("inputs :", [port.name for port in model.blocks.inports])
    print("outputs:", [port.name for port in model.blocks.outports])
    print("states :", [block.name for block in model.blocks.state_items])

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t, p_ref, label="P_ref")
    axes[0].plot(t, p_ac, label="P_ac")
    axes[0].plot(t, v_dc_sq, label="V_dc^2")
    axes[0].set_ylabel("inputs")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, response.outputs[0], label="w")
    axes[1].set_ylabel("w (rad/s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, response.outputs[1], label="theta")
    axes[2].set_ylabel("theta (rad)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
