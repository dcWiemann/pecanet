"""PI control of the load current of an L-C-L filter (single phase, DC reference).

Circuit::

    +-- L1 --+-- L2 -- A ->-+
    |        |              |
    V        C             R_L
    |        |              |
    +--------+--------------+  (ground)

The ammeter ``A`` measures the current ``i`` through ``L2`` into ``R_L``. A PI controller sets the
source voltage ``v = Kp e + Ki integral(e dt)`` from the error ``e = I_ref - i``.

Plant: ``i(s) / v(s) = 1 / (L1 L2 C s^3 + L1 C R_L s^2 + (L1 + L2) s + R_L)``. Below the L-C-L
resonance ``w_res = sqrt((L1 + L2) / (L1 L2 C))`` it is about ``1 / ((L1 + L2) s + R_L)``.

Design: the PI zero ``Ki / Kp`` is put on that pole, ``R_L / (L1 + L2)``, and the gain sets the
crossover ``w_c``: ``Kp = w_c (L1 + L2)``, ``Ki = w_c R_L``. The closed loop is then about first
order with the time constant ``1 / w_c``.

With the values below (w_res = 1049 rad/s = 167 Hz, w_c = 200 rad/s): Kp = 2.2 V/A,
Ki = 200 V/(A s), gain margin 12.4 dB, phase margin 80 deg. The current follows the 0 -> 1 A
step without overshoot (63 % after 4.3 ms, 2 % settling time 19 ms); the source voltage jumps by
Kp * 1 A = 2.2 V and settles at R_L * I_ref = 1 V.

``R_L`` is the only damping of the resonance (here ``R_L = sqrt(L2 / C)``). The closed-loop poles
add up to ``-R_L / L2`` for any ``Kp``, ``Ki``, so gain that speeds up the slow pole takes damping
from the resonance: the loop is stable only for ``Kp < R_L L1 / L2`` and
``Ki < (R_L + Kp) (R_L L1 - L2 Kp) / (L1 C R_L^2)`` (Routh-Hurwitz, see ``stability_limits()``).
"""

import matplotlib.pyplot as plt
import numpy as np

from pecanet.electrical import (
    Ammeter,
    Capacitor,
    Inductor,
    Resistor,
    VoltageSource,
    ElectricalModel,
)
from pecanet.control import InPort, OutPort, StateSpaceModel, Step, Sum, ControlModel
from pecanet.engine import Engine

from small_signal_utils import compute_small_signal_eigenvalues

# Circuit
L1 = 10e-3  # source-side inductance (H)
C = 1e-3  # filter capacitance (F)
L2 = 1e-3  # load-side inductance (H)
R_L = 1.0  # load resistance (Ohm), equal to sqrt(L2 / C): damps the L-C-L resonance

# PI controller
W_C = 200.0  # crossover (rad/s): closed-loop time constant 1 / W_C = 5 ms
K_P = W_C * (L1 + L2)  # 2.2 V/A
K_I = W_C * R_L  # 200 V/(A s): PI zero K_I / K_P = R_L / (L1 + L2) on the plant pole

# Reference step and simulation
I_REF = 1.0  # current reference after the step (A)
T_STEP = 0.01  # step time (s)
T_END = 0.1  # simulation end time (s)
MAX_STEP = 1e-4  # maximum solver step (s): resolves the 167 Hz resonance in the plot


def stability_limits(k_p=K_P):
    """Return the stability limits of the PI gains for the circuit values of this module.

    Routh-Hurwitz conditions for the closed-loop characteristic polynomial
    ``L1 L2 C s^4 + L1 C R_L s^3 + (L1 + L2) s^2 + (R_L + k_p) s + k_i``.

    Args:
        k_p (float): Proportional gain (V/A) at which the limit of the integral gain is evaluated.

    Returns:
        tuple[float, float]: ``(k_p_max, k_i_max)``: the loop is stable for ``0 < k_p < k_p_max``
        and ``0 < k_i < k_i_max`` (``k_i_max`` in V/(A s), for the given ``k_p``).
    """
    k_p_max = R_L * L1 / L2
    k_i_max = (R_L + k_p) * (R_L * L1 - L2 * k_p) / (L1 * C * R_L**2)
    return k_p_max, k_i_max


def build_models(k_p=K_P, k_i=K_I):
    """Build the control and electrical models of the PI current loop.

    Args:
        k_p (float): Proportional gain (V/A).
        k_i (float): Integral gain (V/(A s)).

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    em = ElectricalModel("lcl")
    em.add_node(0, is_ground=True)

    source = VoltageSource("V", control_port_name="V_cmd")
    inductor_1 = Inductor("L1", L1)
    capacitor = Capacitor("C", C)
    inductor_2 = Inductor("L2", L2)
    ammeter = Ammeter(name="A", control_port_name="I_meas")
    load = Resistor("R_L", R_L)

    em.add_component(source, p=1, n=0)
    em.add_component(inductor_1, p=1, n=2)
    em.add_component(capacitor, p=2, n=0)
    em.add_component(inductor_2, p=2, n=3)
    em.add_component(ammeter, p=3, n=4)
    em.add_component(load, p=4, n=0)

    cm = ControlModel("pi_ctrl")
    with cm:
        i_ref = Step("I_ref", t0=T_STEP, initial_value=0.0, final_value=I_REF)
        i_meas = InPort("I_meas")
        err = Sum("err", signs="+-")
        # PI as one state-space block: x' = k_i e, v = x + k_p e
        pi_ctrl = StateSpaceModel("PI", A=0.0, B=k_i, C=1.0, D=k_p)
        v_cmd = OutPort("V_cmd", is_system_output=True)

        i_ref.out[0] >> err.inp[0]
        i_meas.out[0] >> err.inp[1]
        err.out[0] >> pi_ctrl.inp[0]
        pi_ctrl.out[0] >> v_cmd.inp[0]

    return cm, em


def plot_results(result):
    """Plot the load current with its reference and the source voltage, stacked in one figure."""
    data = result["data"]
    t_ms = data["t"].to_numpy() * 1e3
    i_ref = np.where(data["t"].to_numpy() >= T_STEP, I_REF, 0.0)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(t_ms, i_ref, color="gray", linestyle="--", label="I_ref")
    axes[0].plot(t_ms, data["I_meas"], label="i (ammeter)")
    axes[0].set_ylabel("Current (A)")
    axes[0].legend()

    axes[1].plot(t_ms, data["V_cmd"])
    axes[1].set_ylabel("Source voltage (V)")
    axes[1].set_xlabel("Time (ms)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    """Simulate the reference step, print the gains, final values and eigenvalues, and plot."""
    control_model, electrical_model = build_models()
    engine = Engine(electrical_model, control_model)
    engine.settings.max_step_size = MAX_STEP
    engine.initialize()
    result = engine.run_simulation(t_span=(0.0, T_END))
    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))

    k_p_max, k_i_max = stability_limits()
    print(f"Kp = {K_P:.4g} V/A (stable below {k_p_max:.4g}), Ki = {K_I:.4g} V/(A s) (stable below {k_i_max:.4g})")
    data = result["data"]
    print(f"t = {T_END} s: i = {data['I_meas'].iloc[-1]:.4f} A, v = {data['V_cmd'].iloc[-1]:.4f} V")
    eigenvalues = compute_small_signal_eigenvalues(build_models)
    print("Closed-loop eigenvalues (1/s):", np.array2string(np.sort_complex(eigenvalues), precision=1))

    plot_results(result)


if __name__ == "__main__":
    main()
