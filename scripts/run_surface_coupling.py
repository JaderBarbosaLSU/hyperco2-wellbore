"""Coupled wellbore + surface-loop verification (handoff note Sec. 6.2).

Cases V1-V4 run the HyperCO2 well (as a 1-D HEM domain) coupled to the
L1 surface network with gravity OFF and all walls adiabatic. V1, V3 and
V4 end two-phase at equal pressure, so the path-independent L0 mixed
balance is the exact reference and the coupled model must land on it at
ANY spatial resolution; V2 ends single-phase (well cools by expansion,
receiver heats by compression), the mixed endpoint is NOT the
reference, and only conservation is checked. H2 then runs the charging
case WITH gravity: L1 provides no valid reference there (the handoff
note records the lumped well's internal inconsistency), so HyperCO2 is
the reference and the comparison with L1 is qualitative.

Well volume matches the L1 sketch value (3500 gal) at the 2,000-ft
depth by adjusting the bore diameter. In-well friction is off for the
V cases (L1 has none inside nodes); the connection model carries all
resistance, inertia and the L1 choked-flow cap.

Outputs -> results/surface/.
"""

import json
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyperbolic1d.realfluid import SpanWagnerCO2
from hyperbolic1d.surface import GAL, PSI, l1_network
from hyperbolic1d.wellbore import AdiabaticWall
from hyperbolic1d.wellbore import ChokeValve, WellboreModel, WellGeometry

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "surface"
RES.mkdir(parents=True, exist_ok=True)

L_WELL = 609.6                                  # 2,000 ft
V_WELL = 3500.0 * GAL                           # L1 sketch volume
D_WELL = float(np.sqrt(4.0 * V_WELL / (np.pi * L_WELL)))
T25 = 298.15

L0 = {"V1": (685.7, 12.0), "V3": (621.3, 8.0), "V4": (645.8, 9.6)}
L1F = {"V1": (686.0, 12.0), "V2": (599.0, 6.6),
       "V3": (621.0, 8.0), "V4": (646.0, 9.5)}

EOS = SpanWagnerCO2(two_phase=True)

CASES = {
    "V1": dict(p_well=1500.0, T_well=25.0, icU=("pt", 1500.0, 25.0),
               valves=dict(v2=True)),
    "V2": dict(p_well=800.0, T_well=25.0, icU=("pt", 1500.0, 25.0),
               valves=dict(v2=True)),
    "V3": dict(p_well=300.0, T_well=25.0, icU=("pt", 1500.0, 25.0),
               valves=dict(v1=True)),
    "V4": dict(p_well=300.0, T_well=25.0, icU=("sat", 25.0, 0.5),
               valves=dict(v1=True)),
}


def build(case, gravity=False):
    c = CASES[case]
    net = l1_network(EOS, adiabatic=True, **c["valves"])
    mode, a1, a2 = c["icU"]
    if mode == "pt":
        net.nodes["U"].set_state_pT(EOS, a1 * PSI, a2 + 273.15)
    else:
        net.nodes["U"].set_state_sat(a1 + 273.15, a2)
    net.nodes["D"].set_state_pT(EOS, 300.0 * PSI, T25)
    net.nodes["S"].set_state_pT(EOS, 300.0 * PSI, T25)
    m = WellboreModel(
        geometry=WellGeometry(depth=L_WELL, diameter=D_WELL),
        choke=ChokeValve(), eos=EOS, gravity=gravity, friction=gravity,
        n_cells=48, wall_model=AdiabaticWall(), allow_two_phase=True, surface=net)
    return m, net, c


def run_case(case, n_cells, t_end=900.0, gravity=False, tag=""):
    name = f"{case}{tag}_n{n_cells}"
    ckpt = RES / f"{name}.pkl"
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            return pickle.load(f)
    m, net, c = build(case, gravity)
    m.n_cells = n_cells
    A = np.pi / 4 * m.geometry.diameter ** 2
    init = "hydrostatic" if gravity else "uniform"
    if gravity:
        zc, V0 = m.initial_state(c["p_well"] * PSI, c["T_well"] + 273.15,
                                 init="hydrostatic")
        m_well0 = float(np.sum(V0[:, 0]) * (L_WELL / n_cells) * A)
    else:
        rho0, _ = EOS.rho_e_from_pT(c["p_well"] * PSI,
                                    c["T_well"] + 273.15)
        m_well0 = rho0 * A * L_WELL
    E_sur0 = net.total_energy()
    m_sur0 = net.total_mass()
    r = m.solve(c["p_well"] * PSI, c["T_well"] + 273.15, t_end,
                init=init, n_snapshots=31,
                hist_stride=50)
    out = dict(result=r, net=net,
               m_sur0=m_sur0, E_sur0=E_sur0, m_well0=m_well0,
               n_cells=n_cells, case=case, gravity=gravity)
    with open(ckpt, "wb") as f:
        pickle.dump(out, f)
    return out


def endpoint_report(out):
    r = out["result"]
    net = out["net"]
    case = out["case"]
    dz = L_WELL / out["n_cells"]
    A = V_WELL / L_WELL
    p_w = float(np.mean(r.p[-1])) / PSI
    T_w = float(np.mean(r.T[-1])) - 273.15
    m_w = float(r.mass[-1])
    sts = net.states()
    other = "D" if case in ("V1", "V2") else "U"
    p_n = sts[other]["p"] / PSI
    T_n = sts[other]["T"] - 273.15
    # conservation of the COUPLED system (well + all nodes)
    m_tot0 = out["m_sur0"] + float(out["m_well0"])
    m_tot1 = net.total_mass() + m_w
    dm = (m_tot1 - m_tot0) / m_tot0
    # energy: well total E from last snapshot conservative state is not
    # stored; use the budget identity instead: well dE = -int mdot*h0
    # (checked by r.energy_balance_error), surface dE = +int mdot*h0 by
    # construction, so the coupled error is bounded by the well budget.
    line = (f"{case} n={out['n_cells']:3d}: well {p_w:7.1f} psi "
            f"{T_w:6.2f} C (m={m_w:6.0f} kg) | {other} {p_n:7.1f} psi "
            f"{T_n:6.2f} C | dm_total={dm:+.2e} "
            f"| well budgets m={r.mass_balance_error:+.1e} "
            f"E={r.energy_balance_error:+.1e}")
    if case in L0:
        line += (f" | L0 {L0[case][0]:.1f}/{L0[case][1]:.1f}"
                 f" | L1 {L1F[case][0]:.0f}/{L1F[case][1]:.1f}")
    return line, (p_w, T_w)


if __name__ == "__main__":
    print(f"well: D={D_WELL*1000:.1f} mm, V={V_WELL/GAL:.0f} gal",
          flush=True)
    lines = []
    for case in ("V1", "V2", "V3", "V4"):
        for n in (24, 48):
            out = run_case(case, n)
            line, _ = endpoint_report(out)
            print(line, flush=True)
            lines.append(line)

    # V3 time histories figure
    out = run_case("V3", 48)
    r, net = out["result"], out["net"]
    H = net.history
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].plot(r.t_hist / 60, r.p_wellhead / PSI, label="wellhead")
    axes[0].plot(np.array(H["t"]) / 60, np.array(H["U_p"]) / PSI,
                 label="U reels")
    axes[0].set_ylabel("$p$ [psi]")
    axes[0].legend(fontsize=8)
    axes[1].plot(np.array(H["t"]) / 60, H["md_V1"])
    axes[1].set_ylabel(r"$\dot m_{V1}$ [kg/s]")
    axes[2].plot(r.t_hist / 60, r.T_wellhead - 273.15, label="wellhead T")
    axes[2].plot(np.array(H["t"]) / 60,
                 np.array(H["U_T"]) - 273.15, label="U reels T")
    axes[2].set_ylabel(r"$T$ [$^\circ$C]")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("$t$ [min]")
        ax.grid(alpha=0.3)
    fig.suptitle("V3: liquid charging of the gas-filled well "
                 "(coupled, gravity off, adiabatic)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "V3_histories.png", dpi=150)

    # H2: charging WITH gravity -- HyperCO2 is the reference
    out = run_case("V3", 96, t_end=900.0, gravity=True, tag="H2")
    r = out["result"]
    zeta_ft = (L_WELL - r.z) / 0.3048
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    ks = [np.argmin(abs(r.snap_times - s)) for s in (30, 120, 300, 900)]
    for k in ks:
        lab = f"{r.snap_times[k]:.0f} s"
        axes[0].plot(r.p[k] / PSI, zeta_ft, label=lab)
        axes[1].plot(r.T[k] - 273.15, zeta_ft)
        axes[2].plot(r.x[k], zeta_ft)
    axes[0].set_xlabel("$p$ [psi]")
    axes[1].set_xlabel(r"$T$ [$^\circ$C]")
    axes[2].set_xlabel("vapor quality $x$ [-]")
    axes[0].set_ylabel(r"depth $\zeta$ [ft]")
    axes[0].set_ylim(2000, 0)
    axes[0].legend(fontsize=8, title="$t$")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("H2: liquid charging with gravity (HyperCO2 reference; "
                 "no-slip HEM -- see handoff-note caveat)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "H2_profiles.png", dpi=150)
    pwh = float(np.mean(r.p[-1][-2:])) / PSI
    pbh = float(np.mean(r.p[-1][:2])) / PSI
    print(f"H2 (gravity, n=96): final p_wh={pwh:.0f} psi "
          f"p_bh={pbh:.0f} psi m_well={r.mass[-1]:.0f} kg "
          f"(L1 lumped: 650/1033, 5850 kg) "
          f"budgets m={r.mass_balance_error:.1e} "
          f"E={r.energy_balance_error:.1e}", flush=True)
    (RES / "endpoints.txt").write_text("\n".join(lines) + "\n")
    print("done", flush=True)
