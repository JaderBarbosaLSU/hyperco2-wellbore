"""Lumped surface-loop network coupled to the wellbore at the wellhead.

Python port of the L1 browser simulator (senior-design CO2 circulation
loop; handoff note "Surface Loop Coupling for HyperCO2", Dec 2026) with
the well replaced by the 1-D HyperCO2 domain. Nodes U (upstream reels),
D (downstream reels) and S (separator) are well-mixed (m, E)
accumulators with a steel wall node; connections are a valve in series
with a line (inertance + semi-implicit quadratic friction + a crude
choked-flow cap, |mdot| <= Av*sqrt(rho_up*p_up), kept deliberately
identical to L1 pending the HEM critical-flow upgrade). The wellhead
boundary condition follows the handoff note Sec. 5: for outflow, one
condition (the connection mass flow) is imposed and the face is closed
along the outgoing characteristic; for INFLOW two conditions are
imposed (mass flow and the total enthalpy h0 of the supplying node) and
the face pressure still comes from the interior through the
C+ compatibility relation p_f = p_i + rho_i a_i (u_i - u_f). The
boundary type follows the sign of the net connection flow at every
step, so flow reversal near pressure equalization is automatic.

Mass and energy are conserved exactly across the interface: the face
energy flux u_f (E_f + p_f) equals (mdot/A) * h0 with the same h0 that
is added to / removed from the surface node.

All property evaluations in the step loop use the wellbore's own
Span-Wagner tables (two_phase=True recommended; nodes freely enter the
dome). CoolProp is touched only at initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PSI = 6894.757293
GAL = 3.785411784e-3
FT = 0.3048
IN = 0.0254
CV2A = 1.699e-5          # Cv -> equivalent valve area [m^2]
CW_STEEL = 460.0         # J/(kg K)


# --------------------------------------------------------------- nodes
@dataclass
class SurfaceNode:
    """Well-mixed accumulator with a steel wall node (L1 semantics)."""
    name: str
    V: float                       # m^3
    Mw: float = 0.0                # wall heat capacity [J/K] (M*c)
    hiA: float = 0.0               # inner film conductance [W/K]
    hoA: float = 0.0               # outer film conductance [W/K]
    T_env: float = 298.15          # environment / formation [K]
    m: float = 0.0                 # kg
    E: float = 0.0                 # J (internal energy, no KE)
    Tw: float = 298.15             # wall temperature [K]

    def set_state_pT(self, eos, p, T):
        rho, e = eos.rho_e_from_pT(float(p), float(T))
        self.m = rho * self.V
        self.E = self.m * e
        self.Tw = float(T)

    def set_state_sat(self, T, phi_liquid):
        """Saturated mixture at T with liquid VOLUME fraction phi."""
        import CoolProp.CoolProp as CP
        rl = CP.PropsSI("D", "T", float(T), "Q", 0, "CO2")
        rv = CP.PropsSI("D", "T", float(T), "Q", 1, "CO2")
        el = CP.PropsSI("U", "T", float(T), "Q", 0, "CO2")
        ev = CP.PropsSI("U", "T", float(T), "Q", 1, "CO2")
        rho = phi_liquid * rl + (1.0 - phi_liquid) * rv
        xq = (1.0 / rho - 1.0 / rl) / (1.0 / rv - 1.0 / rl)
        e = (1.0 - xq) * el + xq * ev
        self.m = rho * self.V
        self.E = self.m * e
        self.Tw = float(T)


def reel_node(name, n, L_ft, id_in, wall_in, h_in, h_out, T_env):
    """Coiled-tubing reel set as a SurfaceNode (geometry per L1)."""
    D = id_in * IN
    L = L_ft * FT
    A = np.pi / 4 * D * D
    OD = D + 2 * wall_in * IN
    node = SurfaceNode(
        name=name, V=n * A * L,
        Mw=n * 7850.0 * np.pi / 4 * (OD * OD - D * D) * L * CW_STEEL,
        hiA=n * np.pi * D * L * h_in, hoA=n * np.pi * OD * L * h_out,
        T_env=T_env)
    node.reel = dict(n=n, D=D, L=L, A=A)
    return node


# --------------------------------------------------------- connections
@dataclass
class Connection:
    """Valve + line between node `a` and node `b` ('WELL' allowed)."""
    name: str
    a: str
    b: str
    Cv: float = 50.0
    K: float = 0.0                 # line friction coeff: dp = K*mdot^2/rho
    I: float = 0.0                 # inertance sum(L/A) [1/m]
    t0: float = 5.0                # opening start [s]
    ramp: float = 2.0              # opening ramp [s]
    frac: float = 1.0              # final opening fraction
    use: bool = False
    mdot: float = 0.0              # kg/s, positive a -> b

    def opening(self, t):
        if not self.use or t < self.t0:
            return 0.0
        return min(1.0, (t - self.t0) / max(self.ramp, 1e-6)) * self.frac

    def advance(self, dt, p_a, p_b, rho_a, rho_b, t, Z=0.0):
        """Semi-implicit momentum update (L1 step 1-4). Returns mdot.

        Z is the acoustic radiation impedance [Pa/(kg/s)] of a
        distributed volume this connection is attached to (rho*a/A at
        the coupling face): the face pressure the valve feels responds
        to CHANGES in the flow it drives, dp_eff = dp - Z*(mdot_new -
        mdot_old), an implicit linear damping of d(mdot)/dt that leaves
        the steady flow unbiased. Without it the explicit
        valve <-> boundary-cell coupling sustains (and at fine grids
        amplifies) the equalization oscillation -- observed as a V1
        endpoint ABOVE its initial pressure at n = 48; documented."""
        o = self.opening(t)
        if o <= 0.0:
            self.mdot = 0.0
            return 0.0
        Av = self.Cv * o * CV2A
        dp = p_a - p_b
        rho_up = rho_a if dp >= 0.0 else rho_b
        p_up = p_a if dp >= 0.0 else p_b
        R = 1.0 / (2.0 * Av * Av) + self.K
        aa = dt * R / (self.I * rho_up)
        cc = 1.0 + dt * Z / self.I
        bb = self.mdot * cc + dt * dp / self.I
        if bb >= 0.0:
            md = (-cc + np.sqrt(cc * cc + 4.0 * aa * bb)) / (2.0 * aa)
        else:
            md = -(-cc + np.sqrt(cc * cc - 4.0 * aa * bb)) / (2.0 * aa)
        mmax = Av * np.sqrt(rho_up * max(p_up, 1e3))
        if abs(md) > mmax:
            md = np.sign(md) * mmax
            self.choked_time += dt
        self.mdot = float(md)
        return self.mdot

    choked_time: float = 0.0


def line_inertance_K(reel, line_L, line_ID, f=0.02, phi=0.5):
    """L1 connection constants for a reel-backed connection."""
    A_line = np.pi / 4 * (line_ID * IN) ** 2
    K = f * phi * reel["L"] / reel["D"] / (2.0 * reel["n"] ** 2
                                           * reel["A"] ** 2)
    I = phi * reel["L"] / (reel["n"] * reel["A"]) + line_L * FT / A_line
    return K, I


# ------------------------------------------------------------- network
@dataclass
class SurfaceNetwork:
    """Surface nodes + connections, coupled at the wellhead.

    Connections with a == 'WELL' or b == 'WELL' exchange (mdot, h) with
    the wellbore boundary; the rest are internal. ``boundary_face``
    is called by WellboreModel.solve once per time step.
    """
    eos: object
    nodes: dict = field(default_factory=dict)
    connections: list = field(default_factory=list)
    adiabatic: bool = True
    record_stride: int = 20
    # machines (separator -> upstream), L1 semantics; off by default
    comp_on: bool = False
    comp_rate: float = 0.3
    comp_t0: float = 0.0
    comp_p_suction_min: float = 100 * PSI
    comp_p_max: float = 1500 * PSI
    pump_on: bool = False
    pump_rate: float = 0.5
    pump_t0: float = 0.0
    pump_p_max: float = 1500 * PSI
    T_amb: float = 298.15

    def __post_init__(self):
        self._step = 0
        self.history = {"t": []}
        self._mach_in = 0.0

    # ---- states of all nodes from the wellbore tables (vectorized)
    def states(self):
        names = list(self.nodes)
        rho = np.array([self.nodes[k].m / self.nodes[k].V for k in names])
        e = np.array([self.nodes[k].E / self.nodes[k].m for k in names])
        p, T, a = self.eos.primitives(rho, e)
        h = e + p / rho
        return {k: dict(rho=rho[i], e=e[i], p=p[i], T=T[i], h=h[i])
                for i, k in enumerate(names)}

    def total_mass(self):
        return sum(nd.m for nd in self.nodes.values())

    def total_energy(self):
        return sum(nd.E for nd in self.nodes.values())

    # ---- (p, h) -> rho on the tables (bisection; face closure helper)
    def _rho_from_ph(self, p, h, rho_guess=None,
                     rho_lo=0.5, rho_hi=1190.0):
        # bracketed bisection; a guess narrows the bracket by a decade
        lo, hi = rho_lo, rho_hi
        if rho_guess is not None:
            glo = max(rho_lo, rho_guess / 3.0)
            ghi = min(rho_hi, rho_guess * 3.0)
            e_lo = h - p / glo
            e_hi = h - p / ghi
            pl, _, _ = self.eos.primitives(np.array([glo]),
                                           np.array([e_lo]))
            ph_, _, _ = self.eos.primitives(np.array([ghi]),
                                            np.array([e_hi]))
            if pl[0] < p < ph_[0]:
                lo, hi = glo, ghi
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if (hi - lo) < 1e-5 * mid:
                break
            e = h - p / mid
            pm, _, _ = self.eos.primitives(np.array([mid]), np.array([e]))
            if pm[0] < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # ---- one coupled step: returns the wellhead face state
    def boundary_face(self, p_i, rho_i, u_i, a_i, e_i, A_well, dt, t):
        """Advance connections and nodes by dt; return the wellhead face
        (rho_f, u_f, p_f, mdot_out, E_f, h0_f). mdot_out > 0 is outflow
        from the well. The surface nodes are updated with EXACTLY the
        mass and energy flux the face applies to the well, so the
        coupled system conserves to machine precision."""
        st = self.states()
        dm = {k: 0.0 for k in self.nodes}
        dE = {k: 0.0 for k in self.nodes}

        h_i = e_i + p_i / rho_i
        h0_int = h_i + 0.5 * u_i * u_i

        # ---- 1. advance all connection momenta (raw flows)
        wconn = []                 # (conn, md_raw, node, into_well)
        mdot_raw = 0.0
        h0_in_num = 0.0
        for c in self.connections:
            wa = c.a == "WELL"
            wb = c.b == "WELL"
            p_a = p_i if wa else st[c.a]["p"]
            p_b = p_i if wb else st[c.b]["p"]
            r_a = rho_i if wa else st[c.a]["rho"]
            r_b = rho_i if wb else st[c.b]["rho"]
            Z = rho_i * a_i / A_well if (wa or wb) else 0.0
            md = c.advance(dt, p_a, p_b, r_a, r_b, t, Z=Z)
            if not (wa or wb):
                if md != 0.0:                    # internal connection
                    h_up = st[c.a]["h"] if md >= 0.0 else st[c.b]["h"]
                    dm[c.a] -= md
                    dE[c.a] -= md * h_up
                    dm[c.b] += md
                    dE[c.b] += md * h_up
                continue
            node = c.b if wa else c.a
            out_of_well = md if wa else -md      # >0: well -> node
            mdot_raw += out_of_well
            if out_of_well < 0.0:                # node -> well
                h0_in_num += (-out_of_well) * st[node]["h"]
            wconn.append((c, out_of_well, node))

        # ---- 2. wellhead face closure (handoff note Sec. 5), with the
        # final pair chosen so that rho_f*u_f*A equals the face mass
        # flow EXACTLY (conservation of the coupled system)
        if mdot_raw == 0.0:
            rho_f, u_f, p_f = rho_i, 0.0, p_i
            e_f = e_i
            mdot_face = 0.0
            h0_f = h_i
        elif mdot_raw > 0.0:
            # outflow: impose mdot; close along the outgoing
            # characteristic (linearized, as the choke supply side)
            q = mdot_raw / A_well
            x = 0.0
            for _ in range(4):
                rho_fx = rho_i - x / (a_i * a_i)
                u_fx = u_i + x / (rho_i * a_i)
                fx = rho_fx * u_fx - q
                dfx = rho_fx / (rho_i * a_i) - u_fx / (a_i * a_i)
                x = x - fx / dfx
            p_f = p_i - x
            rho_f = rho_i - x / (a_i * a_i)
            u_f = min(q / rho_f, 0.99 * a_i)     # exact mass (or capped)
            e_f = e_i + p_i / rho_i ** 2 * (rho_f - rho_i)
            mdot_face = rho_f * u_f * A_well
            E_f = rho_f * (e_f + 0.5 * u_f * u_f)
            h0_f = (E_f + p_f) / rho_f
        else:
            # INFLOW (the new element): impose mdot and the total
            # enthalpy h0 of the supplying stream(s); p_f from the C+
            # compatibility relation through the interior state.
            h0 = h0_in_num / (-mdot_raw)
            rho_f = rho_i
            p_f = p_i
            for _ in range(3):
                u_f = mdot_raw / (rho_f * A_well)      # negative
                p_f = p_i + rho_i * a_i * (u_i - u_f)
                rho_f = self._rho_from_ph(p_f, h0 - 0.5 * u_f * u_f,
                                          rho_guess=rho_f)
            u_f = mdot_raw / (rho_f * A_well)          # exact mass
            e_f = (h0 - 0.5 * u_f * u_f) - p_f / rho_f
            mdot_face = mdot_raw
            h0_f = h0            # u_f*(E_f+p_f) = (mdot/A)*h0 exactly
        E_f = rho_f * (e_f + 0.5 * u_f * u_f)

        # ---- 3. well-attached node deposits, scaled to the face flux
        scale = mdot_face / mdot_raw if mdot_raw != 0.0 else 0.0
        for c, out_of_well, node in wconn:
            md_eff = scale * out_of_well
            if md_eff > 0.0:          # well -> node: carries face h0_f
                dm[node] += md_eff
                dE[node] += md_eff * h0_f
            elif md_eff < 0.0:        # node -> well: carries node h
                dm[node] -= (-md_eff)
                dE[node] -= (-md_eff) * st[node]["h"]

        # ---- 4. machines: separator -> upstream reels (L1 semantics)
        if "S" in self.nodes and "U" in self.nodes:
            S, U = st["S"], st["U"]
            if (self.comp_on and t >= self.comp_t0
                    and S["p"] >= self.comp_p_suction_min
                    and U["p"] < self.comp_p_max):
                import CoolProp.CoolProp as CP
                mc = self.comp_rate
                hS = CP.PropsSI("H", "T", float(S["T"]), "Q", 1, "CO2")
                rU, eU = self.eos.rho_e_from_pT(float(U["p"]), self.T_amb)
                hU = eU + U["p"] / rU          # aftercooled to ambient
                dm["S"] -= mc
                dE["S"] -= mc * hS
                dm["U"] += mc
                dE["U"] += mc * hU
                self._mach_in += mc * dt
            if (self.pump_on and t >= self.pump_t0
                    and U["p"] < self.pump_p_max):
                import CoolProp.CoolProp as CP
                mp = self.pump_rate
                Ts = min(float(S["T"]), 303.5)
                hl = CP.PropsSI("H", "T", Ts, "Q", 0, "CO2")
                rl = CP.PropsSI("D", "T", Ts, "Q", 0, "CO2")
                hU = hl + max(0.0, U["p"] - S["p"]) / rl / 0.6
                dm["S"] -= mp
                dE["S"] -= mp * hl
                dm["U"] += mp
                dE["U"] += mp * hU
                self._mach_in += mp * dt

        # ---- 5. wall heat
        if not self.adiabatic:
            for k, nd in self.nodes.items():
                if nd.Mw <= 0.0:
                    continue
                Qi = nd.hiA * (nd.Tw - st[k]["T"])
                Qo = nd.hoA * (nd.T_env - nd.Tw)
                dE[k] += Qi
                nd.Tw += dt * (Qo - Qi) / nd.Mw

        for k, nd in self.nodes.items():
            nd.m = max(1e-3, nd.m + dt * dm[k])
            nd.E += dt * dE[k]

        self._record(t, st, mdot_face)
        self._step += 1
        return rho_f, u_f, p_f, mdot_face, E_f, h0_f

    def _record(self, t, st, mdot_out):
        if self._step % self.record_stride:
            return
        H = self.history
        H["t"].append(t)
        for k in self.nodes:
            for q in ("p", "T", "rho"):
                H.setdefault(f"{k}_{q}", []).append(st[k][q])
            H.setdefault(f"{k}_m", []).append(self.nodes[k].m)
            H.setdefault(f"{k}_Tw", []).append(self.nodes[k].Tw)
        for c in self.connections:
            H.setdefault(f"md_{c.name}", []).append(c.mdot)
        H.setdefault("mdot_wh", []).append(mdot_out)


# ------------------------------------------------- L1 standard network
def l1_network(eos, adiabatic=True, T_amb=298.15, T_form=303.15,
               Cv=50.0, line_L=30.0, line_ID=2.0, fric=0.02, phi=0.5,
               n_reels=4, reel_L=5000.0, reel_ID=1.782, reel_wall=0.109,
               V_sep_gal=500.0, h_in=150.0, h_out=8.0,
               v1=True, v2=False, v3=False, v4=False,
               t0=5.0, ramp=2.0):
    """The L1 loop around the HyperCO2 well: U, D, S + V1..V4."""
    U = reel_node("U", n_reels, reel_L, reel_ID, reel_wall,
                  h_in, h_out, T_amb)
    D = reel_node("D", n_reels, reel_L, reel_ID, reel_wall,
                  h_in, h_out, T_amb)
    S = SurfaceNode("S", V=V_sep_gal * GAL, Mw=1500.0 * CW_STEEL,
                    hiA=300.0, hoA=100.0, T_env=T_amb)
    A_line = np.pi / 4 * (line_ID * IN) ** 2
    K_u, I_u = line_inertance_K(U.reel, line_L, line_ID, fric, phi)
    K_d, I_d = line_inertance_K(D.reel, line_L, line_ID, fric, phi)
    K_l = fric * (line_L * FT) / (line_ID * IN) / (2.0 * A_line ** 2)
    I_l = line_L * FT / A_line
    net = SurfaceNetwork(eos=eos, adiabatic=adiabatic, T_amb=T_amb)
    net.nodes = {"U": U, "D": D, "S": S}
    net.connections = [
        Connection("V1", "U", "WELL", Cv, K_u, I_u, t0, ramp, 1.0, v1),
        Connection("V2", "WELL", "D", Cv, K_d, I_d, t0, ramp, 1.0, v2),
        Connection("V3", "D", "S", Cv, K_d, I_d, t0, ramp, 1.0, v3),
        Connection("V4", "WELL", "S", Cv, K_l, I_l, t0, ramp, 1.0, v4),
    ]
    return net
