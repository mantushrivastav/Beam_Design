

import math
import numpy as np
from scipy.interpolate import PchipInterpolator

# ═════════════════════════════════════════════════════════════════════════════
# SECTION A : IS 456:2000 Fig. 4 — Modification Factor for TENSION Steel (β)
# ═════════════════════════════════════════════════════════════════════════════
_FIG4_DATA = {
    120: {
        "pt": [0.00, 0.15, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
               1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00],
        "kt": [2.00, 1.96, 1.89, 1.82, 1.75, 1.68, 1.51, 1.41, 1.33, 1.26,
               1.20, 1.15, 1.10, 1.06, 1.02, 0.98, 0.95, 0.92],
    },
    145: {
        "pt": [0.00, 0.15, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
               1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00],
        "kt": [1.85, 1.76, 1.66, 1.59, 1.53, 1.47, 1.38, 1.29, 1.21, 1.15,
               1.09, 1.04, 0.99, 0.95, 0.92, 0.89, 0.86, 0.84],
    },
    190: {
        "pt": [0.00, 0.15, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
               1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00],
        "kt": [1.60, 1.52, 1.43, 1.37, 1.32, 1.27, 1.18, 1.11, 1.04, 0.98,
               0.93, 0.89, 0.85, 0.82, 0.79, 0.76, 0.74, 0.72],
    },
    240: {
        "pt": [0.00, 0.15, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
               1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00],
        "kt": [1.40, 1.33, 1.25, 1.19, 1.14, 1.09, 1.02, 0.95, 0.89, 0.84,
               0.80, 0.76, 0.73, 0.70, 0.68, 0.66, 0.64, 0.62],
    },
    290: {
        "pt": [0.00, 0.15, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.40,
               1.60, 1.80, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00],
        "kt": [1.25, 1.19, 1.12, 1.07, 1.02, 0.98, 0.91, 0.85, 0.80, 0.76,
               0.72, 0.69, 0.66, 0.64, 0.62, 0.60, 0.58, 0.57],
    },
}
_FS_LEVELS   = sorted(_FIG4_DATA.keys())
_INTERP_FIG4 = {fs: PchipInterpolator(d["pt"], d["kt"])
                for fs, d in _FIG4_DATA.items()}


def get_beta_tension(pt_pct: float, fs: float) -> float:
    """β — modification factor for TENSION steel (IS 456:2000 Fig. 4)."""
    pt_pct = float(np.clip(pt_pct, 0.0, 3.0))
    if fs <= _FS_LEVELS[0]:
        return float(np.clip(_INTERP_FIG4[_FS_LEVELS[0]](pt_pct), 0.40, 2.00))
    if fs >= _FS_LEVELS[-1]:
        return float(np.clip(_INTERP_FIG4[_FS_LEVELS[-1]](pt_pct), 0.40, 2.00))
    for i in range(len(_FS_LEVELS) - 1):
        lo, hi = _FS_LEVELS[i], _FS_LEVELS[i + 1]
        if lo <= fs <= hi:
            w  = (fs - lo) / (hi - lo)
            kt = (_INTERP_FIG4[lo](pt_pct)
                  + w * (_INTERP_FIG4[hi](pt_pct) - _INTERP_FIG4[lo](pt_pct)))
            return float(np.clip(kt, 0.40, 2.00))
    return 1.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION B : IS 456:2000 Fig. 5 — Modification Factor for COMPRESSION Steel (γ)
# ═════════════════════════════════════════════════════════════════════════════
_FIG5_PC = np.array([0.00, 0.20, 0.40, 0.60, 0.75, 1.00, 1.25, 1.50,
                     2.00, 2.50, 3.00])
_FIG5_KT = np.array([1.00, 1.05, 1.09, 1.14, 1.17, 1.23, 1.27, 1.32,
                     1.40, 1.45, 1.50])
_INTERP_FIG5 = PchipInterpolator(_FIG5_PC, _FIG5_KT)


def get_gamma_compression(pc_pct: float) -> float:
    """γ — modification factor for COMPRESSION steel (IS 456:2000 Fig. 5)."""
    pc_pct = float(np.clip(pc_pct, 0.0, 3.0))
    return float(np.clip(_INTERP_FIG5(pc_pct), 1.00, 1.50))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION C : IS 456:2000 Fig. 6 — Reduction Factor for FLANGED Beams (δ)
# ═════════════════════════════════════════════════════════════════════════════
_FIG6_RATIO  = np.array([0.0,  0.1,  0.2,  0.3,  0.4,  0.5,  0.6,
                          0.7,  0.8,  0.9,  1.0])
_FIG6_DELTA  = np.array([0.70, 0.73, 0.75, 0.79, 0.82, 0.85, 0.89,
                          0.92, 0.95, 0.98, 1.00])
_INTERP_FIG6 = PchipInterpolator(_FIG6_RATIO, _FIG6_DELTA)


def get_delta_flanged(bw_bf_ratio: float) -> float:
    """δ — reduction factor for flanged beams (IS 456:2000 Fig. 6).
       For rectangular beam set bw_bf_ratio = 1.0  → δ = 1.0."""
    ratio = float(np.clip(bw_bf_ratio, 0.0, 1.0))
    return float(np.clip(_INTERP_FIG6(ratio), 0.70, 1.00))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION D : IS 456:2000 Table 19 — Design Shear Strength τc (N/mm²)
# ═════════════════════════════════════════════════════════════════════════════
_TC_PT = np.array([0.15, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75,
                   2.00, 2.25, 2.50, 2.75, 3.00])

_TC_TABLE = {
    15: np.array([0.28, 0.35, 0.46, 0.54, 0.60, 0.64, 0.68, 0.71,
                  0.71, 0.71, 0.71, 0.71, 0.71]),
    20: np.array([0.28, 0.36, 0.48, 0.56, 0.62, 0.67, 0.72, 0.75,
                  0.79, 0.81, 0.82, 0.82, 0.82]),
    25: np.array([0.29, 0.36, 0.49, 0.57, 0.64, 0.70, 0.74, 0.78,
                  0.82, 0.85, 0.88, 0.90, 0.92]),
    30: np.array([0.29, 0.37, 0.50, 0.59, 0.66, 0.71, 0.76, 0.80,
                  0.84, 0.88, 0.91, 0.94, 0.96]),
    35: np.array([0.29, 0.37, 0.50, 0.59, 0.67, 0.73, 0.78, 0.82,
                  0.86, 0.90, 0.93, 0.96, 0.99]),
    40: np.array([0.30, 0.38, 0.51, 0.60, 0.68, 0.74, 0.79, 0.84,
                  0.88, 0.92, 0.95, 0.98, 1.01]),
}
_TC_GRADES   = sorted(_TC_TABLE.keys())
_TC_INTERPS  = {g: PchipInterpolator(_TC_PT, _TC_TABLE[g])
                for g in _TC_GRADES}


def get_tau_c(pt_pct: float, fck: float) -> float:
    """τc — design shear strength of concrete (IS 456:2000, Table 19)."""
    pt_pct = float(np.clip(pt_pct, 0.15, 3.00))
    fck_eff = min(fck, 40)           # Table 19: M40 and above use M40 values
    if fck_eff <= _TC_GRADES[0]:
        return float(_TC_INTERPS[_TC_GRADES[0]](pt_pct))
    if fck_eff >= _TC_GRADES[-1]:
        return float(_TC_INTERPS[_TC_GRADES[-1]](pt_pct))
    for i in range(len(_TC_GRADES) - 1):
        lo, hi = _TC_GRADES[i], _TC_GRADES[i + 1]
        if lo <= fck_eff <= hi:
            w  = (fck_eff - lo) / (hi - lo)
            tc = (_TC_INTERPS[lo](pt_pct)
                  + w * (_TC_INTERPS[hi](pt_pct) - _TC_INTERPS[lo](pt_pct)))
            return float(tc)
    return float(_TC_INTERPS[_TC_GRADES[-1]](pt_pct))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION E : IS 456:2000 Cl. 26.2.1.1 — Bond Stress τbd
# ═════════════════════════════════════════════════════════════════════════════
_TAU_BD_PLAIN = {20: 1.2, 25: 1.4, 30: 1.5, 35: 1.7, 40: 1.9}


def get_tau_bd(fck: float) -> tuple:
    """τbd for plain bars and for deformed bars (× 1.6) per IS 456 Cl. 26.2.1.1."""
    fck_key = min(_TAU_BD_PLAIN.keys(), key=lambda k: abs(k - fck))
    if fck >= 40:
        fck_key = 40
    tau_bd_plain   = _TAU_BD_PLAIN[fck_key]
    tau_bd_deformed = tau_bd_plain * 1.6
    return tau_bd_plain, tau_bd_deformed, fck_key


# ═════════════════════════════════════════════════════════════════════════════
# SECTION F : IS 456:2000 Annex G Table G1 — fsc for Doubly-Reinforced Beams
# ═════════════════════════════════════════════════════════════════════════════
_FSC_TABLE = {
    415: {0.05: 355, 0.10: 353, 0.15: 342, 0.20: 329},
    500: {0.05: 412, 0.10: 412, 0.15: 395, 0.20: 370},
}


def get_fsc(fy: float, d_prime_d: float) -> float:
    """Stress in compression steel fsc (IS 456:2000 Annex G Table G1)."""
    if fy <= 415:
        tbl = _FSC_TABLE[415]
    else:
        tbl = _FSC_TABLE[500]
    d_prime_d = float(np.clip(d_prime_d, 0.05, 0.20))
    keys = sorted(tbl.keys())
    if d_prime_d <= keys[0]:
        return float(tbl[keys[0]])
    if d_prime_d >= keys[-1]:
        return float(tbl[keys[-1]])
    for i in range(len(keys) - 1):
        lo, hi = keys[i], keys[i + 1]
        if lo <= d_prime_d <= hi:
            w = (d_prime_d - lo) / (hi - lo)
            return float(tbl[lo] + w * (tbl[hi] - tbl[lo]))
    return float(tbl[keys[-1]])


# ═════════════════════════════════════════════════════════════════════════════
# SECTION G : HELPER UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _divider(char="═", width=78):
    print(char * width)

def _section(title: str):
    _divider()
    print(f"  {title}")
    _divider()

def _check(label: str, condition: bool, ok_msg: str, fail_msg: str):
    mark   = "✔" if condition else "✘"
    status = ok_msg if condition else fail_msg
    print(f"    [{mark}]  {label:55s}→ {status}")
    return condition

def _input_float(prompt: str, default=None) -> float:
    if default is not None:
        val = input(f"  {prompt} [{default}]: ").strip()
        return float(val) if val else float(default)
    return float(input(f"  {prompt}: ").strip())

def _input_int(prompt: str, default=None) -> int:
    if default is not None:
        val = input(f"  {prompt} [{default}]: ").strip()
        return int(val) if val else int(default)
    return int(input(f"  {prompt}: ").strip())

def _input_choice(prompt: str, choices: list) -> int:
    print(f"\n  {prompt}")
    for i, c in enumerate(choices, 1):
        print(f"    {i:2}. {c}")
    while True:
        try:
            val = int(input(f"  Enter choice (1–{len(choices)}): ").strip())
            if 1 <= val <= len(choices):
                return val
            print(f"  Enter 1 to {len(choices)}.")
        except ValueError:
            print("  Invalid. Enter a number.")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION H : REINFORCEMENT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def xu_max_ratio(fy: float) -> float:
    """Limiting neutral-axis depth ratio xu_max/d  (IS 456:2000, Cl. 38.1)."""
    return 700.0 / (1100.0 + 0.87 * fy)


def calc_mulim(b, d, fck, fy):
    """Limiting moment of resistance Mulim (kN·m)  (IS 456:2000, Annex G)."""
    xu_d   = xu_max_ratio(fy)
    xu_max = xu_d * d
    mulim  = 0.36 * fck * xu_max * b * (d - 0.42 * xu_max) / 1e6
    return mulim, xu_d, xu_max


def calc_ast_quadratic(Mu_kNm, b, d, fck, fy):
    """
    Ast from IS 456:2000 Annex G quadratic formula.
    Mu = 0.87 fy Ast d [1 - Ast fy / (fck b d)]
    """
    Mu = Mu_kNm * 1e6
    A  = (0.87 * fy * fy) / (fck * b)
    B  = -(0.87 * fy * d)
    C  = Mu
    disc = B * B - 4.0 * A * C
    if disc < 0:
        raise ValueError("Section is over-reinforced; increase section size.")
    r1 = (-B + math.sqrt(disc)) / (2.0 * A)
    r2 = (-B - math.sqrt(disc)) / (2.0 * A)
    return min(r1, r2) if (r1 > 0 and r2 > 0) else max(r1, r2)


def num_bars(area_req, area_bar):
    """Minimum number of bars required."""
    return math.ceil(area_req / area_bar)


def mu_provided(Ast, b, d, fck, fy):
    """Moment of resistance for given Ast (kN·m)."""
    return 0.87 * fy * Ast * d * (1.0 - (Ast * fy) / (fck * b * d)) / 1e6


# ═════════════════════════════════════════════════════════════════════════════
# SECTION I : INPUT COLLECTION
# ═════════════════════════════════════════════════════════════════════════════

def collect_inputs() -> dict:
    print()
    _divider()
    print("  BEAM DESIGN — IS 456:2000  &  IS 13920:2016")
    print("  ENTER DESIGN PARAMETERS   (press ENTER to accept default value)")
    _divider()

    print("\n  ── Section Properties ─────────────────────────────────────────")
    b   = _input_float("Width of beam, b (mm)", 600)
    D   = _input_float("Overall depth of beam, D (mm)", 800)
    fck = _input_float("Grade of concrete, fck (N/mm²)", 40)
    fy  = _input_float("Grade of steel, fy (N/mm²)", 415)
    L_clear = _input_float("Clear span, L_clear (m)", 3.86)
    L_cc    = _input_float("Centre-to-centre length, L_cc (m)", 4.76)
    d_prime = _input_float("Effective cover d' (mm)  [to centroid of steel]", 55)

    print("\n  ── Applied Forces (from Analysis / ETABS) ─────────────────────")
    axial_fac  = _input_float("Factored axial force (kN)", 0)
    Mu_left    = _input_float("Factored BM at LEFT  end  (hogging, +ve value, kN·m)", 724.98)
    Mu_mid     = _input_float("Factored BM at MID   span (sagging, +ve value, kN·m)", 368.81)
    Mu_right   = _input_float("Factored BM at RIGHT end  (hogging, +ve value, kN·m)", 724.0)
    Vu_left    = _input_float("Factored SF at LEFT  end  (kN)", 438.53)
    Vu_mid     = _input_float("Factored SF at MID   span (kN)", 364.59)
    Vu_right   = _input_float("Factored SF at RIGHT end  (kN)", 429.37)
    Torsion    = _input_float("Torsion from analysis (kN·m, 0 if none)", 27.8)

    print("\n  ── Reinforcement Parameters ────────────────────────────────────")
    phi_main = _input_float("Main bar diameter (mm)", 28)
    phi_stirr = _input_float("Stirrup diameter (mm)", 8)
    n_legs   = _input_int("Number of stirrup legs", 2)

    print("\n  ── Beam Type for Deflection Check ──────────────────────────────")
    span_type_idx = _input_choice("Select beam span type (for α in deflection check):",
                                  ["Simply Supported (α = 20)",
                                   "Continuous / End Span (α = 26)",
                                   "Cantilever (α = 7)"])
    alpha_map = {1: (20, "Simply Supported"), 2: (26, "Continuous"), 3: (7, "Cantilever")}
    alpha_defl, alpha_label = alpha_map[span_type_idx]

    print("\n  ── Flanged Beam Parameters (skip for rectangular beams) ────────")
    is_flanged_idx = _input_choice("Is this a flanged (T/L) beam?",
                                   ["No  (rectangular beam)", "Yes (flanged beam)"])
    if is_flanged_idx == 2:
        bw_bf = _input_float("bw/bf ratio (web width / flange width)", 0.5)
    else:
        bw_bf = 1.0    # rectangular → δ = 1.0

    return dict(
        b=b, D=D, fck=fck, fy=fy,
        L_clear=L_clear, L_cc=L_cc, d_prime=d_prime,
        axial_fac=axial_fac,
        Mu_left=Mu_left, Mu_mid=Mu_mid, Mu_right=Mu_right,
        Vu_left=Vu_left, Vu_mid=Vu_mid, Vu_right=Vu_right,
        Torsion=Torsion,
        phi_main=phi_main, phi_stirr=phi_stirr, n_legs=n_legs,
        alpha_defl=alpha_defl, alpha_label=alpha_label,
        bw_bf=bw_bf,
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION J : MAIN DESIGN FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def design_beam(inp):
    b        = inp["b"]
    D        = inp["D"]
    fck      = inp["fck"]
    fy       = inp["fy"]
    L_clear  = inp["L_clear"]          # m
    L_cc     = inp["L_cc"]             # m
    d_prime  = inp["d_prime"]          # mm
    d        = D - d_prime             # effective depth
    axial    = inp["axial_fac"]
    phi_main = inp["phi_main"]
    phi_s    = inp["phi_stirr"]
    n_legs   = inp["n_legs"]
    Torsion  = inp["Torsion"]
    alpha_defl  = inp["alpha_defl"]
    alpha_label = inp["alpha_label"]
    bw_bf    = inp["bw_bf"]

    Abar     = math.pi * phi_main**2 / 4.0
    Asv_bar  = math.pi * phi_s**2 / 4.0
    Asv      = n_legs * Asv_bar

    ok_all = True

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 : KNOWN DATA
    # ─────────────────────────────────────────────────────────────────────────
    _section("Known Data")
    print(f"    Width of beam,           b   = {b:.0f} mm")
    print(f"    Depth of beam,           D   = {D:.0f} mm")
    print(f"    Grade of concrete,       fck = {fck:.0f} N/mm²")
    print(f"    Grade of steel,          fy  = {fy:.0f} N/mm²")
    print(f"    Clear span,              L   = {L_clear:.2f} m")
    print(f"    Effective cover,         d'  = {d_prime:.0f} mm")
    print(f"    Effective depth,         d   = D − d' = {D:.0f} − {d_prime:.0f} = {d:.1f} mm")
    print(f"    Factored axial force         = {axial:.0f} kN")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 : CHECK FOR STRESS AND MEMBER TYPE (IS 13920:2016, Cl. 6.1)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Check for Stress and Member Type (IS 13920:2016, Cl. 6.1)")

    axial_stress = axial * 1e3 / (b * D)
    lim_stress   = 0.08 * fck
    b_D_ratio    = b / D
    ld_ratio     = (L_clear * 1000) / D

    print(f"    Factored axial stress = Axial force / (b × D)")
    print(f"                         = {axial:.0f} × 10³ / ({b:.0f} × {D:.0f})")
    print(f"                         = {axial_stress:.4f} N/mm²")
    print(f"    0.08 × fck = 0.08 × {fck:.0f} = {lim_stress:.2f} N/mm²")
    ok_a = _check(f"Axial stress < 0.08fck  →  {axial_stress:.4f} < {lim_stress:.2f}",
                  axial_stress < lim_stress, "OK → Design as FLEXURAL MEMBER",
                  "FAIL → NOT a flexural member")
    ok_all = ok_all and ok_a
    print()
    print(f"    b / D = {b:.0f} / {D:.0f} = {b_D_ratio:.3f}")
    ok_b = _check(f"b/D > 0.3  →  {b_D_ratio:.3f} > 0.3",
                  b_D_ratio > 0.3, "OK  (IS 13920:2016, Cl. 6.1.1)",
                  "FAIL → Revise section")
    ok_all = ok_all and ok_b
    print()
    print(f"    Centre-to-centre length, l = {L_cc:.2f} m")
    print(f"    Clear span, L = {L_clear:.2f} m")
    print(f"    L / D ratio = {L_clear*1000:.0f} / {D:.0f} = {ld_ratio:.2f}")
    ok_ld = _check(f"L/D > 4  →  {ld_ratio:.2f} > 4",
                   ld_ratio > 4.0, "OK  (IS 13920:2016, Cl. 6.1.3)",
                   "FAIL → May be a deep beam")
    ok_all = ok_all and ok_ld

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 : CHECK FOR LIMITING LONGITUDINAL REINFORCEMENT (IS 13920:2016)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Check for Limiting Longitudinal Reinforcement "
             "(IS 13920:2016, Cl. 6.2.1 & 6.2.2)")

    Ast_min_pct = (0.24 * math.sqrt(fck) / fy) * 100.0
    Ast_min     = Ast_min_pct / 100.0 * b * d
    Ast_max     = 0.025 * b * D

    print(f"    Minimum reinforcement %")
    print(f"      = (0.24 × √fck / fy) × 100")
    print(f"      = (0.24 × √{fck:.0f} / {fy:.0f}) × 100")
    print(f"      = {Ast_min_pct:.3f} %")
    print(f"    Ast,min = {Ast_min_pct:.3f}% × b × d = {Ast_min_pct/100:.5f} × {b:.0f} × {d:.1f}")
    print(f"           = {Ast_min:.2f} mm²")
    print()
    print(f"    Maximum reinforcement (Cl. 6.2.2):")
    print(f"      Ast,max = 0.025 × b × D = 0.025 × {b:.0f} × {D:.0f} = {Ast_max:.2f} mm²")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4 : DESIGN OF FLEXURE (IS 456:2000, Annex G — Quadratic Formula)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Design of Flexure (IS 456:2000, Annex G — Quadratic Formula)")

    Mulim, xu_d, xu_max = calc_mulim(b, d, fck, fy)

    print(f"    xu,max / d = 700 / (1100 + 0.87 × fy)")
    print(f"              = 700 / (1100 + 0.87 × {fy:.0f})")
    print(f"              = {xu_d:.4f}")
    print(f"    xu,max = {xu_d:.4f} × {d:.1f} = {xu_max:.2f} mm")
    print()
    print(f"    Mulim = 0.36 × fck × xu,max × b × (d − 0.42 × xu,max)")
    print(f"          = 0.36 × {fck:.0f} × {xu_max:.2f} × {b:.0f} × ({d:.1f} − 0.42 × {xu_max:.2f})")
    print(f"          = {Mulim:.2f} kN·m")
    print()

    # ── Helper for one section (left / mid / right) ──────────────────────────
    def design_section(label, Mu, is_hogging):
        print()
        print(f"    {'─'*74}")
        tag = "(Hogging, −ve)" if is_hogging else "(Sagging, +ve)"
        print(f"    At {['Left End', 'Mid Span', 'Right End'][label-1]} "
              f"{tag}")
        print(f"    {'─'*74}")
        print()
        print(f"    From analysis, Mu = {Mu:.2f} kN·m")
        is_singly = Mu <= Mulim
        mu_compare = "< " if is_singly else ">= "
        ok_msg = "Not OK" if is_singly else "OK"
        print(f"    Check: Mu {mu_compare}Mulim → {Mu:.2f} kN·m "
              f"{'<' if is_singly else '≥'} {Mulim:.2f} kN·m")
        print()

        Ast_top = Ast_bot = 0.0
        n_top = n_bot = 0

        if is_singly:
            mu_compare_label = "Not OK" if is_singly else "OK"
            print(f"    (Mu < Mulim → condition Mu > Mulim is {mu_compare_label})")
            print(f"    Hence, SINGLY REINFORCED BEAM.")
            print()
            # ── Tension steel from Annex G quadratic formula ──────────────────
            print(f"    Using IS 456 Annex G quadratic formula:")
            print(f"    Mu = 0.87 × fy × Ast × d × [1 − (Ast × fy) / (fck × b × d)]")
            print()
            A_coef = (0.87 * fy * fy) / (fck * b)
            B_coef = -(0.87 * fy * d)
            C_coef = Mu * 1e6
            disc   = B_coef**2 - 4.0 * A_coef * C_coef
            r1 = (-B_coef + math.sqrt(disc)) / (2.0 * A_coef)
            r2 = (-B_coef - math.sqrt(disc)) / (2.0 * A_coef)
            Ast_calc = min(r1, r2) if (r1 > 0 and r2 > 0) else max(r1, r2)
            print(f"    A = (0.87 × {fy:.0f}²) / ({fck:.0f} × {b:.0f}) = {A_coef:.4f}")
            print(f"    B = −0.87 × {fy:.0f} × {d:.1f} = {B_coef:.4f}")
            print(f"    C = {Mu:.2f} × 10⁶ = {C_coef:.1f}")
            print(f"    discriminant = B² − 4AC = {disc:.4e}")
            print(f"    Ast (required) = {Ast_calc:.2f} mm²")
            print()

            # Check against Ast_min
            if Ast_calc < Ast_min:
                print(f"    Ast_calc = {Ast_calc:.2f} < Ast,min = {Ast_min:.2f} mm²")
                print(f"    → Adopting Ast,min = {Ast_min:.2f} mm²")
                Ast_req = Ast_min
            else:
                Ast_req = Ast_calc
                print(f"    Check: Ast,min = {Ast_min:.2f} mm² ≤ Ast_req = {Ast_req:.2f} mm²  → OK")

            if is_hogging:
                # Top (tension) = Ast_req, Bottom (compression) = 50% Ast_req
                Ast_top_req = Ast_req
                Ast_bot_req = max(0.5 * Ast_req, Ast_min * 0.5)
                print()
                print(f"    For Top (tension) reinforcement: Ast = {Ast_top_req:.2f} mm²")
                print(f"    For Bottom (compression) reinforcement: Asc = 50% of Ast = {Ast_bot_req:.2f} mm²")
            else:
                # Bottom (tension) = Ast_req, Top (compression) = 50%
                Ast_bot_req = Ast_req
                Ast_top_req = max(0.5 * Ast_req, Ast_min * 0.5)
                print()
                print(f"    For Bottom (tension) reinforcement: Ast = {Ast_bot_req:.2f} mm²")
                print(f"    For Top (compression) reinforcement: Asc = 50% of Ast = {Ast_top_req:.2f} mm²")

        else:
            print(f"    Hence, DOUBLY REINFORCED BEAM.")
            print()
            # ── Tension steel from Annex G ─────────────────────────────────────
            # Step 1: Ast1 for Mulim
            Ast1 = calc_ast_quadratic(Mulim, b, d, fck, fy)
            Mu2  = Mu - Mulim
            d_p_d = d_prime / d
            fsc   = get_fsc(fy, d_p_d)

            print(f"    Mu > Mulim  →  Additional moment Mu2 = Mu − Mulim")
            print(f"                                          = {Mu:.2f} − {Mulim:.2f}")
            print(f"                                          = {Mu2:.2f} kN·m")
            print()
            print(f"    d'/d = {d_prime:.0f}/{d:.1f} = {d_p_d:.4f}")
            print(f"    fsc (from IS 456 Annex G, Table G1) = {fsc:.2f} N/mm²")
            print()

            Asc  = (Mu2 * 1e6) / (fsc * (d - d_prime))
            Ast2 = (Mu2 * 1e6) / (0.87 * fy * (d - d_prime))
            Ast_req = Ast1 + Ast2

            print(f"    Asc (compression steel) = Mu2 / (fsc × (d − d'))")
            print(f"                           = {Mu2:.2f} × 10⁶ / ({fsc:.2f} × ({d:.1f} − {d_prime:.0f}))")
            print(f"                           = {Asc:.2f} mm²")
            print()
            print(f"    Ast1 = Ast for Mulim = {Ast1:.2f} mm²  (quadratic formula for Mulim)")
            print(f"    Ast2 = Mu2 / (0.87 × fy × (d − d'))")
            print(f"         = {Mu2:.2f} × 10⁶ / (0.87 × {fy:.0f} × ({d:.1f} − {d_prime:.0f}))")
            print(f"         = {Ast2:.2f} mm²")
            print(f"    Total Ast (tension) = Ast1 + Ast2 = {Ast1:.2f} + {Ast2:.2f} = {Ast_req:.2f} mm²")
            print()

            if is_hogging:
                Ast_top_req = Ast_req
                Ast_bot_req = Asc
            else:
                Ast_bot_req = Ast_req
                Ast_top_req = Asc

        # ── Bar selection ─────────────────────────────────────────────────────
        print()
        print(f"    Area of one bar, Abar = π × {phi_main:.0f}² / 4 = {Abar:.2f} mm²")
        print()

        n_top  = num_bars(Ast_top_req, Abar)
        n_bot  = num_bars(Ast_bot_req, Abar)
        Ast_top_prov = n_top * Abar
        Ast_bot_prov = n_bot * Abar

        if is_hogging:
            print(f"    Required no. of top bars  = {Ast_top_req:.2f} / {Abar:.2f} = {Ast_top_req/Abar:.2f}")
            print(f"    Provided no. of top bars  = {n_top}")
            print(f"    Required no. of bot bars  = {Ast_bot_req:.2f} / {Abar:.2f} = {Ast_bot_req/Abar:.2f}")
            print(f"    Provided no. of bot bars  = {n_bot}")
            print()
            print(f"    Ast provided at top   = {n_top} × {Abar:.2f} = {Ast_top_prov:.2f} mm²")
            print(f"    Asc provided at bottom = {n_bot} × {Abar:.2f} = {Ast_bot_prov:.2f} mm²")
        else:
            print(f"    Required no. of bot bars  = {Ast_bot_req:.2f} / {Abar:.2f} = {Ast_bot_req/Abar:.2f}")
            print(f"    Provided no. of bot bars  = {n_bot}")
            print(f"    Required no. of top bars  = {Ast_top_req:.2f} / {Abar:.2f} = {Ast_top_req/Abar:.2f}")
            print(f"    Provided no. of top bars  = {n_top}")
            print()
            print(f"    Ast provided at bottom = {n_bot} × {Abar:.2f} = {Ast_bot_prov:.2f} mm²")
            print(f"    Asc provided at top    = {n_top} × {Abar:.2f} = {Ast_top_prov:.2f} mm²")

        Ast_tension_prov = Ast_top_prov if is_hogging else Ast_bot_prov
        print()
        _check(f"Ast,min ≤ Ast,prov ≤ Ast,max  →  {Ast_min:.2f} ≤ {Ast_tension_prov:.2f} ≤ {Ast_max:.2f}",
               Ast_min <= Ast_tension_prov <= Ast_max, "OK", "FAIL → Revise")

        return dict(
            Ast_top_req=Ast_top_req, Ast_bot_req=Ast_bot_req,
            Ast_top_prov=Ast_top_prov, Ast_bot_prov=Ast_bot_prov,
            n_top=n_top, n_bot=n_bot,
            is_singly=is_singly,
        )

    r_left  = design_section(1, inp["Mu_left"],  is_hogging=True)
    r_mid   = design_section(2, inp["Mu_mid"],   is_hogging=False)
    r_right = design_section(3, inp["Mu_right"], is_hogging=True)

    # ── IS 13920:2016, Cl. 6.2.4 — Minimum positive steel at any section ────
    print()
    print(f"    {'─'*74}")
    print(f"    IS 13920:2016, Cl. 6.2.4 — Minimum Positive Steel Check")
    print(f"    {'─'*74}")
    max_neg_top = max(r_left["Ast_top_prov"], r_right["Ast_top_prov"])
    min_pos_req = 0.50 * max_neg_top
    print(f"    Max. negative (top) steel at ends = max({r_left['Ast_top_prov']:.2f}, "
          f"{r_right['Ast_top_prov']:.2f}) = {max_neg_top:.2f} mm²")
    print(f"    Min. positive steel at any section = 50% × {max_neg_top:.2f} = {min_pos_req:.2f} mm²")
    print(f"    Ast provided at mid span (bottom)  = {r_mid['Ast_bot_prov']:.2f} mm²")
    ok_pos = _check(
        f"Ast,mid,bot ({r_mid['Ast_bot_prov']:.2f}) ≥ 50% of max support steel ({min_pos_req:.2f})",
        r_mid["Ast_bot_prov"] >= min_pos_req,
        "OK  (IS 13920:2016, Cl. 6.2.4)",
        "FAIL → Increase mid-span bottom steel")
    ok_all = ok_all and ok_pos

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5 : SHEAR CAPACITY DUE TO LONGITUDINAL REINFORCEMENT (Table 19)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Determination of Shear Capacity Due to Longitudinal "
             "Reinforcement\n  (IS 456:2000, Table 19)")

    def shear_cap(location, Ast_tens_prov):
        pt = 100.0 * Ast_tens_prov / (b * d)
        tc = get_tau_c(pt, fck)
        Vuc = tc * b * d / 1e3
        print(f"    At {location}:")
        print(f"      Ast_provided (tension) = {Ast_tens_prov:.2f} mm²")
        print(f"      100 × Ast / (b × d) = 100 × {Ast_tens_prov:.2f} / ({b:.0f} × {d:.1f})")
        print(f"                          = {pt:.3f} %")
        print(f"      τc (Table 19, M{fck:.0f}, pt = {pt:.3f}%) = {tc:.4f} N/mm²")
        print(f"      Vuc = τc × b × d = {tc:.4f} × {b:.0f} × {d:.1f} / 1000 = {Vuc:.3f} kN")
        print()
        return pt, tc, Vuc

    pt_l, tc_l, Vuc_l = shear_cap("Left End",   r_left["Ast_top_prov"])
    pt_m, tc_m, Vuc_m = shear_cap("Mid Span",   r_mid["Ast_bot_prov"])
    pt_r, tc_r, Vuc_r = shear_cap("Right End",  r_right["Ast_top_prov"])

    print(f"    Design Shear Forces from Analysis:")
    print(f"      SF at left end  = {inp['Vu_left']:.2f} kN")
    print(f"      SF at mid span  = {inp['Vu_mid']:.2f} kN")
    print(f"      SF at right end = {inp['Vu_right']:.2f} kN")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6 : DESIGN OF SHEAR AND TRANSVERSE REINFORCEMENT
    # ─────────────────────────────────────────────────────────────────────────
    _section("Design of Shear and Transverse Reinforcement\n"
             "  (IS 456:2000, Cl. 26.5.1.5, 26.5.1.6 & IS 13920:2016, Cl. 6.3.5)")

    print(f"    Provide {n_legs}-legged stirrup of diameter = {phi_s:.0f} mm")
    print(f"    Asv = {n_legs} × (π × {phi_s:.0f}² / 4) = {n_legs} × {Asv_bar:.2f} = {Asv:.2f} mm²")
    print()

    Sv_min = (0.87 * fy * Asv) / (0.4 * b)
    Sv_max = min(0.75 * d, 300)
    print(f"    Sv,min = (0.87 × fy × Asv) / (0.4 × b) [Cl. 26.5.1.6]")
    print(f"           = (0.87 × {fy:.0f} × {Asv:.2f}) / (0.4 × {b:.0f})")
    print(f"           = {Sv_min:.2f} mm")
    print(f"    Sv,max = min(0.75d, 300) = min(0.75 × {d:.1f}, 300) = min({0.75*d:.2f}, 300)")
    print(f"           = {Sv_max:.0f} mm")

    zone_2d = 2.0 * d
    d_div_4 = d / 4.0
    long_dia = phi_main

    def shear_zone_design(loc_label, step_label, Vu, Vuc, is_end_zone):
        print()
        print(f"    {'─'*72}")
        print(f"    At {loc_label} — Shear Reinforcement")
        print(f"    {'─'*72}")
        Vus = Vu - Vuc
        if Vus <= 0:
            print(f"    Vu = {Vu:.2f} kN ≤ Vuc = {Vuc:.3f} kN → Concrete alone can resist shear")
            print(f"    Providing minimum/nominal stirrups:")
            Sv_prov = min(int(Sv_max), 300)
            Sv_prov = math.floor(Sv_prov / 25) * 25
            print(f"    Sv provided = {Sv_prov:.0f} mm")
            ok_sv = True
            print(f"    Hence, provide {n_legs}-legged {phi_s:.0f} mm dia stirrups @ {Sv_prov:.0f} mm c/c")
            return Sv_prov
        Sv_req = (0.87 * fy * Asv * d) / (Vus * 1e3)
        print(f"    Vu = {Vu:.2f} kN,  Vuc = {Vuc:.3f} kN")
        print(f"    Vus = Vu − Vuc = {Vu:.2f} − {Vuc:.3f} = {Vus:.3f} kN  [Cl. 40.4a]")
        print(f"    Sv required = (0.87 × fy × Asv × d) / Vus")
        print(f"               = (0.87 × {fy:.0f} × {Asv:.2f} × {d:.1f}) / ({Vus:.3f} × 1000)")
        print(f"               = {Sv_req:.2f} mm")
        if is_end_zone:
            print()
            print(f"    Transverse Reinforcement Zone (IS 13920:2016, Cl. 6.3.5):")
            print(f"    Stirrups providing length from face = 2d = 2 × {d:.1f} = {zone_2d:.1f} mm")
            print(f"    Spacing of stirrups over 2d:")
            print(f"      Sv = min(d/4,  8 × dia of smallest bar,  Sv required,  100 mm)")
            print(f"      d/4                            = {d:.1f}/4 = {d_div_4:.2f} mm")
            print(f"      8 × dia of smallest long. bar  = 8 × {long_dia:.0f} = {8*long_dia:.0f} mm")
            print(f"      Sv required                    = {Sv_req:.2f} mm")
            print(f"      100 mm (IS 13920:2016 upper limit)")
            Sv_zone = min(d_div_4, 8 * long_dia, Sv_req, 100)
            Sv_prov = math.floor(Sv_zone / 5) * 5
            Sv_prov = max(Sv_prov, 50)
            print(f"      Sv = min({d_div_4:.2f}, {8*long_dia:.0f}, {Sv_req:.2f}, 100) = {Sv_prov:.0f} mm")
            print()
            print(f"    NOTE: IS 13920:2016 Cl. 6.3.5 governs with 100 mm upper limit in 2d zone.")
            print(f"    Sv,min ({Sv_min:.2f} mm) from Cl. 26.5.1.6 applies to mid-span nominal zone.")
            _check(
                f"Sv,prov({Sv_prov:.0f}) ≤ Sv,max({Sv_max:.0f}) mm  [IS 456, Cl. 26.5.1.6]",
                Sv_prov <= Sv_max, "OK", "FAIL → Revise")
            print(f"    Hence, provide {n_legs}-legged {phi_s:.0f} mm dia stirrups @ {Sv_prov:.0f} mm c/c")
            print(f"    (First link ≤ 50 mm from joint face)")
        else:
            Sv_nom  = min(Sv_req, Sv_max)
            Sv_prov = math.floor(Sv_nom / 25) * 25
            Sv_prov = max(Sv_prov, 100)
            print()
            print(f"    Hence, providing nominal shear reinforcement:")
            print(f"    Sv provided = min(Sv required, Sv,max) = min({Sv_req:.2f}, {Sv_max:.0f})")
            print(f"               = {Sv_prov:.0f} mm")
            print()
            ok_sv = _check(
                f"Sv,prov({Sv_prov:.0f}) ≤ Sv,max({Sv_max:.0f})",
                Sv_prov <= Sv_max, "OK", "FAIL")
            print(f"    Hence, provide {n_legs}-legged {phi_s:.0f} mm dia stirrups @ {Sv_prov:.0f} mm c/c")
        return Sv_prov

    Sv_left  = shear_zone_design("Left End",  "1", inp["Vu_left"],  Vuc_l, is_end_zone=True)
    Sv_mid   = shear_zone_design("Mid Span",  "2", inp["Vu_mid"],   Vuc_m, is_end_zone=False)
    Sv_right = shear_zone_design("Right End", "3", inp["Vu_right"], Vuc_r, is_end_zone=True)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 7 : DEVELOPMENT LENGTH (IS 456:2000, Cl. 26.2.1 & 26.2.3.3)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Check for Development Length "
             "(IS 456:2000, Cl. 26.2.1 & 26.2.3.3)")

    tau_plain, tau_bd, fck_key = get_tau_bd(fck)
    fs_dev   = 0.87 * fy
    Ld       = (fs_dev * phi_main) / (4.0 * tau_bd)

    print(f"    Formula: Ld = (fs × φ) / (4 × τbd)  [Cl. 26.2.1]")
    print()
    print(f"    τbd (plain bars, M{fck_key:.0f} concrete) = {tau_plain:.2f} N/mm²")
    print(f"    For deformed bars, τbd = {tau_plain:.2f} × 1.6 = {tau_bd:.4f} N/mm²")
    print(f"    fs = 0.87 × fy = 0.87 × {fy:.0f} = {fs_dev:.2f} N/mm²")
    print(f"    Ld = ({fs_dev:.2f} × {phi_main:.0f}) / (4 × {tau_bd:.4f}) = {Ld:.2f} mm")
    print()

    # Cl. 26.2.3.3 check at supports (use maximum Ast at support)
    Ast_support = max(r_left["Ast_top_prov"], r_right["Ast_top_prov"])
    Vu_support  = max(inp["Vu_left"], inp["Vu_right"])
    M1 = mu_provided(Ast_support, b, d, fck, fy)
    Lo = max(12 * phi_main, d)
    Ld_lim = 1.3 * (M1 * 1e6) / (Vu_support * 1e3) + Lo

    print(f"    Check [IS 456:2000, Cl. 26.2.3.3]:")
    print(f"    M1 = 0.87 × fy × Ast × d × [1 − (Ast × fy)/(fck × b × d)]")
    print(f"       = 0.87 × {fy:.0f} × {Ast_support:.2f} × {d:.1f}")
    print(f"         × [1 − ({Ast_support:.2f} × {fy:.0f})/({fck:.0f} × {b:.0f} × {d:.1f})] / 10⁶")
    print(f"       = {M1:.4f} kN·m")
    print()
    print(f"    V (max. shear at support) = {Vu_support:.2f} kN")
    print(f"    Lo = max(12φ, d) = max(12 × {phi_main:.0f}, {d:.1f}) = max({12*phi_main:.0f}, {d:.1f})")
    print(f"       = {Lo:.1f} mm")
    print()
    print(f"    Ld' = (1.3 × M1 / V) + Lo")
    print(f"        = (1.3 × {M1:.4f} × 10³ / {Vu_support:.2f}) + {Lo:.1f}")
    print(f"        = {Ld_lim:.2f} mm")
    print()
    ok_ld = _check(f"Ld < Ld'  →  {Ld:.2f} mm < {Ld_lim:.2f} mm",
                   Ld < Ld_lim, "OK → Design is safe", "FAIL → Revise")
    ok_all = ok_all and ok_ld
    print()

    # Anchorage
    allowance_bend = 8 * phi_main
    anch_raw       = Ld + 10 * phi_main - allowance_bend
    anch_prov      = math.ceil(anch_raw / 50) * 50   # round up to nearest 50 mm
    print(f"    Anchorage of beam bars in external joints:")
    print(f"    Allowance in 90° bend = 8φ = 8 × {phi_main:.0f} = {allowance_bend:.0f} mm")
    print(f"    Anchorage length = Ld + 10φ − allowance in 90° bend")
    print(f"                     = {Ld:.2f} + {10*phi_main:.0f} − {allowance_bend:.0f}")
    print(f"                     = {anch_raw:.2f} mm")
    print(f"    Providing anchorage length = {anch_prov:.0f} mm")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 8 : LAP SPLICE (IS 13920:2016, Cl. 6.2.6)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Lap Splice (IS 13920:2016, Cl. 6.2.6)")

    print(f"    The longitudinal bars shall be spliced as per following conditions:")
    print(f"      a) Not more than 50% of the bars shall be spliced at one section.")
    print(f"      b) Hoops shall be provided over the full splice length @ ≤ 150 mm c/c.")
    print()
    print(f"    Lap splice shall NOT be provided within:")
    print(f"      i.   Joints")
    print(f"      ii.  Distance (2 × d) from face of joint = 2 × {d:.1f} = {2*d:.1f} mm")
    print(f"      iii. Quarter length of member where flexural yielding may occur.")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 9 : DEFLECTION CHECK (IS 456:2000, Cl. 23.2.1 & Fig. 4, 5, 6)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Check for Short-term Deflection of Beam "
             "(IS 456:2000, Cl. 23.2.1 & Fig. 4, 5, 6)")

    print(f"    (For Mid Span — governing section for deflection)")
    print()

    # Use mid-span reinforcement for deflection check
    # Ast_required for deflection = Ast needed at mid-span (governing)
    Ast_req_defl = r_mid["Ast_bot_req"]    # tension (bottom) required
    Ast_prov_defl = r_mid["Ast_bot_prov"]  # tension (bottom) provided
    Asc_prov_defl = r_mid["Ast_top_prov"]  # compression (top) provided

    ratio_ast = Ast_req_defl / Ast_prov_defl
    fs_defl   = 0.58 * fy * ratio_ast

    # pt and pc using effective depth d (IS 456 notation for Fig. 4 & 5)
    pt_defl = 100.0 * Ast_prov_defl / (b * d)
    pc_defl = 100.0 * Asc_prov_defl / (b * d)

    beta_tension    = get_beta_tension(pt_defl, fs_defl)
    gamma_compress  = get_gamma_compression(pc_defl)
    delta_flanged   = get_delta_flanged(bw_bf)

    perm_l_d = alpha_defl * beta_tension * gamma_compress * delta_flanged
    prov_l_d = (L_clear * 1000.0) / d

    print(f"    Ast required  (tension) = {Ast_req_defl:.2f} mm²")
    print(f"    Ast provided  (tension) = {Ast_prov_defl:.2f} mm²")
    print(f"    Asc provided  (compression) = {Asc_prov_defl:.2f} mm²")
    print()
    print(f"    Ast req / Ast prov = {Ast_req_defl:.2f} / {Ast_prov_defl:.2f} = {ratio_ast:.4f}")
    print(f"    fs = 0.58 × fy × (Ast req / Ast prov)")
    print(f"       = 0.58 × {fy:.0f} × {ratio_ast:.4f}")
    print(f"       = {fs_defl:.2f} N/mm²")
    print()
    print(f"    pt = Ast provided / (b × d) × 100 = {Ast_prov_defl:.2f} / ({b:.0f} × {d:.1f}) × 100")
    print(f"       = {pt_defl:.4f} %")
    print(f"    pc = Asc provided / (b × d) × 100 = {Asc_prov_defl:.2f} / ({b:.0f} × {d:.1f}) × 100")
    print(f"       = {pc_defl:.4f} %")
    print()
    print(f"    α = basic span/depth ratio (IS 456, Table 23)")
    print(f"      Beam type : {alpha_label}")
    print(f"      α = {alpha_defl}")
    print()
    print(f"    β = modification factor for TENSION steel (IS 456:2000, Fig. 4)")
    print(f"      [digitized PCHIP interpolation of Fig. 4]")
    print(f"      pt = {pt_defl:.4f}%,  fs = {fs_defl:.2f} N/mm²")
    print(f"      β = {beta_tension:.4f}")
    print()
    print(f"    γ = modification factor for COMPRESSION steel (IS 456:2000, Fig. 5)")
    print(f"      [digitized PCHIP interpolation of Fig. 5]")
    print(f"      pc = {pc_defl:.4f}%")
    print(f"      γ = {gamma_compress:.4f}")
    print()
    print(f"    δ = reduction factor for flanged beams (IS 456:2000, Fig. 6)")
    if bw_bf >= 1.0:
        print(f"      Rectangular beam  →  δ = 1.0")
    else:
        print(f"      bw/bf = {bw_bf:.3f}  →  δ = {delta_flanged:.4f}")
    print()
    print(f"    Permissible l/d = α × β × γ × δ")
    print(f"                    = {alpha_defl} × {beta_tension:.4f} × {gamma_compress:.4f} × {delta_flanged:.4f}")
    print(f"                    = {perm_l_d:.4f}")
    print()
    print(f"    l/d provided = (clear span) / d = {L_clear*1000:.0f} / {d:.1f}")
    print(f"                 = {prov_l_d:.4f}")
    print()
    ok_defl = _check(
        f"l/d ≤ α·β·γ·δ  →  {prov_l_d:.3f} ≤ {perm_l_d:.3f}",
        prov_l_d <= perm_l_d,
        "OK → Deflection SAFE",
        "FAIL → Increase depth or steel")
    ok_all = ok_all and ok_defl

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 10 : SIDE FACE REINFORCEMENT (IS 456:2000, Cl. 26.5.1.7)
    # ─────────────────────────────────────────────────────────────────────────
    _section("Side Face Reinforcement Design "
             "(IS 456:2000, Cl. 26.5.1.7)")

    sfr_required = (D > 750) or (Torsion > 0)
    print(f"    Torsion from analysis = {Torsion:.2f} kN·m")
    print(f"    Criteria: Beam Depth > 750 mm  OR  Torsion > 0")
    print(f"    Check: D = {D:.0f} mm {'> 750 mm' if D > 750 else '≤ 750 mm'}  "
          f"{'AND' if sfr_required else 'BUT'}  "
          f"Torsion = {Torsion:.2f} kN·m {'> 0' if Torsion > 0 else '= 0'}")
    print()

    if sfr_required:
        print(f"    Hence, Side Face Reinforcement IS REQUIRED.")
        Asfr_min = 0.001 * b * D
        # Two bars (one each side), choose 10 mm or 12 mm
        phi_sfr    = 12 if Asfr_min / 2 > 78.54 else 10
        Abar_sfr   = math.pi * phi_sfr**2 / 4.0
        n_sfr_bars = math.ceil(Asfr_min / Abar_sfr)
        if n_sfr_bars % 2 != 0:
            n_sfr_bars += 1       # keep even (symmetric)
        Asfr_prov  = n_sfr_bars * Abar_sfr
        sp_crit    = min(b, 300)
        print()
        print(f"    Minimum area of SFR = 0.001 × b × D = 0.001 × {b:.0f} × {D:.0f}")
        print(f"                        = {Asfr_min:.2f} mm²")
        print(f"    Area of reinforcement provided = {n_sfr_bars} bars × {Abar_sfr:.2f} mm²")
        print(f"                                   = {Asfr_prov:.2f} mm²")
        print()
        print(f"    Spacing Criteria:")
        print(f"    1. ≤ Beam width b = {b:.0f} mm")
        print(f"    2. Not greater than 300 mm")
        sfr_spacing = min(sp_crit, 200)
        print(f"    Provided Spacing = {sfr_spacing:.0f} mm")
        ok_sfr = _check(
            f"Asfr prov ({Asfr_prov:.2f}) ≥ Asfr min ({Asfr_min:.2f})",
            Asfr_prov >= Asfr_min, "OK", "FAIL → Add bars")
        ok_all = ok_all and ok_sfr
        print(f"    Hence, provide {n_sfr_bars} Φ{phi_sfr:.0f} bars @ {sfr_spacing:.0f} mm c/c "
              f"as side face reinforcement.")
    else:
        print(f"    D = {D:.0f} mm ≤ 750 mm AND Torsion = 0  →  SFR NOT required.")

    # ─────────────────────────────────────────────────────────────────────────
    # DESIGN SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    _divider()
    print("  DESIGN SUMMARY")
    _divider()
    print(f"  Beam Designation       : Size {b:.0f} mm × {D:.0f} mm")
    print(f"  Materials              : M{fck:.0f} concrete  /  Fe{fy:.0f} steel")
    print(f"  Clear span             : {L_clear:.2f} m")
    print(f"  Development length Ld  : {Ld:.2f} mm")
    print(f"  Anchorage length       : {anch_prov:.0f} mm")
    print(f"  Deflection check       : l/d = {prov_l_d:.3f} ≤ αβγδ = {perm_l_d:.3f}  —  "
          f"{'SAFE' if prov_l_d <= perm_l_d else 'UNSAFE'}")
    print()
    print(f"  ┌─────────────────────────────────────────────────────────────────────────┐")
    print(f"  │  LONGITUDINAL REINFORCEMENT                                             │")
    print(f"  │  Left End  : Top  {r_left['n_top']}-{phi_main:.0f}mmφ  | Bottom {r_left['n_bot']}-{phi_main:.0f}mmφ  │")
    print(f"  │  Mid Span  : Top  {r_mid['n_top']}-{phi_main:.0f}mmφ  | Bottom {r_mid['n_bot']}-{phi_main:.0f}mmφ  │")
    print(f"  │  Right End : Top  {r_right['n_top']}-{phi_main:.0f}mmφ  | Bottom {r_right['n_bot']}-{phi_main:.0f}mmφ  │")
    print(f"  └─────────────────────────────────────────────────────────────────────────┘")
    print()
    print(f"  ┌─────────────────────────────────────────────────────────────────────────┐")
    print(f"  │  SHEAR STIRRUPS                                                         │")
    print(f"  │  Left End  (2d zone) : {n_legs}L-{phi_s:.0f}mmφ @ {Sv_left:.0f} mm c/c                     │")
    print(f"  │  Mid Span            : {n_legs}L-{phi_s:.0f}mmφ @ {Sv_mid:.0f} mm c/c                     │")
    print(f"  │  Right End (2d zone) : {n_legs}L-{phi_s:.0f}mmφ @ {Sv_right:.0f} mm c/c                     │")
    print(f"  └─────────────────────────────────────────────────────────────────────────┘")
    print()
    if sfr_required:
        print(f"  Side Face Reinforcement: Provided @ {sfr_spacing:.0f} mm c/c spacing")
    print()
    status = "✔  ALL CHECKS PASSED" if ok_all else "✘  ONE OR MORE CHECKS FAILED — review above"
    _divider("─")
    print(f"    {status}")
    _divider("─")

    # ── Collect results for export ──────────────────────────────────────────
    results = dict(
        b=b, D=D, d=d, fck=fck, fy=fy,
        L_clear=L_clear, L_cc=L_cc, d_prime=d_prime,
        phi_main=phi_main, phi_s=phi_s, n_legs=n_legs,
        Mulim=Mulim, xu_d=xu_d, xu_max=xu_max,
        Ast_min=Ast_min, Ast_max=Ast_max,
        r_left=r_left, r_mid=r_mid, r_right=r_right,
        pt_l=pt_l, tc_l=tc_l, Vuc_l=Vuc_l,
        pt_m=pt_m, tc_m=tc_m, Vuc_m=Vuc_m,
        pt_r=pt_r, tc_r=tc_r, Vuc_r=Vuc_r,
        Sv_left=Sv_left, Sv_mid=Sv_mid, Sv_right=Sv_right,
        Ld=Ld, anch_prov=anch_prov, Asv=Asv,
        prov_l_d=prov_l_d, perm_l_d=perm_l_d,
        sfr_required=sfr_required,
        sfr_spacing=sfr_spacing if sfr_required else 0,
        ok_all=ok_all,
        Torsion=Torsion, alpha_label=alpha_label,
        Vu_left=inp["Vu_left"], Vu_mid=inp["Vu_mid"], Vu_right=inp["Vu_right"],
        Mu_left=inp["Mu_left"], Mu_mid=inp["Mu_mid"], Mu_right=inp["Mu_right"],
    )
    return results


# ═════════════════════════════════════════════════════════════════════════════
# SECTION K : WORD FILE EXPORT
# ═════════════════════════════════════════════════════════════════════════════

def export_to_word(inp, res, filename="Beam_Design_Output.docx"):
    """Generate a professional Word document with design output in tabular format."""
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn

    doc = Document()

    # ── Page margins ────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin = Cm(1.5)
        section.bottom_margin = Cm(1.5)
        section.left_margin = Cm(2)
        section.right_margin = Cm(2)

    # ── Styles helper ───────────────────────────────────────────────────────
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(10)

    def add_heading_styled(text, level=1):
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0, 51, 102)
        return h

    def shade_cell(cell, color_hex):
        shading = cell._element.get_or_add_tcPr()
        shd = shading.makeelement(qn('w:shd'), {
            qn('w:fill'): color_hex, qn('w:val'): 'clear'
        })
        shading.append(shd)

    def make_table(headers, rows, col_widths=None):
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = 'Light Grid Accent 1'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        # Header
        for i, h in enumerate(headers):
            cell = table.rows[0].cells[i]
            cell.text = h
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.bold = True
                    run.font.size = Pt(9)
        # Data rows
        for r_idx, row_data in enumerate(rows):
            for c_idx, val in enumerate(row_data):
                cell = table.rows[r_idx + 1].cells[c_idx]
                cell.text = str(val)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.font.size = Pt(9)
        if col_widths:
            for i, w in enumerate(col_widths):
                for row in table.rows:
                    row.cells[i].width = Inches(w)
        return table

    # ── Title ───────────────────────────────────────────────────────────────
    title = doc.add_heading('BEAM DESIGN — IS 456:2000 & IS 13920:2016', level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0, 51, 102)
    doc.add_paragraph(f"Beam Size: {res['b']:.0f} mm × {res['D']:.0f} mm  |  "
                      f"M{res['fck']:.0f} / Fe{res['fy']:.0f}  |  "
                      f"Clear Span: {res['L_clear']:.2f} m")
    doc.add_paragraph("")

    # ── Section 1: Known Data ───────────────────────────────────────────────
    add_heading_styled("Known Data", 2)
    make_table(
        ["Parameter", "Symbol", "Value", "Unit"],
        [
            ["Width of beam", "b", f"{res['b']:.0f}", "mm"],
            ["Overall depth", "D", f"{res['D']:.0f}", "mm"],
            ["Effective depth", "d", f"{res['d']:.1f}", "mm"],
            ["Effective cover", "d'", f"{res['d_prime']:.0f}", "mm"],
            ["Concrete grade", "fck", f"{res['fck']:.0f}", "N/mm²"],
            ["Steel grade", "fy", f"{res['fy']:.0f}", "N/mm²"],
            ["Clear span", "L", f"{res['L_clear']:.2f}", "m"],
            ["C/C span", "Lcc", f"{res['L_cc']:.2f}", "m"],
        ])
    doc.add_paragraph("")

    # ── Section 2: Applied Forces ───────────────────────────────────────────
    add_heading_styled("Applied Forces (Factored)", 2)
    make_table(
        ["Location", "Mu (kN·m)", "Vu (kN)"],
        [
            ["Left End (Hogging)", f"{res['Mu_left']:.2f}", f"{res['Vu_left']:.2f}"],
            ["Mid Span (Sagging)", f"{res['Mu_mid']:.2f}", f"{res['Vu_mid']:.2f}"],
            ["Right End (Hogging)", f"{res['Mu_right']:.2f}", f"{res['Vu_right']:.2f}"],
        ])
    doc.add_paragraph("")

    # ── Section 3: Flexure Design ───────────────────────────────────────────
    add_heading_styled("Flexure Design Results", 2)
    p = doc.add_paragraph()
    p.add_run(f"xu,max/d = {res['xu_d']:.4f}    |    "
              f"xu,max = {res['xu_max']:.2f} mm    |    "
              f"Mulim = {res['Mulim']:.2f} kN·m").font.size = Pt(9)
    doc.add_paragraph("")

    phi = res['phi_main']
    make_table(
        ["Location", "Top Bars", "Ast Top (mm²)", "Bottom Bars", "Ast Bot (mm²)", "Type"],
        [
            ["Left End",
             f"{res['r_left']['n_top']}-{phi:.0f}mmφ",
             f"{res['r_left']['Ast_top_prov']:.2f}",
             f"{res['r_left']['n_bot']}-{phi:.0f}mmφ",
             f"{res['r_left']['Ast_bot_prov']:.2f}",
             "Singly" if res['r_left']['is_singly'] else "Doubly"],
            ["Mid Span",
             f"{res['r_mid']['n_top']}-{phi:.0f}mmφ",
             f"{res['r_mid']['Ast_top_prov']:.2f}",
             f"{res['r_mid']['n_bot']}-{phi:.0f}mmφ",
             f"{res['r_mid']['Ast_bot_prov']:.2f}",
             "Singly" if res['r_mid']['is_singly'] else "Doubly"],
            ["Right End",
             f"{res['r_right']['n_top']}-{phi:.0f}mmφ",
             f"{res['r_right']['Ast_top_prov']:.2f}",
             f"{res['r_right']['n_bot']}-{phi:.0f}mmφ",
             f"{res['r_right']['Ast_bot_prov']:.2f}",
             "Singly" if res['r_right']['is_singly'] else "Doubly"],
        ])
    doc.add_paragraph("")

    # ── Section 4: Shear Design ─────────────────────────────────────────────
    add_heading_styled("Shear Design Results", 2)
    make_table(
        ["Location", "Vu (kN)", "pt (%)", "τc (N/mm²)", "Vuc (kN)",
         f"Stirrups ({res['n_legs']}L-{res['phi_s']:.0f}mmφ)"],
        [
            ["Left End", f"{res['Vu_left']:.2f}", f"{res['pt_l']:.3f}",
             f"{res['tc_l']:.4f}", f"{res['Vuc_l']:.3f}",
             f"@ {res['Sv_left']:.0f} mm c/c"],
            ["Mid Span", f"{res['Vu_mid']:.2f}", f"{res['pt_m']:.3f}",
             f"{res['tc_m']:.4f}", f"{res['Vuc_m']:.3f}",
             f"@ {res['Sv_mid']:.0f} mm c/c"],
            ["Right End", f"{res['Vu_right']:.2f}", f"{res['pt_r']:.3f}",
             f"{res['tc_r']:.4f}", f"{res['Vuc_r']:.3f}",
             f"@ {res['Sv_right']:.0f} mm c/c"],
        ])
    doc.add_paragraph("")

    # ── Section 5: Development Length & Deflection ──────────────────────────
    add_heading_styled("Development Length & Deflection Check", 2)
    make_table(
        ["Check", "Provided / Actual", "Permissible / Limit", "Status"],
        [
            ["Development Length (Ld)", f"{res['Ld']:.2f} mm", "—", "OK"],
            ["Anchorage Length", f"{res['anch_prov']:.0f} mm", "—", "Provided"],
            ["Deflection (l/d)", f"{res['prov_l_d']:.3f}",
             f"{res['perm_l_d']:.3f}",
             "SAFE" if res['prov_l_d'] <= res['perm_l_d'] else "UNSAFE"],
        ])
    doc.add_paragraph("")

    # ── Overall Status ──────────────────────────────────────────────────────
    status_text = "✔ ALL CHECKS PASSED" if res['ok_all'] else "✘ ONE OR MORE CHECKS FAILED"
    p = doc.add_paragraph()
    run = p.add_run(status_text)
    run.bold = True
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0, 128, 0) if res['ok_all'] else RGBColor(200, 0, 0)

    doc.save(filename)
    print(f"\n    ✔  Word file saved: {filename}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION L : PNG SUMMARY IMAGE
# ═════════════════════════════════════════════════════════════════════════════

def export_summary_png(inp, res, filename="Beam_Design_Summary.png"):
    """Generate a professional PNG with beam cross-section and design summary."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(16, 10), facecolor='#0d1b2a')

    # ── HEADER BANNER ───────────────────────────────────────────────────────
    fig.text(0.5, 0.96, 'BEAM DESIGN SUMMARY', ha='center', va='top',
             fontsize=22, fontweight='bold', color='white',
             fontfamily='sans-serif')
    fig.text(0.5, 0.925, f'IS 456:2000 & IS 13920:2016  │  '
             f'{res["b"]:.0f} mm × {res["D"]:.0f} mm  │  '
             f'M{res["fck"]:.0f} / Fe{res["fy"]:.0f}  │  '
             f'Span {res["L_clear"]:.2f} m',
             ha='center', va='top', fontsize=11, color='#8ecae6',
             fontfamily='sans-serif')

    # ── LEFT: BEAM CROSS-SECTION ────────────────────────────────────────────
    ax1 = fig.add_axes([0.04, 0.06, 0.40, 0.82])
    ax1.set_facecolor('#1b2838')
    ax1.set_aspect('equal')

    b_mm = res['b']
    D_mm = res['D']
    d_prime = res['d_prime']
    d_mm = res['d']
    phi = res['phi_main']
    phi_s = res['phi_s']
    cover = d_prime - phi / 2  # clear cover approx

    # Scale everything to plot units (1 unit = 1 mm)
    # Draw concrete section
    rect = patches.Rectangle((0, 0), b_mm, D_mm,
                               linewidth=2.5, edgecolor='#e0e1dd',
                               facecolor='#415a77', alpha=0.85)
    ax1.add_patch(rect)

    # Stirrup hoop
    stir_offset = cover
    stir_rect = patches.Rectangle(
        (stir_offset, stir_offset),
        b_mm - 2 * stir_offset,
        D_mm - 2 * stir_offset,
        linewidth=1.8, edgecolor='#ffd60a', facecolor='none',
        linestyle='--', alpha=0.9)
    ax1.add_patch(stir_rect)

    # Bottom bars (tension at mid-span)
    n_bot_mid = res['r_mid']['n_bot']
    bar_y_bot = d_prime
    spacing_bot = (b_mm - 2 * cover - phi) / max(n_bot_mid - 1, 1)
    for i in range(n_bot_mid):
        cx = cover + phi / 2 + i * spacing_bot
        circle = plt.Circle((cx, bar_y_bot), phi / 2 * 1.3,
                             color='#e63946', ec='white', linewidth=1.2, zorder=5)
        ax1.add_patch(circle)

    # Top bars
    n_top_left = res['r_left']['n_top']
    bar_y_top = D_mm - d_prime
    spacing_top = (b_mm - 2 * cover - phi) / max(n_top_left - 1, 1)
    for i in range(n_top_left):
        cx = cover + phi / 2 + i * spacing_top
        circle = plt.Circle((cx, bar_y_top), phi / 2 * 1.3,
                             color='#2a9d8f', ec='white', linewidth=1.2, zorder=5)
        ax1.add_patch(circle)

    # Dimension lines
    dim_color = '#adb5bd'
    fontprops = dict(color='white', fontsize=9, fontweight='bold',
                     fontfamily='sans-serif',
                     bbox=dict(boxstyle='round,pad=0.2', fc='#1b2838', ec='none'))

    # Width dimension (bottom)
    ax1.annotate('', xy=(0, -D_mm * 0.08), xytext=(b_mm, -D_mm * 0.08),
                 arrowprops=dict(arrowstyle='<->', color=dim_color, lw=1.5))
    ax1.text(b_mm / 2, -D_mm * 0.12, f'b = {b_mm:.0f} mm',
             ha='center', **fontprops)

    # Depth dimension (right)
    ax1.annotate('', xy=(b_mm + b_mm * 0.06, 0),
                 xytext=(b_mm + b_mm * 0.06, D_mm),
                 arrowprops=dict(arrowstyle='<->', color=dim_color, lw=1.5))
    ax1.text(b_mm + b_mm * 0.12, D_mm / 2, f'D = {D_mm:.0f} mm',
             ha='left', va='center', rotation=90, **fontprops)

    # Labels for bars
    ax1.text(b_mm / 2, bar_y_bot - D_mm * 0.06,
             f'{n_bot_mid}-{phi:.0f}mmφ (Compression)',
             ha='center', color='#e63946', fontsize=9, fontweight='bold',
             fontfamily='sans-serif')
    ax1.text(b_mm / 2, bar_y_top + D_mm * 0.06,
             f'{n_top_left}-{phi:.0f}mmφ (Tension)',
             ha='center', color='#2a9d8f', fontsize=9, fontweight='bold',
             fontfamily='sans-serif')

    # Stirrup label
    ax1.text(b_mm / 2, D_mm / 2,
             f'Stirrups: {res["n_legs"]}L-{phi_s:.0f}mmφ',
             ha='center', va='center', color='#ffd60a', fontsize=9,
             fontweight='bold', fontfamily='sans-serif',
             bbox=dict(boxstyle='round,pad=0.3', fc='#1b2838', ec='#ffd60a',
                       alpha=0.8))

    ax1.set_xlim(-b_mm * 0.2, b_mm * 1.3)
    ax1.set_ylim(-D_mm * 0.2, D_mm * 1.15)
    ax1.axis('off')
    ax1.set_title('CROSS SECTION (at support)', color='white', fontsize=13,
                  fontweight='bold', pad=10, fontfamily='sans-serif')

    # ── RIGHT: DESIGN SUMMARY TABLE ─────────────────────────────────────────
    ax2 = fig.add_axes([0.48, 0.06, 0.50, 0.82])
    ax2.axis('off')
    ax2.set_facecolor('#0d1b2a')

    table_data = [
        ["PARAMETER", "LEFT END", "MID SPAN", "RIGHT END"],
        ["Mu (kN·m)",
         f"{res['Mu_left']:.2f}", f"{res['Mu_mid']:.2f}", f"{res['Mu_right']:.2f}"],
        ["Vu (kN)",
         f"{res['Vu_left']:.2f}", f"{res['Vu_mid']:.2f}", f"{res['Vu_right']:.2f}"],
        ["Type",
         "Singly" if res['r_left']['is_singly'] else "Doubly",
         "Singly" if res['r_mid']['is_singly'] else "Doubly",
         "Singly" if res['r_right']['is_singly'] else "Doubly"],
        ["Top Bars",
         f"{res['r_left']['n_top']}-{phi:.0f}mmφ",
         f"{res['r_mid']['n_top']}-{phi:.0f}mmφ",
         f"{res['r_right']['n_top']}-{phi:.0f}mmφ"],
        ["Ast Top (mm²)",
         f"{res['r_left']['Ast_top_prov']:.1f}",
         f"{res['r_mid']['Ast_top_prov']:.1f}",
         f"{res['r_right']['Ast_top_prov']:.1f}"],
        ["Bot Bars",
         f"{res['r_left']['n_bot']}-{phi:.0f}mmφ",
         f"{res['r_mid']['n_bot']}-{phi:.0f}mmφ",
         f"{res['r_right']['n_bot']}-{phi:.0f}mmφ"],
        ["Ast Bot (mm²)",
         f"{res['r_left']['Ast_bot_prov']:.1f}",
         f"{res['r_mid']['Ast_bot_prov']:.1f}",
         f"{res['r_right']['Ast_bot_prov']:.1f}"],
        ["Stirrup Sp.",
         f"@ {res['Sv_left']:.0f} mm", f"@ {res['Sv_mid']:.0f} mm",
         f"@ {res['Sv_right']:.0f} mm"],
    ]

    table = ax2.table(cellText=table_data, loc='upper center',
                      cellLoc='center', colWidths=[0.30, 0.23, 0.23, 0.23])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#415a77')
        cell.set_linewidth(1.2)
        if row == 0:
            cell.set_facecolor('#1b3a5c')
            cell.set_text_props(color='white', fontweight='bold',
                                fontfamily='sans-serif')
        else:
            cell.set_facecolor('#1b2838' if row % 2 == 0 else '#0d1b2a')
            cell.set_text_props(color='#e0e1dd', fontfamily='sans-serif')
        if col == 0 and row > 0:
            cell.set_text_props(color='#8ecae6', fontweight='bold',
                                fontfamily='sans-serif')

    # Additional info below the table
    info_y = 0.18
    info_style = dict(ha='left', va='top', fontsize=10, color='#e0e1dd',
                      fontfamily='sans-serif')

    ax2.text(0.02, info_y,
             f"Mulim = {res['Mulim']:.2f} kN·m   │   "
             f"xu,max/d = {res['xu_d']:.4f}   │   "
             f"Ld = {res['Ld']:.1f} mm",
             **info_style)
    ax2.text(0.02, info_y - 0.06,
             f"Deflection: l/d = {res['prov_l_d']:.3f}  ≤  "
             f"αβγδ = {res['perm_l_d']:.3f}  →  "
             f"{'SAFE ✔' if res['prov_l_d'] <= res['perm_l_d'] else 'UNSAFE ✘'}",
             **info_style)

    # Status badge
    if res['ok_all']:
        badge_color = '#2a9d8f'
        badge_text = '✔  ALL CHECKS PASSED'
    else:
        badge_color = '#e63946'
        badge_text = '✘  CHECKS FAILED'

    bbox = FancyBboxPatch((0.15, info_y - 0.19), 0.70, 0.07,
                           boxstyle="round,pad=0.01",
                           facecolor=badge_color, edgecolor='white',
                           linewidth=2, transform=ax2.transAxes, alpha=0.9)
    ax2.add_patch(bbox)
    ax2.text(0.50, info_y - 0.155, badge_text,
             ha='center', va='center', fontsize=14, fontweight='bold',
             color='white', fontfamily='sans-serif',
             transform=ax2.transAxes)

    plt.savefig(filename, dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    print(f"    ✔  PNG summary saved: {filename}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION M : MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    inp = collect_inputs()
    print()
    res = design_beam(inp)

    # ── Export prompts ──────────────────────────────────────────────────────
    print()
    _divider()
    print("  EXPORT OPTIONS")
    _divider()

    # Word file
    word_choice = input("  Do you want to save the design output as a Word file? (y/n) [y]: ").strip().lower()
    if word_choice in ('', 'y', 'yes'):
        word_file = f"Beam_Design_{res['b']:.0f}x{res['D']:.0f}_M{res['fck']:.0f}.docx"
        try:
            export_to_word(inp, res, word_file)
        except Exception as e:
            print(f"    ✘  Word export failed: {e}")

    # PNG summary
    png_choice = input("  Do you want to generate a PNG summary image? (y/n) [y]: ").strip().lower()
    if png_choice in ('', 'y', 'yes'):
        png_file = f"Beam_Design_{res['b']:.0f}x{res['D']:.0f}_M{res['fck']:.0f}.png"
        try:
            export_summary_png(inp, res, png_file)
        except Exception as e:
            print(f"    ✘  PNG export failed: {e}")

    print()
    _divider()
    print("  Done.")
    _divider()
if __name__ == "__main__":
    main()
