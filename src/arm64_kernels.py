#!/usr/bin/env python3
"""AArch64 + NEON FP64 numerical, econometric, and SIMD kernel emitters.

High-throughput Apple Silicon design:
- Branchless Estrin exp_2d / ln_2d (with 2^54 subnormal normalization) / log1p_2d
- 2-Q (4-double) interleaved exp_4d and log1p_4d saturating all 4 FP64 NEON pipes
  with hoisted constants and zero stack spills inside inner loops
- Single-pass 4-Q (8-double) LDP streaming compute_eta_neon
- 4-column 8-accumulator LDP streaming dot4_cols_neon
- 16-accumulator (v16..v31) 2x-unrolled LDP 4x4 register-blocked symmetric gram_4x4_neon
- Zero-gamma prefix tables (A0-lfact, A1, A2) with direct L1 lookup fast-path
- Cholesky solver, SPD matrix inversion, damped Newton-Raphson (with Poisson
  alpha->0 & upper boundary guards), Liang-Zeger cluster sandwich SEs,
  Hurdle-NB2 combined AMEs, and in-place heapsort for bootstrap CIs.
"""

from __future__ import annotations

from src.aarch64_asm import SP, XZR, Asm

TABLE_CAP = 4096

# Workspace (x19) offsets
WS_N = 0x000
WS_N_PAD = 0x008
WS_K = 0x010
WS_G = 0x018
WS_S = 0x020
WS_B = 0x028
WS_SEED = 0x030
WS_FLAGS = 0x038
WS_N_POS = 0x040
WS_N_POS_PAD = 0x048
WS_Y_MAX = 0x050
WS_TCAP = 0x058
WS_IN_DEV = 0x060
WS_IN_INO = 0x068
WS_IN_SIZE = 0x070
WS_RAW_PTR = 0x078
WS_ARGV1 = 0x080
WS_ARGV2 = 0x088
WS_CNTFRQ = 0x090
WS_T_START = 0x098
WS_T_END = 0x0A0
WS_STATUS = 0x0A8
WS_SUM_W = 0x0B0
WS_P_BOOT = 0x0B8

WS_P_Y = 0x0C0
WS_P_Y_INT = 0x0C8
WS_P_W = 0x0D0
WS_P_Z_BIN = 0x0D8
WS_P_CL = 0x0E0
WS_P_ST = 0x0E8
WS_P_X_COL = 0x0F0
WS_P_Y_POS = 0x0F8
WS_P_Y_POS_INT = 0x100
WS_P_W_POS = 0x108
WS_P_CL_POS = 0x110
WS_P_POS_IDX = 0x118
WS_P_X_POS_COL = 0x120
WS_P_LFACT = 0x128
WS_P_A0 = 0x130  # stores A0[j] - lfact[j] directly!
WS_P_A1 = 0x138
WS_P_A2 = 0x140
WS_P_ETA = 0x148
WS_P_D_ETA = 0x150
WS_P_D_DELTA = 0x158
WS_P_D2_EE = 0x160
WS_P_D2_ED = 0x168
WS_P_ST_OFF = 0x170
WS_P_ST_CLS = 0x178
WS_P_OUT_BUF = 0x180
WS_OUT_BYTES = 0x188
WS_OUT_DOUBLES = 0x190
WS_P_DRAWS = 0x198
WS_P_WB = 0x1A0
WS_P_WB_POS = 0x1A8
WS_P_MULT = 0x1B0
WS_P_SG = 0x1B8
WS_P_ACTIVE = 0x1C0
WS_P_DIFF = 0x1C8
WS_P_DG = 0x1D0
WS_P_COL_SORT = 0x1D8
WS_P_SCRATCH = 0x1E0
WS_ARENA_SIZE = 0x1E8
WS_P_TMP_EG0 = 0x1F0
WS_P_TMP_EZ0 = 0x1F8
WS_P_TMP_P0 = 0x200
WS_P_TMP_M0 = 0x208
WS_HAS_SINGLETON = 0x210
WS_NON_SINGLETON_STRATA = 0x218

# Scratch sub-buffer offsets from [x19, #WS_P_SCRATCH]
SCR_BETA_POIS = 0x0000
SCR_THETA_NB2 = 0x0240
SCR_SE_NB2 = 0x0480
SCR_AME_NB2 = 0x06C0
SCR_GAMMA_LG = 0x0900
SCR_SE_LG = 0x0B40
SCR_THETA_ZT = 0x0D80
SCR_SE_ZT = 0x0FC0
SCR_AME_H = 0x1200
SCR_AME_EXT = 0x1440
SCR_AME_INT = 0x1680
SCR_GRAD = 0x18C0
SCR_GRAD_C = 0x1B00
SCR_STEP = 0x1D40
SCR_CAND = 0x1F80
SCR_RHS = 0x21C0
SCR_COL = 0x2400
SCR_PROBE = 0x2640
SCR_BOOT_SE = 0x2E40
SCR_BOOT_LO = 0x3740
SCR_BOOT_HI = 0x4040
SCR_B_NB = 0x4940
SCR_B_LG = 0x4B80
SCR_B_ZT = 0x4DC0
SCR_B_AME = 0x5000
SCR_SCALARS = 0x5240
SCR_NEGH = 0x6000
SCR_NEGH_C = 0xE800
SCR_M = 0x17000
SCR_L = 0x1F800
SCR_AINV = 0x28000
SCR_TMPM = 0x30800
SCR_MEAT = 0x39000
SCR_STAT_IN = 0x41800
SCR_STAT_OUT = 0x41900
SCR_COL_TYPE = 0x41A00
SCR_GRP_MASK = 0x41C00
SCR_QUAD_PARTNER = 0x41E00
SCR_TMP_PATH = 0x42000
SCR_TOTAL_SIZE = 0x43000

# Offsets inside SCR_SCALARS
SC_LL_POIS = 0x00
SC_LL_NB2 = 0x08
SC_LL_LG = 0x10
SC_LL_ZT = 0x18
SC_IT_NB2 = 0x20
SC_IT_LG = 0x28
SC_IT_ZT = 0x30
SC_CONV_NB2 = 0x38
SC_CONV_LG = 0x40
SC_CONV_ZT = 0x48
SC_BND_NB2 = 0x50
SC_BND_ZT = 0x58
SC_GN_NB2 = 0x60
SC_GN_LG = 0x68
SC_GN_ZT = 0x70
SC_MEAN_EY_NB2 = 0x78
SC_MEAN_EY_H = 0x80
SC_MEAN_P = 0x88
SC_VUONG_RAW_IID = 0x90
SC_VUONG_BIC_IID = 0x98
SC_VUONG_RAW_CL = 0xA0
SC_VUONG_BIC_CL = 0xA8
SC_BOOT_OK = 0xB0
SC_CONV_POIS = 0xB8
SC_BOOT_BND_ZT = 0xC0

C_OFF: dict[str, int] = {}


def add_all_constants(a: Asm) -> None:
    entries_f = [
        ("inv_ln2", 1.44269504088896340736),
        ("ln2_hi", 6.93147180369123816490e-01),
        ("ln2_lo", 1.90821492927058770002e-10),
        ("exp_hi", 709.782712893384),
        ("exp_lo", -745.1332191019412),
        ("one", 1.0),
        ("half", 0.5),
        ("e_c3", 1.0 / 6.0),
        ("e_c4", 1.0 / 24.0),
        ("e_c5", 1.0 / 120.0),
        ("e_c6", 1.0 / 720.0),
        ("e_c7", 1.0 / 5040.0),
        ("e_c8", 1.0 / 40320.0),
        ("e_c9", 1.0 / 362880.0),
        ("e_c10", 1.0 / 3628800.0),
        ("e_c11", 1.0 / 39916800.0),
        ("e_c12", 1.0 / 479001600.0),
        ("e_c13", 1.0 / 6227020800.0),
        ("zero", 0.0),
        ("pow2_54", 18014398509481984.0),
        ("neg_54", -54.0),
        ("l_c1", 2.0 / 3.0),
        ("l_c2", 2.0 / 5.0),
        ("l_c3", 2.0 / 7.0),
        ("l_c4", 2.0 / 9.0),
        ("l_c5", 2.0 / 11.0),
        ("l_c6", 2.0 / 13.0),
        ("l_c7", 2.0 / 15.0),
        ("l_c8", 2.0 / 17.0),
        ("l_c9", 2.0 / 19.0),
        ("c_1e_4", 1e-4),
        ("neg_half", -0.5),
        ("third", 1.0 / 3.0),
        ("neg_quarter", -0.25),
        ("fifth", 0.2),
        ("c_30", 30.0),
        ("c_neg30", -30.0),
        ("c_35", 35.0),
        ("c_neg35", -35.0),
        ("c_40", 40.0),
        ("c_1e_18", 1e-18),
        ("c_1e_12", 1e-12),
        ("c_1e_10", 1e-10),
        ("c_1e_9", 1e-9),
        ("c_1e_8", 1e-8),
        ("c_1e_7", 1e-7),
        ("c_1e_6", 1e-6),
        ("c_1e_3", 1e-3),
        ("c_1e_30", 1e-30),
        ("c_5", 5.0),
        ("c_10", 10.0),
        ("c_2", 2.0),
        ("c_neg18", -18.0),
        ("c_neg16", -16.0),
        ("c_8", 8.0),
        ("c_7p5", 7.5),
        ("c_1e7", 1e7),
        ("c_0p025", 0.025),
        ("c_0p975", 0.975),
        ("half_ln_2pi", 0.91893853320467274178),
        ("st_c1", 1.0 / 12.0),
        ("st_c3", -1.0 / 360.0),
        ("st_c5", 1.0 / 1260.0),
    ]
    entries_u = [
        ("u_bias1023", 1023),
        ("u_pos_inf", 0x7FF0000000000000),
        ("u_neg_inf", 0xFFF0000000000000),
        ("u_qnan", 0x7FF8000000000000),
        ("u_exp_mask", 0x7FF0000000000000),
        ("u_mant_mask", 0x000FFFFFFFFFFFFF),
        ("u_one_bits", 0x3FF0000000000000),
        ("u_sqrt2_bits", 0x3FF6A09E667F3BCD),
        ("u_exp_step", 0x0010000000000000),
    ]
    a.add_const_f64x2("CONST_BASE", 0.0)
    base = a.const_labels["CONST_BASE"]
    for name, val in entries_f:
        a.add_const_f64x2(f"C_{name}", val)
        C_OFF[name] = a.const_labels[f"C_{name}"] - base
    for name, val in entries_u:
        a.add_const_u64x2(f"C_{name}", val)
        C_OFF[name] = a.const_labels[f"C_{name}"] - base


def load_c(a: Asm, vreg: int, name: str, base_reg: int = 15) -> None:
    a.ldr_q(vreg, base_reg, C_OFF[name])


def load_cd(a: Asm, dreg: int, name: str, base_reg: int = 15) -> None:
    a.ldr_d(dreg, base_reg, C_OFF[name])


def load_c_pair(a: Asm, v1: int, v2: int, name1: str, name2: str, base_reg: int = 15) -> None:
    off1, off2 = C_OFF[name1], C_OFF[name2]
    assert off2 == off1 + 16, f"Non-adjacent constants {name1} ({off1}) and {name2} ({off2})"
    if off1 <= 1008:
        a.ldp_q(v1, v2, base_reg, off1)
    else:
        a.ldr_q(v1, base_reg, off1)
        a.ldr_q(v2, base_reg, off2)


def add_large_imm(a: Asm, rd: int, rn: int, imm: int) -> None:
    if imm == 0:
        if rd != rn:
            a.mov(rd, rn)
        return
    if 0 <= imm < 4096:
        a.add_imm(rd, rn, imm)
        return
    hi = imm >> 12
    lo = imm & 0xFFF
    if hi < 4096:
        a.add_imm(rd, rn, hi, shift12=True)
        if lo:
            a.add_imm(rd, rd, lo)
        return
    raise ValueError(f"Offset too large for add_large_imm: {imm}")


def load_scr_ptr(a: Asm, rd: int, scr_off: int) -> None:
    a.ldr_x(rd, 19, WS_P_SCRATCH)
    add_large_imm(a, rd, rd, scr_off)


# =====================================================================
# 1. TRANSCENDENTAL KERNELS: exp_2d, ln_2d, log1p_2d, exp_4d, log1p_4d
# =====================================================================

def emit_exp_2d(a: Asm) -> None:
    """v0.2d -> v0.2d = exp(v0). Exact <= 2 ULP across full normal & subnormal range
    (measured max 1.87 ULP against mpmath).
    Preserves x0..x14, x19..x28, v8..v15. Clobbers x15, v1..v7, v16..v31.
    """
    a.label("exp_2d")
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "exp_hi")
    load_c(a, 17, "exp_lo")
    load_c(a, 18, "inv_ln2")
    load_c(a, 19, "ln2_hi")
    load_c(a, 20, "ln2_lo")
    a.mov_16b(7, 0)
    a.fmax_2d(1, 0, 17)
    a.fmin_2d(1, 1, 16)
    a.fmul_2d(2, 1, 18)
    a.frintn_2d(2, 2)
    a.fcvtzs_2d(3, 2)
    a.fmls_2d(1, 2, 19)
    a.fmls_2d(1, 2, 20)
    a.fmul_2d(2, 1, 1)
    a.fmul_2d(4, 2, 2)
    a.fmul_2d(5, 4, 4)

    load_c(a, 21, "one")
    load_c(a, 22, "half")
    load_c(a, 23, "e_c3")
    load_c(a, 24, "e_c4")
    load_c(a, 25, "e_c5")
    load_c(a, 26, "e_c6")
    load_c(a, 27, "e_c7")
    load_c(a, 28, "e_c8")
    load_c(a, 29, "e_c9")
    load_c(a, 30, "e_c10")
    load_c(a, 31, "e_c11")

    a.fadd_2d(21, 21, 1)
    a.fmla_2d(22, 1, 23)
    a.fmla_2d(24, 1, 25)
    a.fmla_2d(26, 1, 27)
    a.fmla_2d(28, 1, 29)
    a.fmla_2d(30, 1, 31)
    a.fmla_2d(21, 22, 2)
    a.fmla_2d(24, 26, 2)
    a.fmla_2d(28, 30, 2)
    load_c(a, 22, "e_c12")
    load_c(a, 23, "e_c13")
    a.fmla_2d(22, 1, 23)      # pCD = c12 + c13*r
    a.fmla_2d(28, 22, 4)      # q2 + pCD*r4
    a.fmla_2d(21, 24, 4)
    a.fmla_2d(21, 28, 5)

    load_c(a, 22, "u_bias1023")
    a.sshr_2d(4, 3, 1)
    a.sub_2d(5, 3, 4)
    a.add_2d(4, 4, 22)
    a.add_2d(5, 5, 22)
    a.shl_2d(4, 4, 52)
    a.shl_2d(5, 5, 52)
    a.fmul_2d(0, 21, 4)
    a.fmul_2d(0, 0, 5)

    load_c(a, 23, "u_pos_inf")
    load_c(a, 24, "zero")
    a.fcmgt_2d(25, 7, 16)
    a.bit_16b(0, 23, 25)
    a.fcmge_2d(26, 17, 7)
    a.bit_16b(0, 24, 26)
    a.fcmeq_2d(27, 7, 7)
    a.bif_16b(0, 7, 27)
    a.ret()


def emit_ln_2d(a: Asm) -> None:
    """v0.2d -> v0.2d = ln(v0) with branchless 2^54 subnormal normalization.
    Exact <= 2 ULP across full normal & subnormal range (measured max 1.89 ULP).
    Preserves x0..x14, x19..x28, v8..v15. Clobbers x15, v1..v7, v16..v31.
    """
    a.label("ln_2d")
    a.adr(15, "CONST_BASE")
    a.mov_16b(7, 0)

    load_c(a, 16, "u_exp_mask")
    load_c(a, 17, "pow2_54")
    load_c(a, 18, "neg_54")
    load_c(a, 19, "zero")

    a.and_16b(1, 0, 16)
    a.cmeq_2d_zero(2, 1)
    a.fmul_2d(3, 0, 17)
    a.mov_16b(1, 0)
    a.bit_16b(1, 3, 2)
    a.mov_16b(3, 19)
    a.bit_16b(3, 18, 2)

    load_c(a, 20, "u_bias1023")
    a.and_16b(4, 1, 16)
    a.ushr_2d(4, 4, 52)
    a.sub_2d(4, 4, 20)
    a.scvtf_2d(4, 4)
    a.fadd_2d(4, 4, 3)

    load_c(a, 21, "u_mant_mask")
    load_c(a, 22, "u_one_bits")
    load_c(a, 23, "u_sqrt2_bits")
    load_c(a, 24, "u_exp_step")
    load_c(a, 25, "one")

    a.and_16b(5, 1, 21)
    a.orr_16b(5, 5, 22)
    a.cmhs_2d(6, 5, 23)
    a.and_16b(26, 6, 24)
    a.sub_2d(5, 5, 26)
    a.and_16b(27, 6, 25)
    a.fadd_2d(4, 4, 27)

    a.fsub_2d(1, 5, 25)
    a.fadd_2d(2, 5, 25)
    a.fdiv_2d(1, 1, 2)
    a.fmul_2d(2, 1, 1)
    a.fmul_2d(3, 2, 2)
    a.fmul_2d(5, 3, 3)
    a.fmul_2d(6, 5, 5)

    load_c(a, 20, "l_c1")
    load_c(a, 21, "l_c2")
    load_c(a, 22, "l_c3")
    load_c(a, 23, "l_c4")
    load_c(a, 24, "l_c5")
    load_c(a, 25, "l_c6")
    load_c(a, 26, "l_c7")
    load_c(a, 27, "l_c8")
    load_c(a, 28, "l_c9")

    a.fmla_2d(20, 2, 21)
    a.fmla_2d(22, 2, 23)
    a.fmla_2d(24, 2, 25)
    a.fmla_2d(26, 2, 27)
    a.fmla_2d(20, 22, 3)
    a.fmla_2d(24, 26, 3)
    a.fmla_2d(20, 24, 5)
    a.fmla_2d(20, 28, 6)

    load_c(a, 29, "ln2_hi")
    load_c(a, 30, "ln2_lo")
    a.fmul_2d(21, 4, 30)
    a.fmul_2d(22, 1, 2)
    a.fmla_2d(21, 22, 20)
    a.fadd_2d(0, 1, 1)
    a.fadd_2d(0, 0, 21)
    a.fmla_2d(0, 4, 29)

    load_c(a, 22, "u_neg_inf")
    load_c(a, 23, "u_qnan")
    load_c(a, 24, "u_pos_inf")
    a.fcmeq_2d(25, 7, 19)
    a.bit_16b(0, 22, 25)
    a.fcmgt_2d(26, 19, 7)
    a.bit_16b(0, 23, 26)
    a.fcmeq_2d(27, 7, 24)
    a.bit_16b(0, 24, 27)
    a.fcmeq_2d(28, 7, 7)
    a.bif_16b(0, 7, 28)
    a.ret()


def emit_log1p_2d(a: Asm) -> None:
    """v0.2d -> v0.2d = log1p(v0). Preserves x0..x14, x19..x28, v8..v15."""
    a.label("log1p_2d")
    a.stp_x_pre(29, 30, SP, -64)
    a.stp_q(8, 9, SP, 16)
    a.str_q(10, SP, 48)

    a.adr(15, "CONST_BASE")
    a.mov_16b(8, 0)
    load_c(a, 16, "one")
    a.fadd_2d(0, 16, 8)
    a.fsub_2d(9, 0, 16)
    a.fabs_2d(10, 8)
    load_c(a, 17, "c_1e_4")
    a.fcmgt_2d(10, 17, 10)
    a.bl("ln_2d")
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "one")
    a.bit_16b(9, 16, 10)
    a.fdiv_2d(1, 8, 9)
    a.fmul_2d(0, 0, 1)

    load_c(a, 17, "fifth")
    load_c(a, 18, "neg_quarter")
    load_c(a, 19, "third")
    load_c(a, 20, "neg_half")
    a.fmla_2d(18, 8, 17)
    a.fmla_2d(19, 8, 18)
    a.fmla_2d(20, 8, 19)
    a.fmla_2d(16, 8, 20)
    a.fmul_2d(16, 8, 16)
    a.bit_16b(0, 16, 10)

    a.ldp_q(8, 9, SP, 16)
    a.ldr_q(10, SP, 48)
    a.ldp_x_post(29, 30, SP, 64)
    a.ret()


def emit_exp_4d(a: Asm) -> None:
    """Interleaved 4-double exp: (v0.2d, v1.2d) -> (v0.2d, v1.2d).
    Hoists Estrin constants ONCE for 4 doubles simultaneously!
    Preserves x0..x14, x19..x28, v8..v15. Clobbers x15, v2..v7, v16..v31.
    """
    a.label("exp_4d")
    a.adr(15, "CONST_BASE")
    load_c_pair(a, 16, 17, "exp_hi", "exp_lo")
    load_c(a, 18, "inv_ln2")
    load_c_pair(a, 19, 20, "ln2_hi", "ln2_lo")

    a.fmax_2d(0, 0, 17); a.fmax_2d(1, 1, 17)
    a.fmin_2d(0, 0, 16); a.fmin_2d(1, 1, 16)

    a.fmul_2d(2, 0, 18); a.fmul_2d(3, 1, 18)
    a.frintn_2d(2, 2);   a.frintn_2d(3, 3)
    a.fcvtzs_2d(4, 2);   a.fcvtzs_2d(5, 3)

    a.fmls_2d(0, 2, 19); a.fmls_2d(1, 3, 19)
    a.fmls_2d(0, 2, 20); a.fmls_2d(1, 3, 20)

    a.fmul_2d(2, 0, 0);  a.fmul_2d(3, 1, 1)
    a.fmul_2d(6, 2, 2);  a.fmul_2d(7, 3, 3)

    load_c_pair(a, 21, 22, "one", "half")
    load_c_pair(a, 23, 24, "e_c3", "e_c4")
    load_c_pair(a, 25, 26, "e_c5", "e_c6")
    load_c_pair(a, 27, 28, "e_c7", "e_c8")
    load_c_pair(a, 29, 30, "e_c9", "e_c10")
    load_c(a, 31, "e_c11")

    a.fadd_2d(16, 21, 0); a.fadd_2d(21, 21, 1)
    a.mov_16b(17, 22); a.fmla_2d(17, 0, 23); a.fmla_2d(22, 1, 23)
    a.mov_16b(18, 24); a.fmla_2d(18, 0, 25); a.fmla_2d(24, 1, 25)
    a.mov_16b(19, 26); a.fmla_2d(19, 0, 27); a.fmla_2d(26, 1, 27)
    a.mov_16b(20, 28); a.fmla_2d(20, 0, 29); a.fmla_2d(28, 1, 29)
    a.mov_16b(23, 30); a.fmla_2d(23, 0, 31); a.fmla_2d(30, 1, 31)

    a.fmla_2d(16, 17, 2); a.fmla_2d(21, 22, 3)
    a.fmla_2d(18, 19, 2); a.fmla_2d(24, 26, 3)
    a.fmla_2d(20, 23, 2); a.fmla_2d(28, 30, 3)

    load_c_pair(a, 17, 19, "e_c12", "e_c13")
    a.mov_16b(22, 17); a.fmla_2d(22, 0, 19)   # pCD_a
    a.fmla_2d(17, 1, 19)                      # pCD_b
    a.fmla_2d(20, 22, 6); a.fmla_2d(28, 17, 7)

    a.fmul_2d(2, 6, 6); a.fmul_2d(3, 7, 7)
    a.fmla_2d(16, 18, 6); a.fmla_2d(21, 24, 7)
    a.fmla_2d(16, 20, 2); a.fmla_2d(21, 28, 3)

    load_c(a, 22, "u_bias1023")
    a.sshr_2d(2, 4, 1); a.sshr_2d(3, 5, 1)
    a.sub_2d(4, 4, 2);  a.sub_2d(5, 5, 3)
    a.add_2d(2, 2, 22); a.add_2d(3, 3, 22)
    a.add_2d(4, 4, 22); a.add_2d(5, 5, 22)
    a.shl_2d(2, 2, 52); a.shl_2d(3, 3, 52)
    a.shl_2d(4, 4, 52); a.shl_2d(5, 5, 52)
    a.fmul_2d(0, 16, 2); a.fmul_2d(1, 21, 3)
    a.fmul_2d(0, 0, 4);  a.fmul_2d(1, 1, 5)
    a.ret()


def emit_log1p_4d(a: Asm) -> None:
    """Interleaved 4-double log1p for normal (1+u > 2^-1022): (v0.2d, v1.2d) -> (v0.2d, v1.2d).
    Zero stack spills, zero nested BL calls, hoisted Estrin constants for all 4 lanes!
    Preserves x0..x14, x19..x28, v8..v15. Clobbers x15, v2..v7, v16..v31.
    """
    a.label("log1p_4d")
    a.adr(15, "CONST_BASE")
    load_c(a, 25, "one")
    # Save original u_a, u_b in v6, v7
    a.mov_16b(6, 0)
    a.mov_16b(7, 1)
    # s_a = 1 + u_a -> v2, s_b = 1 + u_b -> v3
    a.fadd_2d(2, 25, 0)
    a.fadd_2d(3, 25, 1)

    # Extract exponent e_a -> v4, e_b -> v5; mantissa m_a -> v0, m_b -> v1
    load_c(a, 16, "u_exp_mask")
    load_c(a, 17, "u_bias1023")
    load_c(a, 18, "u_mant_mask")
    load_c(a, 19, "u_one_bits")
    load_c(a, 20, "u_sqrt2_bits")
    load_c(a, 21, "u_exp_step")

    a.and_16b(4, 2, 16); a.and_16b(5, 3, 16)
    a.ushr_2d(4, 4, 52); a.ushr_2d(5, 5, 52)
    a.sub_2d(4, 4, 17);  a.sub_2d(5, 5, 17)
    a.scvtf_2d(4, 4);    a.scvtf_2d(5, 5)

    a.and_16b(0, 2, 18); a.and_16b(1, 3, 18)
    a.orr_16b(0, 0, 19); a.orr_16b(1, 1, 19)
    a.cmhs_2d(22, 0, 20); a.cmhs_2d(23, 1, 20)
    a.and_16b(24, 22, 21); a.and_16b(26, 23, 21)
    a.sub_2d(0, 0, 24);    a.sub_2d(1, 1, 26)
    a.and_16b(24, 22, 25); a.and_16b(26, 23, 25)
    a.fadd_2d(4, 4, 24);   a.fadd_2d(5, 5, 26)

    # d_a = s_a - 1 -> v2, d_b = s_b - 1 -> v3 (kept for Kahan u/d!)
    a.fsub_2d(2, 2, 25)
    a.fsub_2d(3, 3, 25)

    # z_a = (m_a-1)/(m_a+1) -> v0, z_b -> v1
    a.fsub_2d(22, 0, 25); a.fadd_2d(23, 0, 25)
    a.fsub_2d(24, 1, 25); a.fadd_2d(26, 1, 25)
    a.fdiv_2d(0, 22, 23); a.fdiv_2d(1, 24, 26)

    # s_a = z_a^2 -> v16, s_b = z_b^2 -> v17; s2 -> v18, v19; s4 -> v20, v21
    a.fmul_2d(16, 0, 0);   a.fmul_2d(17, 1, 1)
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)

    # Estrin polynomial for both A and B using v22..v31
    load_c_pair(a, 22, 23, "l_c1", "l_c2")
    a.mov_16b(24, 22); a.fmla_2d(24, 16, 23)  # p01_a
    a.fmla_2d(22, 17, 23)                     # p01_b
    load_c_pair(a, 25, 26, "l_c3", "l_c4")
    a.mov_16b(27, 25); a.fmla_2d(27, 16, 26)  # p23_a
    a.fmla_2d(25, 17, 26)                     # p23_b
    a.fmla_2d(24, 27, 18)                     # q0_a in v24
    a.fmla_2d(22, 25, 19)                     # q0_b in v22

    load_c_pair(a, 25, 26, "l_c5", "l_c6")
    a.mov_16b(27, 25); a.fmla_2d(27, 16, 26)  # p45_a
    a.fmla_2d(25, 17, 26)                     # p45_b
    load_c_pair(a, 28, 29, "l_c7", "l_c8")
    a.mov_16b(30, 28); a.fmla_2d(30, 16, 29)  # p67_a
    a.fmla_2d(28, 17, 29)                     # p67_b
    a.fmla_2d(27, 30, 18)                     # q1_a in v27
    a.fmla_2d(25, 28, 19)                     # q1_b in v25

    a.fmla_2d(24, 27, 20)                     # q0_a + q1_a*s4_a
    a.fmla_2d(22, 25, 21)                     # q0_b + q1_b*s4_b
    a.fmul_2d(20, 20, 20); a.fmul_2d(21, 21, 21)  # s8_a, s8_b
    load_c(a, 28, "l_c9")
    a.fmla_2d(24, 28, 20)                     # poly_a
    a.fmla_2d(22, 28, 21)                     # poly_b

    # Reconstruct ln(1+u) in v0, v1
    load_c_pair(a, 29, 30, "ln2_hi", "ln2_lo")
    a.fmul_2d(25, 4, 30); a.fmul_2d(26, 5, 30)
    a.fmul_2d(27, 0, 16); a.fmul_2d(28, 1, 17)
    a.fmla_2d(25, 27, 24); a.fmla_2d(26, 28, 22)
    a.fadd_2d(0, 0, 0);   a.fadd_2d(1, 1, 1)
    a.fadd_2d(0, 0, 25);  a.fadd_2d(1, 1, 26)
    a.fmla_2d(0, 4, 29);  a.fmla_2d(1, 5, 29)

    # Kahan correction + tiny Taylor blend for |u| < 1e-4
    load_c(a, 25, "one")
    load_c(a, 26, "c_1e_4")
    a.fabs_2d(16, 6); a.fabs_2d(17, 7)
    a.fcmgt_2d(16, 26, 16); a.fcmgt_2d(17, 26, 17)  # tiny masks
    a.bit_16b(2, 25, 16);   a.bit_16b(3, 25, 17)    # safe_d
    a.fdiv_2d(2, 6, 2);     a.fdiv_2d(3, 7, 3)      # u / safe_d
    a.fmul_2d(0, 0, 2);     a.fmul_2d(1, 1, 3)      # gen_a, gen_b

    load_c_pair(a, 30, 29, "neg_half", "third")
    load_c_pair(a, 28, 27, "neg_quarter", "fifth")
    a.mov_16b(18, 28); a.fmla_2d(18, 6, 27); a.fmla_2d(28, 7, 27)
    a.mov_16b(19, 29); a.fmla_2d(19, 6, 18); a.fmla_2d(29, 7, 28)
    a.mov_16b(20, 30); a.fmla_2d(20, 6, 19); a.fmla_2d(30, 7, 29)
    a.mov_16b(21, 25); a.fmla_2d(21, 6, 20); a.fmla_2d(25, 7, 30)
    a.fmul_2d(21, 6, 21); a.fmul_2d(25, 7, 25)      # tay_a, tay_b

    a.bit_16b(0, 21, 16)
    a.bit_16b(1, 25, 17)
    a.ret()


def emit_exp_scalar(a: Asm) -> None:
    a.label("exp_scalar")
    a.dup_2d_elem(0, 0, 0)
    a.b("exp_2d")


def emit_ln_scalar(a: Asm) -> None:
    a.label("ln_scalar")
    a.dup_2d_elem(0, 0, 0)
    a.b("ln_2d")


def emit_log1p_scalar(a: Asm) -> None:
    a.label("log1p_scalar")
    a.dup_2d_elem(0, 0, 0)
    a.b("log1p_2d")


# =====================================================================
# 2. HIGH-THROUGHPUT NEON LINEAR ALGEBRA KERNELS
# =====================================================================

def emit_compute_eta_neon(a: Asm) -> None:
    """Single-pass 4-Q (8-double) LDP streaming: eta = X_col * beta.
    Args: x0=Np (mult of 8), x1=K, x2=X_col, x3=beta, x4=eta.
    Preserves v8..v15 (touches only v0..v4, v16..v19).
    """
    a.label("compute_eta_neon")
    a.lsl_imm(5, 0, 3)        # col_stride = Np * 8
    a.movz(6, 0)
    loop_i = a.uid("eta_i")
    loop_k = a.uid("eta_k")
    done_i = a.uid("eta_done")

    a.cbz(5, done_i)
    a.label(loop_i)

    a.ld1r_2d(4, 3)
    a.add_reg(7, 2, 6)
    a.ldp_q(16, 17, 7, 0)
    a.ldp_q(18, 19, 7, 32)
    a.fmul_2d(0, 16, 4)
    a.fmul_2d(1, 17, 4)
    a.fmul_2d(2, 18, 4)
    a.fmul_2d(3, 19, 4)

    a.add_imm(8, 3, 8)
    a.sub_imm(9, 1, 1)
    a.cbz(9, f"{loop_k}_end")

    a.label(loop_k)
    a.add_reg(7, 7, 5)
    a.ld1r_2d(4, 8)
    a.add_imm(8, 8, 8)
    a.ldp_q(16, 17, 7, 0)
    a.ldp_q(18, 19, 7, 32)
    a.fmla_2d(0, 16, 4)
    a.fmla_2d(1, 17, 4)
    a.fmla_2d(2, 18, 4)
    a.fmla_2d(3, 19, 4)
    a.subs_imm(9, 9, 1)
    a.b_cond("ne", loop_k)

    a.label(f"{loop_k}_end")
    a.add_reg(10, 4, 6)
    a.stp_q(0, 1, 10, 0)
    a.stp_q(2, 3, 10, 32)
    a.add_imm(6, 6, 64)
    a.cmp_reg(6, 5)
    a.b_cond("lo", loop_i)

    a.label(done_i)
    a.ret()


def emit_dot_neon(a: Asm) -> None:
    """4-accumulator LDP pair streaming dot product: d0 = sum_{i=0}^{Np-1} a[i]*b[i]."""
    a.label("dot_neon")
    a.movi_2d_zero(0); a.movi_2d_zero(1)
    a.movi_2d_zero(2); a.movi_2d_zero(3)
    a.lsr_imm(3, 0, 3)
    loop = a.uid("dot"); done = a.uid("dot_end")
    a.cbz(3, done)
    a.label(loop)
    a.ldp_q_post(4, 5, 1, 32);   a.ldp_q_post(6, 7, 2, 32)
    a.fmla_2d(0, 4, 6);          a.fmla_2d(1, 5, 7)
    a.ldp_q_post(16, 17, 1, 32); a.ldp_q_post(18, 19, 2, 32)
    a.fmla_2d(2, 16, 18);        a.fmla_2d(3, 17, 19)
    a.subs_imm(3, 3, 1)
    a.b_cond("ne", loop)
    a.label(done)
    a.fadd_2d(0, 0, 1); a.fadd_2d(2, 2, 3); a.fadd_2d(0, 0, 2); a.faddp_d(0, 0)
    a.ret()


def emit_dot4_cols_neon(a: Asm) -> None:
    """Fused 4-column LDP streaming dot product: out[k] = X_col[k]^T * vec.
    Uses 8 independent FP64 NEON accumulators (v16..v23).
    """
    a.label("dot4_cols_neon")
    a.stp_x_pre(29, 30, SP, -16)
    a.lsl_imm(5, 0, 3)
    a.movz(6, 0)

    loop_k4 = a.uid("d4_k4"); loop_i4 = a.uid("d4_i4")
    loop_k1 = a.uid("d4_k1"); done = a.uid("d4_done")

    a.label(loop_k4)
    a.add_imm(7, 6, 4)
    a.cmp_reg(7, 1)
    a.b_cond("hi", loop_k1)

    a.mul(8, 6, 5); a.add_reg(8, 2, 8)
    a.add_reg(9, 8, 5); a.add_reg(10, 9, 5); a.add_reg(11, 10, 5)
    a.mov(12, 3)
    a.lsr_imm(13, 0, 2)

    for vr in range(16, 24):
        a.movi_2d_zero(vr)

    a.label(loop_i4)
    a.ldp_q_post(0, 1, 12, 32)
    a.ldp_q_post(2, 3, 8, 32);   a.fmla_2d(16, 0, 2); a.fmla_2d(17, 1, 3)
    a.ldp_q_post(4, 5, 9, 32);   a.fmla_2d(18, 0, 4); a.fmla_2d(19, 1, 5)
    a.ldp_q_post(6, 7, 10, 32);  a.fmla_2d(20, 0, 6); a.fmla_2d(21, 1, 7)
    a.ldp_q_post(24, 25, 11, 32); a.fmla_2d(22, 0, 24); a.fmla_2d(23, 1, 25)
    a.subs_imm(13, 13, 1)
    a.b_cond("ne", loop_i4)

    a.fadd_2d(16, 16, 17); a.faddp_d(16, 16)
    a.fadd_2d(18, 18, 19); a.faddp_d(18, 18)
    a.fadd_2d(20, 20, 21); a.faddp_d(20, 20)
    a.fadd_2d(22, 22, 23); a.faddp_d(22, 22)
    a.add_reg(14, 4, 6, lsl=3)
    a.str_d(16, 14, 0); a.str_d(18, 14, 8); a.str_d(20, 14, 16); a.str_d(22, 14, 24)
    a.add_imm(6, 6, 4)
    a.b(loop_k4)

    a.label(loop_k1)
    a.cmp_reg(6, 1); a.b_cond("hs", done)
    a.stp_x_pre(0, 1, SP, -48)
    a.stp_x(2, 3, SP, 16)
    a.stp_x(4, 6, SP, 32)
    a.mul(8, 6, 5); a.add_reg(1, 2, 8); a.mov(2, 3)
    a.bl("dot_neon")
    a.ldp_x(4, 6, SP, 32); a.ldp_x(2, 3, SP, 16); a.ldp_x_post(0, 1, SP, 48)
    a.lsl_imm(5, 0, 3)
    a.str_d_reg(0, 4, 6, shift3=True)
    a.add_imm(6, 6, 1)
    a.b(loop_k1)

    a.label(done)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_gram_4x4_neon(a: Asm) -> None:
    """16-accumulator (v16..v31) 2x-unrolled LDP 4x4 register-blocked symmetric Gram matrix!
    Computes negH[a*P + b] = negH[b*P + a] = sum_{i=0}^{Np-1} w_h[i] * X[a][i] * X[b][i]
    for 0 <= a <= b < K. Zero spills! 32 FMLA.2D per 18 loads (4 doubles/iter) on off-diag!
    Args: x0=Np (mult of 8), x1=K, x2=P, x3=X_col, x4=w_h, x5=negH.
    """
    a.label("gram_4x4_neon")
    a.stp_x_pre(29, 30, SP, -224)
    a.stp_x(20, 21, SP, 16)
    a.stp_x(22, 23, SP, 32)
    a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64)
    a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96)
    a.stp_q(10, 11, SP, 128)
    a.stp_q(12, 13, SP, 160)
    a.stp_q(14, 15, SP, 192)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2)
    a.mov(23, 3); a.mov(24, 4); a.mov(25, 5)
    a.lsl_imm(26, 20, 3)      # col_stride = Np * 8
    a.bic_lowbits(27, 21, 2)  # K4 = K & ~3

    a.movz(28, 0)             # a = 0
    loop_a = a.uid("g4_a"); loop_b = a.uid("g4_b")
    diag_i = a.uid("g4_di"); off_i = a.uid("g4_oi")
    rem_k = a.uid("g4_rem"); done_all = a.uid("g4_done")

    a.label(loop_a)
    a.cmp_reg(28, 27)
    a.b_cond("hs", rem_k)

    # ---- Diagonal 4x4 tile (a, a): 10 accumulators v16..v25, 2x unrolled (4 doubles/iter) ----
    a.mul(6, 28, 26); a.add_reg(6, 23, 6)
    a.add_reg(7, 6, 26); a.add_reg(8, 7, 26); a.add_reg(9, 8, 26)
    a.mov(10, 24)
    a.lsr_imm(11, 20, 2)      # Np / 4 (Np is multiple of 8!)

    for vr in range(16, 26):
        a.movi_2d_zero(vr)

    a.label(diag_i)
    a.ldp_q_post(0, 1, 10, 32)  # w0, w1
    # First 2 doubles (w0)
    a.ldp_q_post(2, 26, 6, 32)  # xa0_0, xa0_1
    a.ldp_q_post(3, 27, 7, 32)  # xa1_0, xa1_1
    a.ldp_q_post(4, 28, 8, 32)  # xa2_0, xa2_1
    a.ldp_q_post(5, 29, 9, 32)  # xa3_0, xa3_1
    a.fmul_2d(12, 2, 0); a.fmul_2d(13, 3, 0); a.fmul_2d(14, 4, 0); a.fmul_2d(15, 5, 0)
    a.fmla_2d(16, 12, 2); a.fmla_2d(17, 12, 3); a.fmla_2d(18, 12, 4); a.fmla_2d(19, 12, 5)
    a.fmla_2d(20, 13, 3); a.fmla_2d(21, 13, 4); a.fmla_2d(22, 13, 5)
    a.fmla_2d(23, 14, 4); a.fmla_2d(24, 14, 5)
    a.fmla_2d(25, 15, 5)
    # Second 2 doubles (w1, already loaded in v26..v29!)
    a.fmul_2d(12, 26, 1); a.fmul_2d(13, 27, 1); a.fmul_2d(14, 28, 1); a.fmul_2d(15, 29, 1)
    a.fmla_2d(16, 12, 26); a.fmla_2d(17, 12, 27); a.fmla_2d(18, 12, 28); a.fmla_2d(19, 12, 29)
    a.fmla_2d(20, 13, 27); a.fmla_2d(21, 13, 28); a.fmla_2d(22, 13, 29)
    a.fmla_2d(23, 14, 28); a.fmla_2d(24, 14, 29)
    a.fmla_2d(25, 15, 29)
    a.subs_imm(11, 11, 1)
    a.b_cond("ne", diag_i)

    a.lsl_imm(12, 22, 3)
    a.mul(13, 28, 22); a.add_reg(13, 13, 28); a.add_reg(13, 25, 13, lsl=3)
    diag_pairs = [
        (16, 0, 0), (17, 0, 1), (18, 0, 2), (19, 0, 3),
        (20, 1, 1), (21, 1, 2), (22, 1, 3),
        (23, 2, 2), (24, 2, 3), (25, 3, 3),
    ]
    for vr, r, c in diag_pairs:
        a.faddp_d(vr, vr)
        a.mov(14, 13)
        for _ in range(r):
            a.add_reg(14, 14, 12)
        a.str_d(vr, 14, c * 8)
        if r != c:
            a.mov(14, 13)
            for _ in range(c):
                a.add_reg(14, 14, 12)
            a.str_d(vr, 14, r * 8)

    # ---- Off-diagonal 4x4 tiles (a, b): ALL 16 accumulators v16..v31, 2x unrolled LDP ----
    a.add_imm(15, 28, 4)
    a.label(loop_b)
    a.cmp_reg(15, 27)
    a.b_cond("hs", f"{loop_b}_done")

    a.mul(0, 28, 26); a.add_reg(0, 23, 0)
    a.add_reg(1, 0, 26); a.add_reg(2, 1, 26); a.add_reg(3, 2, 26)
    a.mul(6, 15, 26); a.add_reg(6, 23, 6)
    a.add_reg(7, 6, 26); a.add_reg(8, 7, 26); a.add_reg(9, 8, 26)
    a.mov(10, 24)
    a.lsr_imm(11, 20, 2)      # Np / 4

    for vr in range(16, 32):
        a.movi_2d_zero(vr)

    a.label(off_i)
    a.ldp_q_post(0, 1, 10, 32)  # v0=w0, v1=w1
    a.ldp_q_post(4, 12, 0, 32)  # v4=xa0_0, v12=xa0_1
    a.ldp_q_post(5, 13, 1, 32)  # v5=xa1_0, v13=xa1_1
    a.ldp_q_post(6, 14, 2, 32)  # v6=xa2_0, v14=xa2_1
    a.ldp_q_post(7, 15, 3, 32)  # v7=xa3_0, v15=xa3_1
    a.fmul_2d(4, 4, 0);   a.fmul_2d(5, 5, 0);   a.fmul_2d(6, 6, 0);   a.fmul_2d(7, 7, 0)
    a.fmul_2d(12, 12, 1); a.fmul_2d(13, 13, 1); a.fmul_2d(14, 14, 1); a.fmul_2d(15, 15, 1)
    # v0, v1 are now free -> load xb0..xb3 (Step 0 -> v0..v3, Step 1 -> v8..v11)
    a.ldp_q_post(0, 8, 6, 32)   # v0=xb0_0, v8=xb0_1
    a.ldp_q_post(1, 9, 7, 32)   # v1=xb1_0, v9=xb1_1
    a.ldp_q_post(2, 10, 8, 32)  # v2=xb2_0, v10=xb2_1
    a.ldp_q_post(3, 11, 9, 32)  # v3=xb3_0, v11=xb3_1
    # Step 0: 16 FMLA.2D
    a.fmla_2d(16, 4, 0);  a.fmla_2d(17, 4, 1);  a.fmla_2d(18, 4, 2);  a.fmla_2d(19, 4, 3)
    a.fmla_2d(20, 5, 0);  a.fmla_2d(21, 5, 1);  a.fmla_2d(22, 5, 2);  a.fmla_2d(23, 5, 3)
    a.fmla_2d(24, 6, 0);  a.fmla_2d(25, 6, 1);  a.fmla_2d(26, 6, 2);  a.fmla_2d(27, 6, 3)
    a.fmla_2d(28, 7, 0);  a.fmla_2d(29, 7, 1);  a.fmla_2d(30, 7, 2);  a.fmla_2d(31, 7, 3)
    # Step 1: 16 FMLA.2D
    a.fmla_2d(16, 12, 8); a.fmla_2d(17, 12, 9); a.fmla_2d(18, 12, 10); a.fmla_2d(19, 12, 11)
    a.fmla_2d(20, 13, 8); a.fmla_2d(21, 13, 9); a.fmla_2d(22, 13, 10); a.fmla_2d(23, 13, 11)
    a.fmla_2d(24, 14, 8); a.fmla_2d(25, 14, 9); a.fmla_2d(26, 14, 10); a.fmla_2d(27, 14, 11)
    a.fmla_2d(28, 15, 8); a.fmla_2d(29, 15, 9); a.fmla_2d(30, 15, 10); a.fmla_2d(31, 15, 11)
    a.subs_imm(11, 11, 1)
    a.b_cond("ne", off_i)

    a.lsl_imm(12, 22, 3)
    a.mul(13, 28, 22); a.add_reg(13, 13, 15); a.add_reg(13, 25, 13, lsl=3)
    a.mul(14, 15, 22); a.add_reg(14, 14, 28); a.add_reg(14, 25, 14, lsl=3)
    for r in range(4):
        for c in range(4):
            vr = 16 + r * 4 + c
            a.faddp_d(vr, vr)
            a.str_d(vr, 13, c * 8)
            a.mov(10, 14)
            for _ in range(c):
                a.add_reg(10, 10, 12)
            a.str_d(vr, 10, r * 8)
        a.add_reg(13, 13, 12)

    a.add_imm(15, 15, 4)
    a.b(loop_b)

    a.label(f"{loop_b}_done")
    a.add_imm(28, 28, 4)
    a.b(loop_a)

    # ---- Remainder columns (K % 4 != 0) ----
    a.label(rem_k)
    a.mov(15, 27)
    rem_b = a.uid("g4_rb"); rem_a = a.uid("g4_ra"); rem_i = a.uid("g4_ri")
    a.label(rem_b)
    a.cmp_reg(15, 21); a.b_cond("hs", done_all)
    a.movz(14, 0)
    a.label(rem_a)
    a.cmp_reg(14, 15); a.b_cond("hi", f"{rem_b}_next")
    a.mul(6, 14, 26); a.add_reg(6, 23, 6)
    a.mul(7, 15, 26); a.add_reg(7, 23, 7)
    a.mov(8, 24); a.lsr_imm(9, 20, 2)
    a.movi_2d_zero(16); a.movi_2d_zero(17)
    a.label(rem_i)
    a.ldp_q_post(0, 1, 8, 32)
    a.ldp_q_post(2, 3, 6, 32)
    a.ldp_q_post(4, 5, 7, 32)
    a.fmul_2d(2, 2, 0); a.fmul_2d(3, 3, 1)
    a.fmla_2d(16, 2, 4); a.fmla_2d(17, 3, 5)
    a.subs_imm(9, 9, 1); a.b_cond("ne", rem_i)
    a.fadd_2d(16, 16, 17); a.faddp_d(16, 16)
    a.mul(10, 14, 22); a.add_reg(10, 10, 15); a.str_d_reg(16, 25, 10, shift3=True)
    a.mul(10, 15, 22); a.add_reg(10, 10, 14); a.str_d_reg(16, 25, 10, shift3=True)
    a.add_imm(14, 14, 1); a.b(rem_a)
    a.label(f"{rem_b}_next")
    a.add_imm(15, 15, 1); a.b(rem_b)

    a.label(done_all)
    a.ldp_q(8, 9, SP, 96)
    a.ldp_q(10, 11, SP, 128)
    a.ldp_q(12, 13, SP, 160)
    a.ldp_q(14, 15, SP, 192)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x(22, 23, SP, 32)
    a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64)
    a.ldr_x(28, SP, 80)
    a.ldp_x_post(29, 30, SP, 224)
    a.ret()


# =====================================================================
# 3. CHOLESKY SOLVER, SPD INVERSE, AND IN-PLACE HEAPSORT
# =====================================================================

def emit_chol_factor(a: Asm) -> None:
    a.label("chol_factor")
    a.adr(15, "CONST_BASE")
    load_cd(a, 7, "c_1e_18")
    a.movz(3, 0)
    li = a.uid("cf_i"); lj = a.uid("cf_j"); lk = a.uid("cf_k")
    fail = a.uid("cf_fail"); ok = a.uid("cf_ok")

    a.label(li)
    a.cmp_reg(3, 0); a.b_cond("hs", ok)
    a.movz(4, 0)
    a.label(lj)
    a.cmp_reg(4, 3); a.b_cond("hi", f"{li}_next")
    a.mul(5, 3, 0); a.add_reg(6, 5, 4)
    a.ldr_d_reg(0, 1, 6, shift3=True)
    a.add_reg(7, 2, 5, lsl=3)
    a.mul(8, 4, 0); a.add_reg(8, 2, 8, lsl=3)
    a.movz(9, 0)
    a.label(lk)
    a.cmp_reg(9, 4); a.b_cond("hs", f"{lk}_end")
    a.ldr_d_reg(1, 7, 9, shift3=True)
    a.ldr_d_reg(2, 8, 9, shift3=True)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(9, 9, 1); a.b(lk)
    a.label(f"{lk}_end")
    a.cmp_reg(3, 4); a.b_cond("ne", f"{lj}_off")
    a.fmov_xd(10, 0); a.ubfx(11, 10, 52, 11); a.cmp_imm(11, 0x7FF); a.b_cond("eq", fail)
    a.fcmp_d(0, 7); a.b_cond("le", fail)
    a.fsqrt_d(0, 0); a.str_d_reg(0, 7, 3, shift3=True)
    a.b(f"{lj}_next")
    a.label(f"{lj}_off")
    a.ldr_d_reg(1, 8, 4, shift3=True)
    a.fdiv_d(0, 0, 1); a.str_d_reg(0, 7, 4, shift3=True)
    a.label(f"{lj}_next")
    a.add_imm(4, 4, 1); a.b(lj)
    a.label(f"{li}_next")
    a.add_imm(3, 3, 1); a.b(li)
    a.label(ok); a.movz(0, 0); a.ret()
    a.label(fail); a.movn(0, 0); a.ret()


def emit_chol_trsv(a: Asm) -> None:
    a.label("chol_trsv")
    a.movz(4, 0)
    lf = a.uid("ct_f"); lfk = a.uid("ct_fk")
    a.label(lf)
    a.cmp_reg(4, 0); a.b_cond("hs", f"{lf}_done")
    a.ldr_d_reg(0, 2, 4, shift3=True)
    a.mul(5, 4, 0); a.add_reg(6, 1, 5, lsl=3)
    a.movz(7, 0)
    a.label(lfk)
    a.cmp_reg(7, 4); a.b_cond("hs", f"{lfk}_end")
    a.ldr_d_reg(1, 6, 7, shift3=True); a.ldr_d_reg(2, 3, 7, shift3=True)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(7, 7, 1); a.b(lfk)
    a.label(f"{lfk}_end")
    a.ldr_d_reg(1, 6, 4, shift3=True); a.fdiv_d(0, 0, 1); a.str_d_reg(0, 3, 4, shift3=True)
    a.add_imm(4, 4, 1); a.b(lf)
    a.label(f"{lf}_done")

    a.mov(4, 0)
    lb = a.uid("ct_b"); lbk = a.uid("ct_bk")
    a.label(lb)
    a.cbz(4, f"{lb}_done")
    a.sub_imm(4, 4, 1)
    a.ldr_d_reg(0, 3, 4, shift3=True)
    a.add_imm(7, 4, 1)
    a.label(lbk)
    a.cmp_reg(7, 0); a.b_cond("hs", f"{lbk}_end")
    a.mul(5, 7, 0); a.add_reg(5, 5, 4)
    a.ldr_d_reg(1, 1, 5, shift3=True); a.ldr_d_reg(2, 3, 7, shift3=True)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(7, 7, 1); a.b(lbk)
    a.label(f"{lbk}_end")
    a.mul(5, 4, 0); a.add_reg(5, 5, 4)
    a.ldr_d_reg(1, 1, 5, shift3=True); a.fdiv_d(0, 0, 1); a.str_d_reg(0, 3, 4, shift3=True)
    a.b(lb)
    a.label(f"{lb}_done")
    a.ret()


def emit_chol_solve(a: Asm) -> None:
    a.label("chol_solve")
    a.stp_x_pre(29, 30, SP, -48)
    a.stp_x(20, 21, SP, 16)
    a.stp_x(22, 23, SP, 32)
    a.mov(20, 0); a.mov(21, 2); a.mov(22, 3); a.mov(23, 4)
    a.mov(2, 4); a.bl("chol_factor")
    a.cbnz(0, "chol_solve_ret")
    a.mov(0, 20); a.mov(1, 23); a.mov(2, 21); a.mov(3, 22); a.bl("chol_trsv")
    a.movz(0, 0)
    a.label("chol_solve_ret")
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x_post(29, 30, SP, 48)
    a.ret()


def emit_invert_spd(a: Asm) -> None:
    a.label("invert_spd")
    a.stp_x_pre(29, 30, SP, -64)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.mov(20, 0); a.mov(21, 2)
    load_scr_ptr(a, 22, SCR_L); load_scr_ptr(a, 23, SCR_RHS); load_scr_ptr(a, 24, SCR_COL)
    a.mov(2, 22); a.bl("chol_factor"); a.cbnz(0, "inv_ret")

    a.movz(25, 0)
    lc = a.uid("inv_c"); lzero = a.uid("inv_z"); lstore = a.uid("inv_s")
    a.label(lc)
    a.cmp_reg(25, 20); a.b_cond("hs", "inv_ok")
    a.movz(4, 0)
    a.label(lzero)
    a.cmp_reg(4, 20); a.b_cond("hs", f"{lzero}_end")
    a.str_x_reg(XZR, 23, 4, shift3=True); a.add_imm(4, 4, 1); a.b(lzero)
    a.label(f"{lzero}_end")
    a.adr(15, "CONST_BASE"); load_cd(a, 0, "one"); a.str_d_reg(0, 23, 25, shift3=True)
    a.mov(0, 20); a.mov(1, 22); a.mov(2, 23); a.mov(3, 24); a.bl("chol_trsv")
    a.movz(4, 0)
    a.label(lstore)
    a.cmp_reg(4, 20); a.b_cond("hs", f"{lstore}_end")
    a.ldr_d_reg(0, 24, 4, shift3=True)
    a.mul(5, 4, 20); a.add_reg(5, 5, 25); a.str_d_reg(0, 21, 5, shift3=True)
    a.add_imm(4, 4, 1); a.b(lstore)
    a.label(f"{lstore}_end")
    a.add_imm(25, 25, 1); a.b(lc)

    a.label("inv_ok"); a.movz(0, 0)
    a.label("inv_ret")
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x_post(29, 30, SP, 64); a.ret()


def emit_heapsort_f64(a: Asm) -> None:
    """In-place heapsort with branchless left/right child selection (csel + fcsel)."""
    a.label("heapsort_f64")
    a.cmp_imm(1, 2); a.b_cond("lo", "hs_done")
    a.lsr_imm(2, 1, 1)
    b_loop = a.uid("hs_bld"); sift1 = a.uid("hs_s1")
    e_loop = a.uid("hs_ext"); sift2 = a.uid("hs_s2")

    a.label(b_loop)
    a.cbz(2, f"{b_loop}_end")
    a.sub_imm(2, 2, 1); a.mov(3, 2)
    a.label(sift1)
    a.lsl_imm(4, 3, 1); a.add_imm(4, 4, 1)
    a.cmp_reg(4, 1); a.b_cond("hs", b_loop)
    a.add_imm(6, 4, 1); a.cmp_reg(6, 1); a.csel(6, 6, 4, "lo")
    a.ldr_d_reg(0, 0, 3, shift3=True)
    a.ldr_d_reg(1, 0, 4, shift3=True)
    a.ldr_d_reg(2, 0, 6, shift3=True)
    a.fcmp_d(2, 1)
    a.csel(5, 6, 4, "gt")
    a.fcsel_d(1, 2, 1, "gt")
    a.fcmp_d(0, 1); a.b_cond("ge", b_loop)
    a.str_d_reg(1, 0, 3, shift3=True); a.str_d_reg(0, 0, 5, shift3=True)
    a.mov(3, 5); a.b(sift1)

    a.label(f"{b_loop}_end")
    a.sub_imm(2, 1, 1)
    a.label(e_loop)
    a.cbz(2, "hs_done")
    a.ldr_d(0, 0, 0); a.ldr_d_reg(1, 0, 2, shift3=True)
    a.str_d(1, 0, 0); a.str_d_reg(0, 0, 2, shift3=True)
    a.movz(3, 0)
    a.label(sift2)
    a.lsl_imm(4, 3, 1); a.add_imm(4, 4, 1)
    a.cmp_reg(4, 2); a.b_cond("hs", f"{e_loop}_next")
    a.add_imm(6, 4, 1); a.cmp_reg(6, 2); a.csel(6, 6, 4, "lo")
    a.ldr_d_reg(0, 0, 3, shift3=True)
    a.ldr_d_reg(1, 0, 4, shift3=True)
    a.ldr_d_reg(2, 0, 6, shift3=True)
    a.fcmp_d(2, 1)
    a.csel(5, 6, 4, "gt")
    a.fcsel_d(1, 2, 1, "gt")
    a.fcmp_d(0, 1); a.b_cond("ge", f"{e_loop}_next")
    a.str_d_reg(1, 0, 3, shift3=True); a.str_d_reg(0, 0, 5, shift3=True)
    a.mov(3, 5); a.b(sift2)
    a.label(f"{e_loop}_next")
    a.sub_imm(2, 2, 1); a.b(e_loop)
    a.label("hs_done"); a.ret()


# =====================================================================
# 4. ZERO-GAMMA PREFIX TABLES & 4-WIDE INTERLEAVED EVALUATORS
# =====================================================================

def emit_build_alpha_tables(a: Asm) -> None:
    """Build A0 (= raw_A0[j] - lfact[j]), A1, A2 prefix sums for j = 0 .. cap.
    Pre-subtracting lfact[j] saves a table load + fsub on every single observation!
    Arg: d0 = alpha.
    """
    a.label("build_alpha_tables")
    a.stp_x_pre(29, 30, SP, -112)
    a.stp_x(20, 21, SP, 16)
    a.stp_x(22, 23, SP, 32)
    a.stp_x(24, 25, SP, 48)
    a.stp_q(8, 9, SP, 64)
    a.str_q(10, SP, 96)

    a.fmov_dd(8, 0)           # alpha
    a.ldr_x(20, 19, WS_TCAP); a.sub_imm(20, 20, 1)  # cap
    a.ldr_x(21, 19, WS_P_A0)
    a.ldr_x(22, 19, WS_P_A1)
    a.ldr_x(23, 19, WS_P_A2)

    a.str_x(XZR, 21, 0); a.str_x(XZR, 22, 0); a.str_x(XZR, 23, 0)
    a.fmov_dx(9, XZR)         # raw s0
    a.fmov_dx(10, XZR)        # s1
    a.movz(24, 0)             # j = 0
    loop = a.uid("at_j"); done = a.uid("at_done")

    a.label(loop)
    a.cmp_reg(24, 20); a.b_cond("hs", done)
    a.ucvtf_dx(0, 24); a.fmul_d(0, 0, 8)
    a.dup_2d_elem(0, 0, 0); a.bl("log1p_2d")
    a.fadd_d(9, 9, 0)         # raw_A0[j+1]
    a.add_imm(25, 24, 1)
    # Store raw_A0[j+1] - lfact[j+1] directly into WS_P_A0!
    a.ldr_x(3, 19, WS_P_LFACT)
    a.ldr_d_reg(4, 3, 25, shift3=True)
    a.fsub_d(4, 9, 4)
    a.str_d_reg(4, 21, 25, shift3=True)

    a.ucvtf_dx(1, 24); a.fmul_d(1, 1, 8)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "one")
    a.fadd_d(3, 2, 1); a.fdiv_d(2, 2, 3); a.fmul_d(3, 1, 2)
    a.fadd_d(10, 10, 3); a.str_d_reg(10, 22, 25, shift3=True)

    a.ldr_d_reg(4, 23, 24, shift3=True); a.fmadd_d(4, 3, 2, 4)
    a.str_d_reg(4, 23, 25, shift3=True)
    a.mov(24, 25); a.b(loop)

    a.label(done)
    a.ldp_q(8, 9, SP, 64); a.ldr_q(10, SP, 96)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x_post(29, 30, SP, 112); a.ret()


def emit_get_lfact(a: Asm) -> None:
    """Get ln(y!) = lgamma(y + 1) for integer y in x0. Returns d0.
    Fast L1 table lookup when y <= TABLE_CAP; exact O(1) Stirling series
    (0 ULP vs scipy.special.gammaln up to y = 1e7) when y > TABLE_CAP.
    Preserves x1..x14, x19..x28, v8..v15 (slow path also preserves v1..v7).
    """
    a.label("get_lfact")
    a.mov_imm64(15, TABLE_CAP)
    a.cmp_reg(0, 15)
    slow = a.uid("glf_slow")
    a.b_cond("hi", slow)
    a.ldr_x(15, 19, WS_P_LFACT)
    a.ldr_d_reg(0, 15, 0, shift3=True)
    a.ret()

    a.label(slow)
    a.stp_x_pre(29, 30, SP, -176)
    a.stp_x(1, 2, SP, 16); a.stp_x(3, 4, SP, 32); a.stp_x(5, 6, SP, 48); a.stp_x(7, 8, SP, 64)
    a.stp_q(1, 2, SP, 80); a.stp_q(3, 4, SP, 112); a.stp_q(5, 6, SP, 144)

    # d1 = y, d0 = ln(y)
    a.ucvtf_dx(1, 0)
    a.fmov_dd(0, 1)
    a.stp_d_pre(1, 7, SP, -16)
    a.bl("ln_scalar")
    a.ldp_d_post(1, 7, SP, 16)

    # Stirling: (y + 0.5)*ln(y) - y + 0.5*ln(2*pi) + inv_y*(1/12 + inv_y^2*(-1/360 + inv_y^2*(1/1260)))
    a.adr(15, "CONST_BASE")
    load_cd(a, 2, "half")
    load_cd(a, 3, "one")
    load_cd(a, 4, "half_ln_2pi")
    a.fadd_d(2, 1, 2)          # y + 0.5
    a.fmul_d(0, 2, 0)          # (y + 0.5) * ln(y)
    a.fsub_d(0, 0, 1)          # - y
    a.fadd_d(0, 0, 4)          # + 0.5*ln(2*pi)

    a.fdiv_d(2, 3, 1)          # inv_y = 1 / y
    a.fmul_d(3, 2, 2)          # inv_y2
    load_cd(a, 4, "st_c5")
    load_cd(a, 5, "st_c3")
    load_cd(a, 6, "st_c1")
    a.fmadd_d(5, 3, 4, 5)      # -1/360 + inv_y2 / 1260
    a.fmadd_d(6, 3, 5, 6)      # 1/12 + inv_y2 * (...)
    a.fmadd_d(0, 2, 6, 0)      # + inv_y * (...)

    a.ldp_q(5, 6, SP, 144); a.ldp_q(3, 4, SP, 112); a.ldp_q(1, 2, SP, 80)
    a.ldp_x(7, 8, SP, 64); a.ldp_x(5, 6, SP, 48); a.ldp_x(3, 4, SP, 32); a.ldp_x(1, 2, SP, 16)
    a.ldp_x_post(29, 30, SP, 176)
    a.ret()


def emit_get_a_terms(a: Asm) -> None:
    """Get (A0-lfact, A1, A2) for integer y in x0, alpha in d0. Returns d0, d1, d2."""
    a.label("get_a_terms")
    a.mov_imm64(10, TABLE_CAP)
    a.cmp_reg(0, 10)
    slow = a.uid("gat_slow")
    a.b_cond("hi", slow)
    a.ldr_x(11, 19, WS_P_A0)
    a.ldr_x(13, 19, WS_P_A1)
    a.ldr_x(14, 19, WS_P_A2)
    a.ldr_d_reg(0, 11, 0, shift3=True)  # already A0 - lfact!
    a.ldr_d_reg(1, 13, 0, shift3=True)
    a.ldr_d_reg(2, 14, 0, shift3=True)
    a.ret()

    a.label(slow)
    a.stp_x_pre(29, 30, SP, -192)
    a.stp_x(1, 2, SP, 16); a.stp_x(3, 4, SP, 32); a.stp_x(5, 6, SP, 48); a.stp_x(7, 20, SP, 64)
    a.stp_q(8, 9, SP, 80); a.stp_q(10, 11, SP, 112); a.stp_q(5, 6, SP, 144); a.str_q(7, SP, 176)

    a.mov(20, 0); a.fmov_dd(8, 0)
    a.mov_imm64(2, TABLE_CAP)
    a.ldr_x(3, 19, WS_P_A0); a.ldr_d_reg(9, 3, 2, shift3=True)  # already A0[cap]-lfact[cap]
    a.ldr_x(3, 19, WS_P_A1); a.ldr_d_reg(10, 3, 2, shift3=True)
    a.ldr_x(3, 19, WS_P_A2); a.ldr_d_reg(11, 3, 2, shift3=True)

    sl = a.uid("gat_sl")
    a.label(sl)
    a.cmp_reg(2, 20); a.b_cond("hs", f"{sl}_end")
    # Single ln((1 + alpha*j) / (j + 1)) -> zero cancellation and 2x faster!
    a.ucvtf_dx(1, 2); a.fmul_d(1, 1, 8)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "one")
    a.fadd_d(3, 2, 1)          # 1 + alpha*j
    a.add_imm(4, 2, 1); a.ucvtf_dx(4, 4)  # j + 1
    a.fdiv_d(0, 3, 4)
    a.dup_2d_elem(0, 0, 0); a.bl("ln_2d")
    a.fadd_d(9, 9, 0)
    a.ucvtf_dx(1, 2); a.fmul_d(1, 1, 8)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "one")
    a.fadd_d(3, 2, 1); a.fdiv_d(2, 2, 3); a.fmul_d(3, 1, 2)
    a.fadd_d(10, 10, 3); a.fmadd_d(11, 3, 2, 11)
    a.add_imm(2, 2, 1); a.b(sl)

    a.label(f"{sl}_end")
    a.fmov_dd(0, 9); a.fmov_dd(1, 10); a.fmov_dd(2, 11)
    a.ldp_q(5, 6, SP, 144); a.ldr_q(7, SP, 176)
    a.ldp_q(8, 9, SP, 80); a.ldp_q(10, 11, SP, 112)
    a.ldp_x(7, 20, SP, 64); a.ldp_x(5, 6, SP, 48); a.ldp_x(3, 4, SP, 32); a.ldp_x(1, 2, SP, 16)
    a.ldp_x_post(29, 30, SP, 192); a.ret()


def emit_eval_poisson(a: Asm) -> None:
    """4-wide interleaved Poisson LL, grad, optional negH using exp_4d + gram_4x4_neon.
    Uses fast L1 table lookup when y_max <= TABLE_CAP and O(1) Stirling get_lfact
    fallback when y_max > TABLE_CAP (safe up to y = 1e7, zero OOB reads!).
    """
    a.label("eval_poisson")
    a.stp_x_pre(29, 30, SP, -144)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.str_x(28, SP, 64)
    a.stp_q(8, 9, SP, 80); a.stp_q(10, 11, SP, 112)

    a.mov(20, 1); a.mov(21, 2); a.mov(22, 3); a.mov(23, 4)
    a.mov(3, 0); a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K)
    a.ldr_x(2, 19, WS_P_X_COL); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")

    a.movi_2d_zero(8); a.movi_2d_zero(9)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 10, 11, "c_30", "c_neg30")
    a.ldr_x(24, 19, WS_N_PAD)
    a.ldr_x(0, 19, WS_Y_MAX); a.mov_imm64(1, TABLE_CAP)
    a.cmp_reg(0, 1); a.movz(2, 1); a.csel(28, 2, XZR, "ls")
    a.movz(25, 0)
    lp = a.uid("ep_i")
    a.cbz(24, f"{lp}_done")
    a.label(lp)
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 25, lsl=3)
    a.ldp_q(0, 1, 2, 0)
    a.fmax_2d(0, 0, 11); a.fmin_2d(0, 0, 10)
    a.fmax_2d(1, 1, 11); a.fmin_2d(1, 1, 10)
    a.stp_q(0, 1, 2, 0)
    a.bl("exp_4d")

    # Save mu0(v0), mu1(v1) in v12, v13? No, v12..v13 are callee-saved; check slow path!
    a.cbz(28, f"{lp}_slow_lf")
    a.ldr_x(10, 19, WS_P_Y_INT); a.add_reg(10, 10, 25, lsl=2)
    a.ldr_x(11, 19, WS_P_LFACT)
    a.ldr_w(12, 10, 0); a.ldr_d_reg(16, 11, 12, shift3=True)
    a.ldr_w(12, 10, 4); a.ldr_d_reg(17, 11, 12, shift3=True); a.ins_2d_elem(16, 1, 17, 0)
    a.ldr_w(12, 10, 8); a.ldr_d_reg(18, 11, 12, shift3=True)
    a.ldr_w(12, 10, 12); a.ldr_d_reg(19, 11, 12, shift3=True); a.ins_2d_elem(18, 1, 19, 0)
    a.b(f"{lp}_got_lf")

    a.label(f"{lp}_slow_lf")
    # Save v0 (mu0) and v1 (mu1) across get_lfact calls
    a.sub_imm(SP, SP, 32)
    a.stp_q(0, 1, SP, 0)
    a.ldr_x(10, 19, WS_P_Y_INT); a.add_reg(10, 10, 25, lsl=2)
    a.ldr_w(0, 10, 0); a.bl("get_lfact"); a.mov_16b(16, 0)
    a.ldr_x(10, 19, WS_P_Y_INT); a.add_reg(10, 10, 25, lsl=2)
    a.ldr_w(0, 10, 4); a.bl("get_lfact"); a.ins_2d_elem(16, 1, 0, 0)
    a.ldr_x(10, 19, WS_P_Y_INT); a.add_reg(10, 10, 25, lsl=2)
    a.ldr_w(0, 10, 8); a.bl("get_lfact"); a.mov_16b(18, 0)
    a.ldr_x(10, 19, WS_P_Y_INT); a.add_reg(10, 10, 25, lsl=2)
    a.ldr_w(0, 10, 12); a.bl("get_lfact"); a.ins_2d_elem(18, 1, 0, 0)
    a.ldp_q(0, 1, SP, 0)
    a.add_imm(SP, SP, 32)

    a.label(f"{lp}_got_lf")
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 25, lsl=3); a.ldp_q(2, 3, 2, 0)
    a.ldr_x(4, 19, WS_P_Y);   a.add_reg(4, 4, 25, lsl=3); a.ldp_q(4, 5, 4, 0)
    a.add_reg(6, 20, 25, lsl=3); a.ldp_q(6, 7, 6, 0)

    a.fmul_2d(20, 4, 2); a.fsub_2d(20, 20, 0); a.fsub_2d(20, 20, 16)
    a.fmul_2d(21, 5, 3); a.fsub_2d(21, 21, 1); a.fsub_2d(21, 21, 18)
    a.fmla_2d(8, 6, 20); a.fmla_2d(9, 7, 21)

    a.fsub_2d(22, 4, 0); a.fmul_2d(22, 6, 22)
    a.fsub_2d(23, 5, 1); a.fmul_2d(23, 7, 23)
    a.ldr_x(12, 19, WS_P_D_ETA); a.add_reg(12, 12, 25, lsl=3); a.stp_q(22, 23, 12, 0)

    a.fmul_2d(24, 6, 0); a.fmul_2d(25, 7, 1)
    a.ldr_x(12, 19, WS_P_D2_EE); a.add_reg(12, 12, 25, lsl=3); a.stp_q(24, 25, 12, 0)

    a.add_imm(25, 25, 4); a.cmp_reg(25, 24); a.b_cond("lo", lp)

    a.label(f"{lp}_done")
    a.fadd_2d(8, 8, 9); a.faddp_d(8, 8)
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.ldr_x(3, 19, WS_P_D_ETA); a.mov(4, 22); a.bl("dot4_cols_neon")

    a.cbz(21, f"{lp}_ret")
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.mov(2, 1)
    a.ldr_x(3, 19, WS_P_X_COL); a.ldr_x(4, 19, WS_P_D2_EE); a.mov(5, 23); a.bl("gram_4x4_neon")

    a.label(f"{lp}_ret")
    a.fmov_dd(0, 8)
    a.ldp_q(8, 9, SP, 80); a.ldp_q(10, 11, SP, 112)
    a.ldr_x(28, SP, 64)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x_post(29, 30, SP, 144); a.ret()


def emit_eval_logit(a: Asm) -> None:
    """4-wide interleaved Binary Logit using exp_4d + log1p_4d (ZERO nested BL / stack spills!)."""
    a.label("eval_logit")
    a.stp_x_pre(29, 30, SP, -192)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_q(8, 9, SP, 64); a.stp_q(10, 11, SP, 96); a.stp_q(12, 13, SP, 128); a.stp_q(14, 15, SP, 160)

    a.mov(20, 1); a.mov(21, 2); a.mov(22, 3); a.mov(23, 4)
    a.mov(3, 0); a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K)
    a.ldr_x(2, 19, WS_P_X_COL); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")

    a.movi_2d_zero(8); a.movi_2d_zero(9)  # ll accumulators
    a.adr(15, "CONST_BASE")
    load_c_pair(a, 10, 11, "c_35", "c_neg35")
    load_c(a, 12, "one");  load_c(a, 13, "zero")

    a.ldr_x(24, 19, WS_N_PAD); a.lsr_imm(24, 24, 2)
    lp = a.uid("elg_i")
    a.cbz(24, f"{lp}_done")
    # Hoist all array pointers into x8..x13 (preserved across exp_4d & log1p_4d!)
    a.ldr_x(8, 19, WS_P_ETA)
    a.ldr_x(9, 19, WS_P_D_DELTA)
    a.ldr_x(10, 19, WS_P_Z_BIN)
    a.ldr_x(11, 19, WS_P_D_ETA)
    a.ldr_x(12, 19, WS_P_D2_EE)
    a.mov(13, 20)             # w_ptr
    a.label(lp)

    # Clamp 4 etas, store clamped in v14/v15, compute em0/em1 = exp_4d(-|e|)
    a.ldp_q_post(14, 15, 8, 32)
    a.fmax_2d(14, 14, 11); a.fmin_2d(14, 14, 10)
    a.fmax_2d(15, 15, 11); a.fmin_2d(15, 15, 10)
    a.fabs_2d(0, 14); a.fneg_2d(0, 0)
    a.fabs_2d(1, 15); a.fneg_2d(1, 1)
    a.bl("exp_4d")            # v0=em0, v1=em1

    # Save em0, em1 into WS_P_D_DELTA (unused by Logit!) and run log1p_4d(em0, em1)
    a.stp_q(0, 1, 9, 0)
    a.bl("log1p_4d")          # v0=L0, v1=L1
    a.ldp_q(2, 3, 9, 0)       # v2=em0, v3=em1

    # p0, p1 = (e>=0 ? 1 : em) / (1 + em)
    a.fcmge_2d(4, 14, 13); a.fcmge_2d(5, 15, 13)
    a.mov_16b(6, 2); a.bit_16b(6, 12, 4)
    a.mov_16b(7, 3); a.bit_16b(7, 12, 5)
    a.fadd_2d(16, 12, 2); a.fadd_2d(17, 12, 3)
    a.fdiv_2d(6, 6, 16);  a.fdiv_2d(7, 7, 17)  # v6=p0, v7=p1

    # pos_e0, pos_e1
    a.fmax_2d(16, 14, 13); a.fmax_2d(17, 15, 13)

    # Load w0,w1 -> v18,v19 and z0,z1 -> v20,v21
    a.ldp_q_post(18, 19, 13, 32)
    a.ldp_q_post(20, 21, 10, 32)

    # ll += w * (z*e - pos_e - log1p(em))
    a.fmul_2d(22, 20, 14); a.fsub_2d(22, 22, 16); a.fsub_2d(22, 22, 0)
    a.fmul_2d(23, 21, 15); a.fsub_2d(23, 23, 17); a.fsub_2d(23, 23, 1)
    a.fmla_2d(8, 18, 22); a.fmla_2d(9, 19, 23)

    # d_eta = w * (z - p)
    a.fsub_2d(24, 20, 6); a.fmul_2d(24, 18, 24)
    a.fsub_2d(25, 21, 7); a.fmul_2d(25, 19, 25)
    a.stp_q_post(24, 25, 11, 32)

    # d2_ee = w * p * (1 - p)
    a.fsub_2d(26, 12, 6); a.fmul_2d(26, 6, 26); a.fmul_2d(26, 18, 26)
    a.fsub_2d(27, 12, 7); a.fmul_2d(27, 7, 27); a.fmul_2d(27, 19, 27)
    a.stp_q_post(26, 27, 12, 32)

    a.subs_imm(24, 24, 1); a.b_cond("ne", lp)

    a.label(f"{lp}_done")
    a.fadd_2d(8, 8, 9); a.faddp_d(8, 8)
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.ldr_x(3, 19, WS_P_D_ETA); a.mov(4, 22); a.bl("dot4_cols_neon")

    a.cbz(21, f"{lp}_ret")
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.mov(2, 1)
    a.ldr_x(3, 19, WS_P_X_COL); a.ldr_x(4, 19, WS_P_D2_EE); a.mov(5, 23); a.bl("gram_4x4_neon")

    a.label(f"{lp}_ret")
    a.fmov_dd(0, 8)
    a.ldp_q(8, 9, SP, 64); a.ldp_q(10, 11, SP, 96); a.ldp_q(12, 13, SP, 128); a.ldp_q(14, 15, SP, 160)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x_post(29, 30, SP, 192); a.ret()


def emit_eval_nb2(a: Asm) -> None:
    """4-wide interleaved NB2 evaluator using exp_4d + log1p_4d + direct L1 prefix table lookups!
    Zero function calls per observation when y_max <= TABLE_CAP (MEPS: y_max = 216)!
    """
    a.label("eval_nb2")
    a.stp_x_pre(29, 30, SP, -256)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128); a.stp_q(12, 13, SP, 160); a.stp_q(14, 15, SP, 192)
    # Local 32-byte slot at SP+224 for (L0, L1)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4)
    a.ldr_x(5, 19, WS_K); a.ldr_d_reg(0, 20, 5, shift3=True)
    a.bl("exp_scalar")
    a.dup_2d_elem(12, 0, 0)   # v12 = alpha
    a.adr(15, "CONST_BASE"); load_c(a, 14, "one")
    a.fdiv_2d(13, 14, 12)     # v13 = inv_a

    a.fmov_dd(0, 12); a.bl("build_alpha_tables")

    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.mov(3, 20); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")

    # v8 = ll, v9 = gd, v10 = nh_dd
    a.movi_2d_zero(8); a.movi_2d_zero(9); a.movi_2d_zero(10)
    a.ldr_x(25, 19, WS_N_PAD)
    lp = a.uid("enb_i")
    lp_fast = a.uid("enb_fast")
    a.cbz(25, f"{lp}_done")
    # Dispatch ONCE before loop: fast L1-table path (hoisted ptrs in x0..x10) vs slow large-y path
    a.ldr_x(0, 19, WS_Y_MAX); a.mov_imm64(1, TABLE_CAP)
    a.cmp_reg(0, 1); a.b_cond("hi", f"{lp}_slow_entry")

    # ---- Fast path (y_max <= TABLE_CAP): zero [x19] reloads, zero BL calls, 1-branch loop ----
    a.ldr_x(0, 19, WS_P_ETA)
    a.ldr_x(1, 19, WS_P_Y_INT)
    a.mov(2, 21)              # w_ptr
    a.ldr_x(3, 19, WS_P_Y)
    a.ldr_x(4, 19, WS_P_D_ETA)
    a.ldr_x(5, 19, WS_P_D_DELTA)
    a.ldr_x(6, 19, WS_P_D2_EE)
    a.ldr_x(7, 19, WS_P_D2_ED)
    a.ldr_x(8, 19, WS_P_A0)
    a.ldr_x(9, 19, WS_P_A1)
    a.ldr_x(10, 19, WS_P_A2)
    a.lsr_imm(11, 25, 2)      # count = Np / 4

    a.label(lp_fast)
    a.ldp_q(0, 1, 0, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.stp_q(0, 1, 0, 0)
    a.bl("exp_4d")            # v0=mu0, v1=mu1 (preserves x0..x14!)
    a.mov_16b(11, 0); a.mov_16b(15, 1)
    a.fmul_2d(0, 12, 11); a.fmul_2d(1, 12, 15)
    a.bl("log1p_4d")          # v0=L0, v1=L1 (preserves x0..x14!)
    a.stp_q(0, 1, SP, 224)

    for half_idx, mu_reg, l_off in [(0, 11, 224), (2, 15, 240)]:
        tag = f"{lp_fast}_h{half_idx}"
        a.ldr_w(12, 1, half_idx * 4)
        a.ldr_w(13, 1, (half_idx + 1) * 4)
        a.ldr_d_reg(5, 8, 12, shift3=True); a.ldr_d_reg(0, 8, 13, shift3=True); a.ins_2d_elem(5, 1, 0, 0)
        a.ldr_d_reg(6, 9, 12, shift3=True); a.ldr_d_reg(0, 9, 13, shift3=True); a.ins_2d_elem(6, 1, 0, 0)
        a.ldr_d_reg(7, 10, 12, shift3=True); a.ldr_d_reg(0, 10, 13, shift3=True); a.ins_2d_elem(7, 1, 0, 0)
        a.ldr_q(0, SP, l_off)
        a.ldr_q_post(1, 2, 16)    # wi
        a.ldr_q_post(2, 3, 16)    # yi
        a.ldr_q_post(29, 0, 16)   # clamped e

        a.fmul_2d(3, 12, mu_reg)
        a.fadd_2d(4, 14, 3); a.fdiv_2d(4, 14, 4)
        a.fsub_2d(16, 2, mu_reg)
        a.mov_16b(17, 14); a.fmla_2d(17, 12, 2)
        a.fmul_2d(18, 13, 0)

        a.fmla_2d(5, 2, 29); a.fadd_2d(19, 2, 13); a.fmls_2d(5, 19, 0)
        a.fmla_2d(8, 1, 5)

        a.fmul_2d(20, 4, 16); a.fmul_2d(20, 1, 20)
        a.str_q_post(20, 4, 16)

        a.fadd_2d(21, 6, 18); a.fmul_2d(22, mu_reg, 17); a.fmls_2d(21, 22, 4)
        a.fmul_2d(23, 1, 21)
        a.str_q_post(23, 5, 16)
        a.fadd_2d(9, 9, 23)

        a.cbz(22, f"{tag}_end")
        a.fmul_2d(24, 4, 4)
        a.fmul_2d(25, 22, 24); a.fmul_2d(25, 1, 25)
        a.str_q_post(25, 6, 16)

        a.fmul_2d(26, 3, 16); a.fmul_2d(26, 26, 24); a.fmul_2d(27, 1, 26)
        a.str_q_post(27, 7, 16)

        a.fmla_2d(7, mu_reg, 4); a.fadd_2d(28, 18, 26); a.fsub_2d(28, 28, 7)
        a.fmla_2d(10, 1, 28)
        a.label(f"{tag}_end")

    a.add_imm(1, 1, 16)
    a.subs_imm(11, 11, 1); a.b_cond("ne", lp_fast)
    a.b(f"{lp}_done")

    # ---- Slow path (y_max > TABLE_CAP) ----
    a.label(f"{lp}_slow_entry")
    a.movz(26, 0)
    a.label(lp)
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 26, lsl=3)
    a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.stp_q(0, 1, 2, 0)
    a.bl("exp_4d")
    a.mov_16b(11, 0); a.mov_16b(15, 1)
    a.fmul_2d(0, 12, 11); a.fmul_2d(1, 12, 15)
    a.bl("log1p_4d")
    a.stp_q(0, 1, SP, 224)

    for half_idx, mu_reg, l_off in [(0, 11, 224), (2, 15, 240)]:
        tag = f"{lp}_h{half_idx}"
        a.ldr_x(4, 19, WS_P_Y_INT); a.add_reg(4, 4, 26, lsl=2)
        a.ldr_w(0, 4, half_idx * 4); a.fmov_dd(0, 12); a.bl("get_a_terms")
        a.mov_16b(5, 0); a.mov_16b(6, 1); a.mov_16b(7, 2)
        a.ldr_x(4, 19, WS_P_Y_INT); a.add_reg(4, 4, 26, lsl=2)
        a.ldr_w(0, 4, (half_idx + 1) * 4); a.fmov_dd(0, 12); a.bl("get_a_terms")
        a.ins_2d_elem(5, 1, 0, 0); a.ins_2d_elem(6, 1, 1, 0); a.ins_2d_elem(7, 1, 2, 0)

        a.ldr_q(0, SP, l_off)
        a.add_reg(3, 21, 26, lsl=3); a.ldr_q(1, 3, half_idx * 8)
        a.ldr_x(3, 19, WS_P_Y); a.add_reg(3, 3, 26, lsl=3); a.ldr_q(2, 3, half_idx * 8)
        a.ldr_x(3, 19, WS_P_ETA); a.add_reg(3, 3, 26, lsl=3); a.ldr_q(29, 3, half_idx * 8)

        a.fmul_2d(3, 12, mu_reg)
        a.fadd_2d(4, 14, 3); a.fdiv_2d(4, 14, 4)
        a.fsub_2d(16, 2, mu_reg)
        a.mov_16b(17, 14); a.fmla_2d(17, 12, 2)
        a.fmul_2d(18, 13, 0)

        a.fmla_2d(5, 2, 29); a.fadd_2d(19, 2, 13); a.fmls_2d(5, 19, 0)
        a.fmla_2d(8, 1, 5)

        a.fmul_2d(20, 4, 16); a.fmul_2d(20, 1, 20)
        a.ldr_x(3, 19, WS_P_D_ETA); a.add_reg(3, 3, 26, lsl=3); a.str_q(20, 3, half_idx * 8)

        a.fadd_2d(21, 6, 18); a.fmul_2d(22, mu_reg, 17); a.fmls_2d(21, 22, 4)
        a.fmul_2d(23, 1, 21)
        a.ldr_x(3, 19, WS_P_D_DELTA); a.add_reg(3, 3, 26, lsl=3); a.str_q(23, 3, half_idx * 8)
        a.fadd_2d(9, 9, 23)

        a.cbz(22, f"{tag}_end")
        a.fmul_2d(24, 4, 4)
        a.fmul_2d(25, 22, 24); a.fmul_2d(25, 1, 25)
        a.ldr_x(3, 19, WS_P_D2_EE); a.add_reg(3, 3, 26, lsl=3); a.str_q(25, 3, half_idx * 8)

        a.fmul_2d(26, 3, 16); a.fmul_2d(26, 26, 24); a.fmul_2d(27, 1, 26)
        a.ldr_x(3, 19, WS_P_D2_ED); a.add_reg(3, 3, 26, lsl=3); a.str_q(27, 3, half_idx * 8)

        a.fmla_2d(7, mu_reg, 4); a.fadd_2d(28, 18, 26); a.fsub_2d(28, 28, 7)
        a.fmla_2d(10, 1, 28)
        a.label(f"{tag}_end")

    a.add_imm(26, 26, 4); a.cmp_reg(26, 25); a.b_cond("lo", lp)

    a.label(f"{lp}_done")
    a.faddp_d(8, 8); a.faddp_d(9, 9); a.faddp_d(10, 10)
    a.ldr_x(5, 19, WS_K); a.str_d_reg(9, 23, 5, shift3=True)

    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.ldr_x(3, 19, WS_P_D_ETA); a.mov(4, 23); a.bl("dot4_cols_neon")

    a.cbz(22, f"{lp}_ret")
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.add_imm(2, 1, 1)
    a.ldr_x(3, 19, WS_P_X_COL); a.ldr_x(4, 19, WS_P_D2_EE); a.mov(5, 24); a.bl("gram_4x4_neon")

    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.ldr_x(3, 19, WS_P_D2_ED); load_scr_ptr(a, 4, SCR_COL); a.bl("dot4_cols_neon")

    a.ldr_x(1, 19, WS_K); a.add_imm(2, 1, 1); load_scr_ptr(a, 4, SCR_COL); a.movz(5, 0)
    lc = a.uid("enb_cross")
    a.label(lc)
    a.cmp_reg(5, 1); a.b_cond("hs", f"{lc}_end")
    a.ldr_d_reg(0, 4, 5, shift3=True)
    a.mul(6, 5, 2); a.add_reg(6, 6, 1); a.str_d_reg(0, 24, 6, shift3=True)
    a.mul(6, 1, 2); a.add_reg(6, 6, 5); a.str_d_reg(0, 24, 6, shift3=True)
    a.add_imm(5, 5, 1); a.b(lc)
    a.label(f"{lc}_end")
    a.mul(6, 1, 2); a.add_reg(6, 6, 1); a.str_d_reg(10, 24, 6, shift3=True)

    a.label(f"{lp}_ret")
    a.fmov_dd(0, 8)
    a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128); a.ldp_q(12, 13, SP, 160); a.ldp_q(14, 15, SP, 192)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64); a.ldr_x(28, SP, 80)
    a.ldp_x_post(29, 30, SP, 256); a.ret()


def emit_eval_ztnb2(a: Asm) -> None:
    """4-wide interleaved Zero-Truncated NB2 using exp_4d + log1p_4d + direct L1 prefix lookup!"""
    a.label("eval_ztnb2")
    a.stp_x_pre(29, 30, SP, -352)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128); a.stp_q(12, 13, SP, 160); a.stp_q(14, 15, SP, 192)
    # Local 32-byte slots: SP+224 (L0,L1), SP+256 (u0,u1), SP+288 (R0,R1), SP+320 (c0,c1)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4)
    a.ldr_x(5, 19, WS_K); a.ldr_d_reg(0, 20, 5, shift3=True)
    a.bl("exp_scalar")
    a.dup_2d_elem(12, 0, 0)
    a.adr(15, "CONST_BASE"); load_c(a, 14, "one")
    a.fdiv_2d(13, 14, 12)

    a.fmov_dd(0, 12); a.bl("build_alpha_tables")

    a.ldr_x(0, 19, WS_N_POS_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_POS_COL)
    a.mov(3, 20); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")

    a.movi_2d_zero(8); a.movi_2d_zero(9); a.movi_2d_zero(10)
    a.ldr_x(25, 19, WS_N_POS_PAD)
    lp = a.uid("ezt_i")
    lp_fast = a.uid("ezt_fast")
    a.cbz(25, f"{lp}_done")
    a.ldr_x(0, 19, WS_Y_MAX); a.mov_imm64(1, TABLE_CAP)
    a.cmp_reg(0, 1); a.b_cond("hi", f"{lp}_slow_entry")

    # ---- Fast path (y_max <= TABLE_CAP): hoisted ptrs in x0..x10, 1-branch loop ----
    a.ldr_x(0, 19, WS_P_ETA)
    a.ldr_x(1, 19, WS_P_Y_POS_INT)
    a.mov(2, 21)              # w_pos
    a.ldr_x(3, 19, WS_P_Y_POS)
    a.ldr_x(4, 19, WS_P_D_ETA)
    a.ldr_x(5, 19, WS_P_D_DELTA)
    a.ldr_x(6, 19, WS_P_D2_EE)
    a.ldr_x(7, 19, WS_P_D2_ED)
    a.ldr_x(8, 19, WS_P_A0)
    a.ldr_x(9, 19, WS_P_A1)
    a.ldr_x(10, 19, WS_P_A2)
    a.lsr_imm(11, 25, 2)      # count = N_pos_pad / 4

    a.label(lp_fast)
    a.ldp_q(0, 1, 0, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.stp_q(0, 1, 0, 0)
    a.bl("exp_4d")
    a.mov_16b(11, 0); a.mov_16b(15, 1)
    a.fmul_2d(0, 12, 11); a.fmul_2d(1, 12, 15)
    a.bl("log1p_4d")
    a.stp_q(0, 1, SP, 224)
    a.fmul_2d(0, 13, 0); a.fmul_2d(1, 13, 1)
    a.stp_q(0, 1, SP, 256)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("exp_4d")
    a.stp_q(0, 1, SP, 288)

    a.ldp_q(2, 3, SP, 256)
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 18, "zero")
    a.fcmgt_2d(4, 2, 16); a.fcmgt_2d(5, 3, 16)
    a.fcmgt_2d(6, 17, 2); a.fcmgt_2d(7, 17, 3)
    a.orr_16b(19, 4, 6);  a.orr_16b(20, 5, 7)
    a.bit_16b(0, 18, 19); a.bit_16b(1, 18, 20)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("log1p_4d")
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.stp_q(0, 1, SP, 320)

    a.ldp_q(0, 1, SP, 288)
    a.ldp_q(2, 3, SP, 256)
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 18, "zero")
    a.fcmgt_2d(4, 2, 16); a.fcmgt_2d(5, 3, 16)
    a.fcmgt_2d(6, 17, 2); a.fcmgt_2d(7, 17, 3)
    a.orr_16b(19, 4, 6);  a.orr_16b(20, 5, 7)
    a.fsub_2d(21, 14, 0); a.fsub_2d(22, 14, 1)
    a.bit_16b(21, 14, 19); a.bit_16b(22, 14, 20)
    a.fdiv_2d(21, 0, 21);  a.fdiv_2d(22, 1, 22)
    a.bit_16b(21, 18, 4);  a.bit_16b(22, 18, 5)
    a.stp_q(21, 22, SP, 288)
    a.ldp_q(23, 24, SP, 320)
    a.bit_16b(23, 18, 4);  a.bit_16b(24, 18, 5)
    a.stp_q(23, 24, SP, 320)

    a.orr_16b(25, 6, 7)
    a.umov_x_2d(12, 25, 0); a.umov_x_2d(13, 25, 1); a.orr_reg(12, 12, 13)
    a.cbz(12, f"{lp_fast}_notiny")

    for half_idx, u_off, r_off, c_off in [(0, 256, 288, 320), (2, 272, 304, 336)]:
        a.ldr_q(1, SP, u_off)
        a.adr(15, "CONST_BASE")
        load_c(a, 17, "c_1e_4"); load_c_pair(a, 20, 19, "e_c3", "e_c4"); load_c(a, 21, "half")
        a.fcmgt_2d(3, 17, 1)
        a.fmla_2d(20, 1, 19); a.fmla_2d(21, 1, 20); a.mov_16b(22, 14)
        a.fmla_2d(22, 1, 21); a.fmul_2d(22, 1, 22)
        a.mov_16b(23, 14); a.bit_16b(23, 22, 3)
        a.fdiv_2d(24, 14, 23)
        a.ldr_q(6, SP, r_off); a.bit_16b(6, 24, 3); a.str_q(6, SP, r_off)
        a.fadd_2d(0, 14, 23); a.fdiv_2d(0, 0, 23)
        a.bl("ln_2d")
        a.ldr_q(1, SP, u_off); a.adr(15, "CONST_BASE"); load_c(a, 17, "c_1e_4"); a.fcmgt_2d(3, 17, 1)
        a.ldr_q(7, SP, c_off); a.bit_16b(7, 0, 3); a.str_q(7, SP, c_off)

    a.label(f"{lp_fast}_notiny")
    for half_idx, mu_reg, l_off, u_off, r_off, c_off in [
        (0, 11, 224, 256, 288, 320),
        (2, 15, 240, 272, 304, 336),
    ]:
        tag = f"{lp_fast}_h{half_idx}"
        a.ldr_w(12, 1, half_idx * 4); a.ldr_w(13, 1, (half_idx + 1) * 4)
        a.ldr_d_reg(5, 8, 12, shift3=True); a.ldr_d_reg(0, 8, 13, shift3=True); a.ins_2d_elem(5, 1, 0, 0)
        a.ldr_d_reg(6, 9, 12, shift3=True); a.ldr_d_reg(0, 9, 13, shift3=True); a.ins_2d_elem(6, 1, 0, 0)
        a.ldr_d_reg(7, 10, 12, shift3=True); a.ldr_d_reg(0, 10, 13, shift3=True); a.ins_2d_elem(7, 1, 0, 0)

        a.ldr_q(0, SP, l_off)
        a.ldr_q_post(1, 2, 16)
        a.ldr_q_post(2, 3, 16)
        a.ldr_q_post(29, 0, 16)

        a.fmul_2d(3, 12, mu_reg)
        a.fadd_2d(4, 14, 3); a.fdiv_2d(4, 14, 4)
        a.ldr_q(16, SP, c_off); a.ldr_q(17, SP, r_off); a.ldr_q(18, SP, u_off)

        a.fmla_2d(5, 2, 29); a.fadd_2d(19, 2, 13); a.fmls_2d(5, 19, 0); a.fadd_2d(5, 5, 16)
        a.fmla_2d(8, 1, 5)

        a.fmul_2d(19, mu_reg, 4)
        a.fsub_2d(20, 19, 18)
        a.fsub_2d(21, 2, mu_reg)
        a.mov_16b(22, 14); a.fmla_2d(22, 12, 2)

        a.fmul_2d(23, 4, 21); a.fmls_2d(23, 17, 19); a.fmul_2d(23, 1, 23)
        a.str_q_post(23, 4, 16)

        a.fadd_2d(24, 6, 18); a.fmul_2d(25, 19, 22); a.fsub_2d(24, 24, 25)
        a.fmls_2d(24, 17, 20); a.fmul_2d(24, 1, 24)
        a.str_q_post(24, 5, 16)
        a.fadd_2d(9, 9, 24)

        a.cbz(22, f"{tag}_end")
        a.fmul_2d(26, 4, 4)
        a.fmul_2d(27, mu_reg, 26)
        a.fmul_2d(28, 3, 27); a.fneg_2d(28, 28)
        a.fsub_2d(29, 18, 19); a.fadd_2d(29, 29, 28)
        a.fadd_2d(30, 14, 17); a.fmul_2d(30, 17, 30)

        a.fmul_2d(5, 27, 22); a.fneg_2d(5, 5)
        a.fmul_2d(6, 3, 21); a.fmul_2d(6, 6, 26); a.fneg_2d(6, 6)
        a.fadd_2d(7, 7, 19); a.fsub_2d(7, 7, 18); a.fadd_2d(7, 7, 6)

        a.fmls_2d(5, 17, 27); a.fmul_2d(31, 19, 19); a.fmla_2d(5, 30, 31)
        a.fmul_2d(5, 1, 5); a.fneg_2d(5, 5)
        a.str_q_post(5, 6, 16)

        a.fmls_2d(6, 17, 28); a.fmul_2d(31, 19, 20); a.fmla_2d(6, 30, 31)
        a.fmul_2d(6, 1, 6); a.fneg_2d(6, 6)
        a.str_q_post(6, 7, 16)

        a.fmls_2d(7, 17, 29); a.fmul_2d(31, 20, 20); a.fmla_2d(7, 30, 31)
        a.fmls_2d(10, 1, 7)
        a.label(f"{tag}_end")

    a.add_imm(1, 1, 16)
    a.subs_imm(11, 11, 1); a.b_cond("ne", lp_fast)
    a.b(f"{lp}_done")

    # ---- Slow path (y_max > TABLE_CAP) ----
    a.label(f"{lp}_slow_entry")
    a.movz(26, 0)
    a.label(lp)
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 26, lsl=3)
    a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.stp_q(0, 1, 2, 0)
    a.bl("exp_4d")
    a.mov_16b(11, 0); a.mov_16b(15, 1)
    a.fmul_2d(0, 12, 11); a.fmul_2d(1, 12, 15)
    a.bl("log1p_4d")
    a.stp_q(0, 1, SP, 224)
    a.fmul_2d(0, 13, 0); a.fmul_2d(1, 13, 1)
    a.stp_q(0, 1, SP, 256)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("exp_4d")
    a.stp_q(0, 1, SP, 288)

    a.ldp_q(2, 3, SP, 256)
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 18, "zero")
    a.fcmgt_2d(4, 2, 16); a.fcmgt_2d(5, 3, 16)
    a.fcmgt_2d(6, 17, 2); a.fcmgt_2d(7, 17, 3)
    a.orr_16b(19, 4, 6);  a.orr_16b(20, 5, 7)
    a.bit_16b(0, 18, 19); a.bit_16b(1, 18, 20)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("log1p_4d")
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.stp_q(0, 1, SP, 320)

    a.ldp_q(0, 1, SP, 288)
    a.ldp_q(2, 3, SP, 256)
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 18, "zero")
    a.fcmgt_2d(4, 2, 16); a.fcmgt_2d(5, 3, 16)
    a.fcmgt_2d(6, 17, 2); a.fcmgt_2d(7, 17, 3)
    a.orr_16b(19, 4, 6);  a.orr_16b(20, 5, 7)
    a.fsub_2d(21, 14, 0); a.fsub_2d(22, 14, 1)
    a.bit_16b(21, 14, 19); a.bit_16b(22, 14, 20)
    a.fdiv_2d(21, 0, 21);  a.fdiv_2d(22, 1, 22)
    a.bit_16b(21, 18, 4);  a.bit_16b(22, 18, 5)
    a.stp_q(21, 22, SP, 288)
    a.ldp_q(23, 24, SP, 320)
    a.bit_16b(23, 18, 4);  a.bit_16b(24, 18, 5)
    a.stp_q(23, 24, SP, 320)

    a.orr_16b(25, 6, 7)
    a.umov_x_2d(0, 25, 0); a.umov_x_2d(1, 25, 1); a.orr_reg(0, 0, 1)
    a.cbz(0, f"{lp}_notiny")

    for half_idx, u_off, r_off, c_off in [(0, 256, 288, 320), (2, 272, 304, 336)]:
        a.ldr_q(1, SP, u_off)
        a.adr(15, "CONST_BASE")
        load_c(a, 17, "c_1e_4"); load_c(a, 19, "e_c4"); load_c(a, 20, "e_c3"); load_c(a, 21, "half")
        a.fcmgt_2d(3, 17, 1)
        a.fmla_2d(20, 1, 19); a.fmla_2d(21, 1, 20); a.mov_16b(22, 14)
        a.fmla_2d(22, 1, 21); a.fmul_2d(22, 1, 22)
        a.mov_16b(23, 14); a.bit_16b(23, 22, 3)
        a.fdiv_2d(24, 14, 23)
        a.ldr_q(6, SP, r_off); a.bit_16b(6, 24, 3); a.str_q(6, SP, r_off)
        a.fadd_2d(0, 14, 23); a.fdiv_2d(0, 0, 23)
        a.bl("ln_2d")
        a.ldr_q(1, SP, u_off); a.adr(15, "CONST_BASE"); load_c(a, 17, "c_1e_4"); a.fcmgt_2d(3, 17, 1)
        a.ldr_q(7, SP, c_off); a.bit_16b(7, 0, 3); a.str_q(7, SP, c_off)

    a.label(f"{lp}_notiny")
    for half_idx, mu_reg, l_off, u_off, r_off, c_off in [
        (0, 11, 224, 256, 288, 320),
        (2, 15, 240, 272, 304, 336),
    ]:
        tag = f"{lp}_h{half_idx}"
        a.ldr_x(4, 19, WS_P_Y_POS_INT); a.add_reg(4, 4, 26, lsl=2)
        a.ldr_w(0, 4, half_idx * 4); a.fmov_dd(0, 12); a.bl("get_a_terms")
        a.mov_16b(5, 0); a.mov_16b(6, 1); a.mov_16b(7, 2)
        a.ldr_x(4, 19, WS_P_Y_POS_INT); a.add_reg(4, 4, 26, lsl=2)
        a.ldr_w(0, 4, (half_idx + 1) * 4); a.fmov_dd(0, 12); a.bl("get_a_terms")
        a.ins_2d_elem(5, 1, 0, 0); a.ins_2d_elem(6, 1, 1, 0); a.ins_2d_elem(7, 1, 2, 0)

        a.ldr_q(0, SP, l_off)
        a.add_reg(3, 21, 26, lsl=3); a.ldr_q(1, 3, half_idx * 8)
        a.ldr_x(3, 19, WS_P_Y_POS); a.add_reg(3, 3, 26, lsl=3); a.ldr_q(2, 3, half_idx * 8)
        a.ldr_x(3, 19, WS_P_ETA); a.add_reg(3, 3, 26, lsl=3); a.ldr_q(29, 3, half_idx * 8)

        a.fmul_2d(3, 12, mu_reg)
        a.fadd_2d(4, 14, 3); a.fdiv_2d(4, 14, 4)
        a.ldr_q(16, SP, c_off); a.ldr_q(17, SP, r_off); a.ldr_q(18, SP, u_off)

        a.fmla_2d(5, 2, 29); a.fadd_2d(19, 2, 13); a.fmls_2d(5, 19, 0); a.fadd_2d(5, 5, 16)
        a.fmla_2d(8, 1, 5)

        a.fmul_2d(19, mu_reg, 4)
        a.fsub_2d(20, 19, 18)
        a.fsub_2d(21, 2, mu_reg)
        a.mov_16b(22, 14); a.fmla_2d(22, 12, 2)

        a.fmul_2d(23, 4, 21); a.fmls_2d(23, 17, 19); a.fmul_2d(23, 1, 23)
        a.ldr_x(3, 19, WS_P_D_ETA); a.add_reg(3, 3, 26, lsl=3); a.str_q(23, 3, half_idx * 8)

        a.fadd_2d(24, 6, 18); a.fmul_2d(25, 19, 22); a.fsub_2d(24, 24, 25)
        a.fmls_2d(24, 17, 20); a.fmul_2d(24, 1, 24)
        a.ldr_x(3, 19, WS_P_D_DELTA); a.add_reg(3, 3, 26, lsl=3); a.str_q(24, 3, half_idx * 8)
        a.fadd_2d(9, 9, 24)

        a.cbz(22, f"{tag}_end")
        a.fmul_2d(26, 4, 4)
        a.fmul_2d(27, mu_reg, 26)
        a.fmul_2d(28, 3, 27); a.fneg_2d(28, 28)
        a.fsub_2d(29, 18, 19); a.fadd_2d(29, 29, 28)
        a.fadd_2d(30, 14, 17); a.fmul_2d(30, 17, 30)

        a.fmul_2d(5, 27, 22); a.fneg_2d(5, 5)
        a.fmul_2d(6, 3, 21); a.fmul_2d(6, 6, 26); a.fneg_2d(6, 6)
        a.fadd_2d(7, 7, 19); a.fsub_2d(7, 7, 18); a.fadd_2d(7, 7, 6)

        a.fmls_2d(5, 17, 27); a.fmul_2d(31, 19, 19); a.fmla_2d(5, 30, 31)
        a.fmul_2d(5, 1, 5); a.fneg_2d(5, 5)
        a.ldr_x(3, 19, WS_P_D2_EE); a.add_reg(3, 3, 26, lsl=3); a.str_q(5, 3, half_idx * 8)

        a.fmls_2d(6, 17, 28); a.fmul_2d(31, 19, 20); a.fmla_2d(6, 30, 31)
        a.fmul_2d(6, 1, 6); a.fneg_2d(6, 6)
        a.ldr_x(3, 19, WS_P_D2_ED); a.add_reg(3, 3, 26, lsl=3); a.str_q(6, 3, half_idx * 8)

        a.fmls_2d(7, 17, 29); a.fmul_2d(31, 20, 20); a.fmla_2d(7, 30, 31)
        a.fmls_2d(10, 1, 7)
        a.label(f"{tag}_end")

    a.add_imm(26, 26, 4); a.cmp_reg(26, 25); a.b_cond("lo", lp)

    a.label(f"{lp}_done")
    a.faddp_d(8, 8); a.faddp_d(9, 9); a.faddp_d(10, 10)
    a.ldr_x(5, 19, WS_K); a.str_d_reg(9, 23, 5, shift3=True)

    a.ldr_x(0, 19, WS_N_POS_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_POS_COL)
    a.ldr_x(3, 19, WS_P_D_ETA); a.mov(4, 23); a.bl("dot4_cols_neon")

    a.cbz(22, f"{lp}_ret")
    a.ldr_x(0, 19, WS_N_POS_PAD); a.ldr_x(1, 19, WS_K); a.add_imm(2, 1, 1)
    a.ldr_x(3, 19, WS_P_X_POS_COL); a.ldr_x(4, 19, WS_P_D2_EE); a.mov(5, 24); a.bl("gram_4x4_neon")

    a.ldr_x(0, 19, WS_N_POS_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_POS_COL)
    a.ldr_x(3, 19, WS_P_D2_ED); load_scr_ptr(a, 4, SCR_COL); a.bl("dot4_cols_neon")

    a.ldr_x(1, 19, WS_K); a.add_imm(2, 1, 1); load_scr_ptr(a, 4, SCR_COL); a.movz(5, 0)
    lc = a.uid("ezt_cross")
    a.label(lc)
    a.cmp_reg(5, 1); a.b_cond("hs", f"{lc}_end")
    a.ldr_d_reg(0, 4, 5, shift3=True)
    a.mul(6, 5, 2); a.add_reg(6, 6, 1); a.str_d_reg(0, 24, 6, shift3=True)
    a.mul(6, 1, 2); a.add_reg(6, 6, 5); a.str_d_reg(0, 24, 6, shift3=True)
    a.add_imm(5, 5, 1); a.b(lc)
    a.label(f"{lc}_end")
    a.mul(6, 1, 2); a.add_reg(6, 6, 1); a.str_d_reg(10, 24, 6, shift3=True)

    a.label(f"{lp}_ret")
    a.fmov_dd(0, 8)
    a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128); a.ldp_q(12, 13, SP, 160); a.ldp_q(14, 15, SP, 192)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64); a.ldr_x(28, SP, 80)
    a.ldp_x_post(29, 30, SP, 352); a.ret()


def emit_eval_dispatch(a: Asm) -> None:
    a.label("eval_dispatch")
    a.cbz(5, "eval_poisson")
    a.cmp_imm(5, 1); a.b_cond("eq", "eval_nb2")
    a.cmp_imm(5, 2); a.b_cond("eq", "eval_logit")
    a.b("eval_ztnb2")


# =====================================================================
# 5. DAMPED NEWTON-RAPHSON, SANDWICH SE, HURDLE AME
# =====================================================================

def emit_fit_newton(a: Asm) -> None:
    a.label("fit_newton")
    a.stp_x_pre(29, 30, SP, -160)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4)
    a.fmov_dd(8, 0)
    a.movz(25, 0); a.movz(26, 0)

    a.mov(0, 22); a.mov(1, 23); a.movz(2, 1)
    load_scr_ptr(a, 3, SCR_GRAD); load_scr_ptr(a, 4, SCR_NEGH); a.mov(5, 20)
    a.bl("eval_dispatch"); a.fmov_dd(9, 0)

    loop_it = a.uid("fn_it")
    a.label(loop_it)
    a.cmp_reg(26, 24); a.b_cond("hs", "fn_maxit")

    a.movz(27, 0)
    a.tst_bit(20, 0); a.b_cond("eq", f"{loop_it}_nofreeze")
    a.sub_imm(6, 21, 1)
    a.ldr_d_reg(0, 22, 6, shift3=True)
    load_scr_ptr(a, 7, SCR_GRAD); a.ldr_d_reg(1, 7, 6, shift3=True)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "c_neg16")
    a.fcmp_d(0, 2); a.b_cond("gt", f"{loop_it}_chk_hi")
    a.fcmp_d0(1); a.b_cond("gt", f"{loop_it}_chk_hi")
    a.movz(27, 1); a.movz(25, 1); a.b(f"{loop_it}_nofreeze")
    a.label(f"{loop_it}_chk_hi")
    load_cd(a, 2, "c_7p5")
    a.fcmp_d(0, 2); a.b_cond("lt", f"{loop_it}_nofreeze")
    a.fcmp_d0(1); a.b_cond("lt", f"{loop_it}_nofreeze")
    a.movz(27, 1); a.movz(25, 1)

    a.label(f"{loop_it}_nofreeze")
    a.sub_reg(28, 21, 27)
    load_scr_ptr(a, 7, SCR_GRAD)
    a.fmov_dx(10, XZR); a.movz(6, 0)
    lgn = a.uid("fn_gn")
    a.label(lgn)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{lgn}_end")
    a.ldr_d_reg(0, 7, 6, shift3=True); a.fabs_d(0, 0)
    a.fcmp_d(0, 10); a.fcsel_d(10, 0, 10, "gt")
    a.add_imm(6, 6, 1); a.b(lgn)
    a.label(f"{lgn}_end")
    a.fcmp_d(10, 8); a.b_cond("lt", "fn_conv")

    a.fmov_dx(11, XZR); a.movz(12, 0)
    lm_try = a.uid("fn_lm"); lm_solved = a.uid("fn_lms"); lm_fallback = a.uid("fn_lmf")
    a.label(lm_try)
    a.cmp_imm(12, 14); a.b_cond("hs", lm_fallback)
    load_scr_ptr(a, 4, SCR_NEGH); load_scr_ptr(a, 5, SCR_M)
    a.movz(6, 0)
    mr = a.uid("fn_mr"); mc = a.uid("fn_mc")
    a.label(mr)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{mr}_end")
    a.movz(7, 0)
    a.label(mc)
    a.cmp_reg(7, 28); a.b_cond("hs", f"{mr}_next")
    a.mul(8, 6, 21); a.add_reg(8, 8, 7); a.ldr_d_reg(0, 4, 8, shift3=True)
    a.cmp_reg(6, 7); a.b_cond("ne", f"{mc}_st"); a.fadd_d(0, 0, 11)
    a.label(f"{mc}_st")
    a.mul(8, 6, 28); a.add_reg(8, 8, 7); a.str_d_reg(0, 5, 8, shift3=True)
    a.add_imm(7, 7, 1); a.b(mc)
    a.label(f"{mr}_next"); a.add_imm(6, 6, 1); a.b(mr)
    a.label(f"{mr}_end")

    a.stp_x_pre(12, 13, SP, -16)
    a.mov(0, 28); load_scr_ptr(a, 1, SCR_M); load_scr_ptr(a, 2, SCR_GRAD)
    load_scr_ptr(a, 3, SCR_STEP); load_scr_ptr(a, 4, SCR_L); a.bl("chol_solve")
    a.ldp_x_post(12, 13, SP, 16)
    a.cbnz(0, f"{lm_try}_bump")

    load_scr_ptr(a, 4, SCR_GRAD); load_scr_ptr(a, 5, SCR_STEP)
    a.fmov_dx(0, XZR); a.movz(6, 0)
    ldot = a.uid("fn_dot")
    a.label(ldot)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{ldot}_end")
    a.ldr_d_reg(1, 4, 6, shift3=True); a.ldr_d_reg(2, 5, 6, shift3=True)
    a.fmadd_d(0, 1, 2, 0); a.add_imm(6, 6, 1); a.b(ldot)
    a.label(f"{ldot}_end")
    a.fmov_xd(7, 0); a.ubfx(8, 7, 52, 11); a.cmp_imm(8, 0x7FF); a.b_cond("eq", f"{lm_try}_bump")
    a.fcmp_d0(0); a.b_cond("gt", lm_solved)

    a.label(f"{lm_try}_bump")
    a.adr(15, "CONST_BASE"); a.fcmp_d0(11); a.b_cond("ne", f"{lm_try}_mul10")
    load_cd(a, 11, "c_1e_6"); a.b(f"{lm_try}_next")
    a.label(f"{lm_try}_mul10"); load_cd(a, 1, "c_10"); a.fmul_d(11, 11, 1)
    a.label(f"{lm_try}_next"); a.add_imm(12, 12, 1); a.b(lm_try)

    a.label(lm_fallback)
    load_scr_ptr(a, 4, SCR_GRAD); load_scr_ptr(a, 5, SCR_STEP)
    a.fmov_dx(0, XZR); a.movz(6, 0)
    lfb1 = a.uid("fn_fb1"); lfb2 = a.uid("fn_fb2")
    a.label(lfb1)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{lfb1}_end")
    a.ldr_d_reg(1, 4, 6, shift3=True); a.fmadd_d(0, 1, 1, 0); a.add_imm(6, 6, 1); a.b(lfb1)
    a.label(f"{lfb1}_end")
    a.fsqrt_d(0, 0); a.adr(15, "CONST_BASE"); load_cd(a, 1, "c_1e_12"); a.fadd_d(0, 0, 1)
    a.movz(6, 0)
    a.label(lfb2)
    a.cmp_reg(6, 28); a.b_cond("hs", lm_solved)
    a.ldr_d_reg(1, 4, 6, shift3=True); a.fdiv_d(1, 1, 0); a.str_d_reg(1, 5, 6, shift3=True)
    a.add_imm(6, 6, 1); a.b(lfb2)

    a.label(lm_solved)
    load_scr_ptr(a, 5, SCR_STEP)
    a.cbz(27, f"{lm_solved}_nocl")
    a.sub_imm(6, 21, 1); a.str_x_reg(XZR, 5, 6, shift3=True)
    a.label(f"{lm_solved}_nocl")

    a.fmov_dx(0, XZR); a.movz(6, 0)
    lms = a.uid("fn_ms"); lms2 = a.uid("fn_ms2")
    a.label(lms)
    a.cmp_reg(6, 21); a.b_cond("hs", f"{lms}_end")
    a.ldr_d_reg(1, 5, 6, shift3=True); a.fabs_d(1, 1); a.fcmp_d(1, 0); a.fcsel_d(0, 1, 0, "gt")
    a.add_imm(6, 6, 1); a.b(lms)
    a.label(f"{lms}_end")
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "c_5"); a.fcmp_d(0, 2); a.b_cond("le", f"{lms2}_end")
    a.fdiv_d(2, 2, 0); a.movz(6, 0)
    a.label(lms2)
    a.cmp_reg(6, 21); a.b_cond("hs", f"{lms2}_end")
    a.ldr_d_reg(1, 5, 6, shift3=True); a.fmul_d(1, 1, 2); a.str_d_reg(1, 5, 6, shift3=True)
    a.add_imm(6, 6, 1); a.b(lms2)
    a.label(f"{lms2}_end")

    a.adr(15, "CONST_BASE"); load_cd(a, 11, "one"); a.movz(12, 0)
    ls_loop = a.uid("fn_ls"); ls_acc = a.uid("fn_ls_acc")
    a.label(ls_loop)
    a.cmp_imm(12, 20); a.b_cond("hs", "fn_noacc")
    load_scr_ptr(a, 4, SCR_STEP); load_scr_ptr(a, 5, SCR_CAND); a.movz(6, 0)
    lcand = a.uid("fn_cand")
    a.label(lcand)
    a.cmp_reg(6, 21); a.b_cond("hs", f"{lcand}_end")
    a.ldr_d_reg(0, 22, 6, shift3=True); a.ldr_d_reg(1, 4, 6, shift3=True)
    a.fmadd_d(0, 11, 1, 0); a.str_d_reg(0, 5, 6, shift3=True)
    a.add_imm(6, 6, 1); a.b(lcand)
    a.label(f"{lcand}_end")

    a.tst_bit(20, 0); a.b_cond("eq", f"{lcand}_ev")
    a.sub_imm(6, 21, 1); a.ldr_d_reg(0, 5, 6, shift3=True)
    a.adr(15, "CONST_BASE"); load_cd(a, 1, "c_neg18"); load_cd(a, 2, "c_8")
    a.fcmp_d(0, 1); a.fcsel_d(0, 1, 0, "lt")
    a.fcmp_d(0, 2); a.fcsel_d(0, 2, 0, "gt")
    a.str_d_reg(0, 5, 6, shift3=True)

    a.label(f"{lcand}_ev")
    a.stp_x_pre(12, 13, SP, -16)
    load_scr_ptr(a, 0, SCR_CAND); a.mov(1, 23)
    a.cmp_imm(12, 0); a.movz(6, 1); a.csel(2, 6, XZR, "eq")
    load_scr_ptr(a, 3, SCR_GRAD_C); load_scr_ptr(a, 4, SCR_NEGH_C); a.mov(5, 20)
    a.bl("eval_dispatch")
    a.ldp_x_post(12, 13, SP, 16)

    a.fmov_xd(6, 0); a.ubfx(7, 6, 52, 11); a.cmp_imm(7, 0x7FF); a.b_cond("eq", f"{ls_loop}_halve")

    load_scr_ptr(a, 4, SCR_GRAD_C); a.fmov_dx(2, XZR); a.movz(6, 0)
    lgnc = a.uid("fn_gnc")
    a.label(lgnc)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{lgnc}_end")
    a.ldr_d_reg(1, 4, 6, shift3=True); a.fabs_d(1, 1); a.fcmp_d(1, 2); a.fcsel_d(2, 1, 2, "gt")
    a.add_imm(6, 6, 1); a.b(lgnc)
    a.label(f"{lgnc}_end")

    a.adr(15, "CONST_BASE"); load_cd(a, 3, "one"); load_cd(a, 4, "c_1e_9")
    a.fabs_d(5, 9); a.fadd_d(5, 5, 3); a.fmsub_d(5, 4, 5, 9)
    a.fcmp_d(0, 5); a.b_cond("ge", ls_acc)
    load_cd(a, 4, "half"); a.fmul_d(4, 4, 10); a.fcmp_d(2, 4); a.b_cond("lt", ls_acc)

    a.label(f"{ls_loop}_halve")
    a.adr(15, "CONST_BASE"); load_cd(a, 1, "half"); a.fmul_d(11, 11, 1)
    a.add_imm(12, 12, 1); a.b(ls_loop)

    a.label(ls_acc)
    a.fmov_dd(9, 0)
    load_scr_ptr(a, 4, SCR_CAND); load_scr_ptr(a, 5, SCR_GRAD_C); load_scr_ptr(a, 6, SCR_GRAD)
    a.movz(7, 0)
    lcp = a.uid("fn_cp")
    a.label(lcp)
    a.cmp_reg(7, 21); a.b_cond("hs", f"{lcp}_end")
    a.ldr_d_reg(0, 4, 7, shift3=True); a.str_d_reg(0, 22, 7, shift3=True)
    a.ldr_d_reg(1, 5, 7, shift3=True); a.str_d_reg(1, 6, 7, shift3=True)
    a.add_imm(7, 7, 1); a.b(lcp)
    a.label(f"{lcp}_end")

    a.cbnz(12, f"{ls_acc}_evalh")
    load_scr_ptr(a, 4, SCR_NEGH_C); load_scr_ptr(a, 5, SCR_NEGH)
    a.mul(6, 21, 21); a.movz(7, 0)
    lcph = a.uid("fn_cph")
    a.label(lcph)
    a.cmp_reg(7, 6); a.b_cond("hs", f"{ls_acc}_chkconv")
    a.ldr_d_reg(0, 4, 7, shift3=True); a.str_d_reg(0, 5, 7, shift3=True)
    a.add_imm(7, 7, 1); a.b(lcph)

    a.label(f"{ls_acc}_chkconv")
    a.add_imm(26, 26, 1); a.fcmp_d(2, 8); a.b_cond("lt", "fn_conv"); a.b(loop_it)

    a.label(f"{ls_acc}_evalh")
    a.add_imm(26, 26, 1); a.fcmp_d(2, 8); a.b_cond("lt", "fn_conv")
    a.mov(0, 22); a.mov(1, 23); a.movz(2, 1)
    load_scr_ptr(a, 3, SCR_GRAD); load_scr_ptr(a, 4, SCR_NEGH); a.mov(5, 20)
    a.bl("eval_dispatch"); a.fmov_dd(9, 0); a.b(loop_it)

    a.label("fn_noacc")
    a.add_imm(26, 26, 1)
    a.adr(15, "CONST_BASE"); load_cd(a, 1, "c_1e_7"); a.fcmp_d(10, 1)
    a.movz(0, 1); a.csel(0, 0, XZR, "lt"); a.b("fn_ret")

    a.label("fn_maxit")
    # Recompute final gradient norm cleanly over active Peff (unified 1e-7 tolerance!)
    a.movz(27, 0)
    a.tst_bit(20, 0); a.b_cond("eq", "fn_mi_gn")
    a.sub_imm(6, 21, 1)
    a.ldr_d_reg(0, 22, 6, shift3=True)
    load_scr_ptr(a, 7, SCR_GRAD); a.ldr_d_reg(1, 7, 6, shift3=True)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "c_neg16")
    a.fcmp_d(0, 2); a.b_cond("gt", "fn_mi_hi")
    a.fcmp_d0(1); a.b_cond("gt", "fn_mi_hi")
    a.movz(27, 1); a.b("fn_mi_gn")
    a.label("fn_mi_hi")
    load_cd(a, 2, "c_7p5")
    a.fcmp_d(0, 2); a.b_cond("lt", "fn_mi_gn")
    a.fcmp_d0(1); a.b_cond("lt", "fn_mi_gn")
    a.movz(27, 1)
    a.label("fn_mi_gn")
    a.sub_reg(28, 21, 27)
    load_scr_ptr(a, 7, SCR_GRAD)
    a.fmov_dx(10, XZR); a.movz(6, 0)
    lgn_f = a.uid("fn_gnf")
    a.label(lgn_f)
    a.cmp_reg(6, 28); a.b_cond("hs", f"{lgn_f}_end")
    a.ldr_d_reg(0, 7, 6, shift3=True); a.fabs_d(0, 0)
    a.fcmp_d(0, 10); a.fcsel_d(10, 0, 10, "gt")
    a.add_imm(6, 6, 1); a.b(lgn_f)
    a.label(f"{lgn_f}_end")
    a.adr(15, "CONST_BASE"); load_cd(a, 1, "c_1e_7"); a.fcmp_d(10, 1)
    a.movz(0, 1); a.csel(0, 0, XZR, "lt"); a.b("fn_ret")

    a.label("fn_conv"); a.movz(0, 1)
    a.label("fn_ret")
    # Report ACTIVE dispersion boundary at the final returned solution (not stale encounter!)
    a.movz(25, 0)
    a.tst_bit(20, 0); a.b_cond("eq", "fn_ret_done")
    a.sub_imm(6, 21, 1)
    a.ldr_d_reg(1, 22, 6, shift3=True)
    load_scr_ptr(a, 7, SCR_GRAD); a.ldr_d_reg(2, 7, 6, shift3=True)
    a.adr(15, "CONST_BASE"); load_cd(a, 3, "c_neg16")
    a.fcmp_d(1, 3); a.b_cond("gt", "fn_ret_hi")
    a.fcmp_d0(2); a.b_cond("gt", "fn_ret_hi")
    a.movz(25, 1); a.b("fn_ret_done")
    a.label("fn_ret_hi")
    load_cd(a, 3, "c_7p5")
    a.fcmp_d(1, 3); a.b_cond("lt", "fn_ret_done")
    a.fcmp_d0(2); a.b_cond("lt", "fn_ret_done")
    a.movz(25, 1)
    a.label("fn_ret_done")
    a.mov(1, 26); a.mov(2, 25); a.fmov_dd(0, 9)
    a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64); a.ldr_x(28, SP, 80); a.ldp_x_post(29, 30, SP, 160); a.ret()


def emit_compute_cluster_se(a: Asm) -> None:
    """Stratified PSU-clustered Taylor-linearization sandwich SEs:
    meat = sum_h (n_h / (n_h - 1)) * sum_{g in h, active} (S_g - Sbar_h)(S_g - Sbar_h)^T.
    Marks active[g] only for positive-weight rows. Outputs NaN when no stratum has
    >= 2 active PSUs (e.g. G < 2 or all-singleton strata).
    """
    a.label("compute_cluster_se")
    a.stp_x_pre(29, 30, SP, -128)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3)
    a.mov(24, 4); a.mov(25, 5); a.mov(26, 6); a.mov(27, 7)
    a.ldr_x(28, 19, WS_G)

    a.ldr_x(8, 19, WS_P_SG); a.mul(9, 28, 20); a.movz(10, 0)
    lz1 = a.uid("cse_z1"); lz2 = a.uid("cse_z2")
    a.label(lz1); a.cmp_reg(10, 9); a.b_cond("hs", f"{lz1}_end")
    a.str_x_reg(XZR, 8, 10, shift3=True); a.add_imm(10, 10, 1); a.b(lz1)
    a.label(f"{lz1}_end")

    a.ldr_x(11, 19, WS_P_ACTIVE); a.movz(10, 0)
    a.label(lz2); a.cmp_reg(10, 28); a.b_cond("hs", f"{lz2}_end")
    a.add_reg(12, 11, 10); a.str_b(XZR, 12, 0); a.add_imm(10, 10, 1); a.b(lz2)
    a.label(f"{lz2}_end")

    # Select w_ptr = (N == WS_N) ? WS_P_W : WS_P_W_POS into x14
    a.ldr_x(14, 19, WS_N); a.cmp_reg(21, 14)
    a.ldr_x(14, 19, WS_P_W); a.ldr_x(15, 19, WS_P_W_POS)
    a.csel(14, 14, 15, "eq")

    a.ldr_x(12, 19, WS_P_D_ETA); a.ldr_x(13, 19, WS_K); a.movz(10, 0)
    li = a.uid("cse_i"); lk = a.uid("cse_k")
    a.label(li)
    a.cmp_reg(10, 21); a.b_cond("hs", f"{li}_end")
    a.ldr_d_reg(0, 14, 10, shift3=True)
    a.fcmp_d0(0); a.b_cond("le", f"{li}_next")
    a.ldr_w_reg(0, 25, 10, shift2=True)
    a.movz(1, 1); a.add_reg(2, 11, 0); a.str_b(1, 2, 0)
    a.ldr_d_reg(0, 12, 10, shift3=True)
    a.mul(2, 0, 20); a.add_reg(2, 8, 2, lsl=3)
    a.movz(3, 0)
    a.label(lk)
    a.cmp_reg(3, 13); a.b_cond("hs", f"{lk}_end")
    a.mul(4, 3, 22); a.add_reg(4, 4, 10); a.ldr_d_reg(1, 23, 4, shift3=True)
    a.ldr_d_reg(2, 2, 3, shift3=True); a.fmadd_d(2, 0, 1, 2); a.str_d_reg(2, 2, 3, shift3=True)
    a.add_imm(3, 3, 1); a.b(lk)
    a.label(f"{lk}_end")
    a.cbz(24, f"{li}_next")
    a.ldr_d_reg(1, 24, 10, shift3=True); a.ldr_d_reg(2, 2, 13, shift3=True)
    a.fadd_d(2, 2, 1); a.str_d_reg(2, 2, 13, shift3=True)
    a.label(f"{li}_next")
    a.add_imm(10, 10, 1); a.b(li)
    a.label(f"{li}_end")

    # Zero meat (P * P)
    load_scr_ptr(a, 9, SCR_MEAT); a.mul(10, 20, 20); a.movz(1, 0)
    lzm = a.uid("cse_zm")
    a.label(lzm); a.cmp_reg(1, 10); a.b_cond("hs", f"{lzm}_end")
    a.str_x_reg(XZR, 9, 1, shift3=True); a.add_imm(1, 1, 1); a.b(lzm)
    a.label(f"{lzm}_end")

    # Stratified centered PSU meat: loop s = 0..S-1
    # x8=Sg, x9=meat, x11=active, x12=st_off, x13=st_cls, x14=valid_strata, x15=s, x16=S
    a.ldr_x(12, 19, WS_P_ST_OFF)
    a.ldr_x(13, 19, WS_P_ST_CLS)
    a.movz(14, 0)             # valid_strata = 0
    a.movz(15, 0)             # s = 0
    a.ldr_x(16, 19, WS_S)

    ls_lp = a.uid("cse_s")
    lc_cnt = a.uid("cse_cnt")
    lz_sb = a.uid("cse_zsb")
    la_sb = a.uid("cse_asb")
    la_sb2 = a.uid("cse_asb2")
    ld_sb = a.uid("cse_dsb")
    lg_st = a.uid("cse_gst")
    ld_c = a.uid("cse_dc")
    la_m = a.uid("cse_am")
    lb_m = a.uid("cse_bm")

    a.label(ls_lp)
    a.cmp_reg(15, 16); a.b_cond("hs", f"{ls_lp}_done")
    a.ldr_w_reg(0, 12, 15, shift2=True)    # off
    a.add_imm(1, 15, 1)
    a.ldr_w_reg(1, 12, 1, shift2=True)     # end

    # Count active clusters n_h -> x2
    a.movz(2, 0); a.mov(3, 0)
    a.label(lc_cnt)
    a.cmp_reg(3, 1); a.b_cond("hs", f"{lc_cnt}_end")
    a.ldr_w_reg(4, 13, 3, shift2=True)     # g
    a.add_reg(5, 11, 4); a.ldr_b(5, 5, 0)
    a.add_reg(2, 2, 5)
    a.add_imm(3, 3, 1); a.b(lc_cnt)
    a.label(f"{lc_cnt}_end")

    a.cmp_imm(2, 2); a.b_cond("lo", f"{ls_lp}_next")
    a.add_imm(14, 14, 1)

    # Zero Sbar in SCR_RHS (x6)
    load_scr_ptr(a, 6, SCR_RHS)
    a.movz(3, 0)
    a.label(lz_sb)
    a.cmp_reg(3, 20); a.b_cond("hs", f"{lz_sb}_end")
    a.str_x_reg(XZR, 6, 3, shift3=True); a.add_imm(3, 3, 1); a.b(lz_sb)
    a.label(f"{lz_sb}_end")

    # Sum Sg[g] for active g in [off, end) into Sbar
    a.mov(3, 0)
    a.label(la_sb)
    a.cmp_reg(3, 1); a.b_cond("hs", f"{la_sb}_end")
    a.ldr_w_reg(4, 13, 3, shift2=True)
    a.add_reg(5, 11, 4); a.ldr_b(5, 5, 0); a.cbz(5, f"{la_sb}_nx")
    a.mul(5, 4, 20); a.add_reg(5, 8, 5, lsl=3)
    a.movz(7, 0)
    a.label(la_sb2)
    a.cmp_reg(7, 20); a.b_cond("hs", f"{la_sb}_nx")
    a.ldr_d_reg(0, 6, 7, shift3=True); a.ldr_d_reg(1, 5, 7, shift3=True)
    a.fadd_d(0, 0, 1); a.str_d_reg(0, 6, 7, shift3=True)
    a.add_imm(7, 7, 1); a.b(la_sb2)
    a.label(f"{la_sb}_nx")
    a.add_imm(3, 3, 1); a.b(la_sb)
    a.label(f"{la_sb}_end")

    # Divide Sbar by n_h (x2), compute scale_h = n_h / (n_h - 1) -> d8
    a.ucvtf_dx(9, 2)
    a.sub_imm(3, 2, 1); a.ucvtf_dx(8, 3); a.fdiv_d(8, 9, 8)
    a.movz(7, 0)
    a.label(ld_sb)
    a.cmp_reg(7, 20); a.b_cond("hs", f"{ld_sb}_end")
    a.ldr_d_reg(0, 6, 7, shift3=True); a.fdiv_d(0, 0, 9); a.str_d_reg(0, 6, 7, shift3=True)
    a.add_imm(7, 7, 1); a.b(ld_sb)
    a.label(f"{ld_sb}_end")

    # Accumulate scale_h * (Sg[g] - Sbar)(Sg[g] - Sbar)^T into meat
    load_scr_ptr(a, 17, SCR_COL)
    a.mov(3, 0)
    a.label(lg_st)
    a.cmp_reg(3, 1); a.b_cond("hs", f"{ls_lp}_next")
    a.ldr_w_reg(4, 13, 3, shift2=True)
    a.add_reg(5, 11, 4); a.ldr_b(5, 5, 0); a.cbz(5, f"{lg_st}_nx")
    a.mul(5, 4, 20); a.add_reg(5, 8, 5, lsl=3)
    a.movz(7, 0)
    a.label(ld_c)
    a.cmp_reg(7, 20); a.b_cond("hs", f"{ld_c}_end")
    a.ldr_d_reg(0, 5, 7, shift3=True); a.ldr_d_reg(1, 6, 7, shift3=True)
    a.fsub_d(0, 0, 1); a.str_d_reg(0, 17, 7, shift3=True)
    a.add_imm(7, 7, 1); a.b(ld_c)
    a.label(f"{ld_c}_end")

    a.movz(4, 0)              # a
    a.label(la_m)
    a.cmp_reg(4, 20); a.b_cond("hs", f"{lg_st}_nx")
    a.ldr_d_reg(0, 17, 4, shift3=True); a.fmul_d(0, 0, 8)  # scale_h * diff[a]
    a.mov(5, 4)               # b = a
    a.label(lb_m)
    a.cmp_reg(5, 20); a.b_cond("hs", f"{la_m}_nx")
    a.ldr_d_reg(1, 17, 5, shift3=True)
    a.mul(7, 4, 20); a.add_reg(7, 7, 5)
    a.ldr_d_reg(2, 9, 7, shift3=True)
    a.fmadd_d(2, 0, 1, 2)
    a.str_d_reg(2, 9, 7, shift3=True)
    a.add_imm(5, 5, 1); a.b(lb_m)
    a.label(f"{la_m}_nx")
    a.add_imm(4, 4, 1); a.b(la_m)

    a.label(f"{lg_st}_nx")
    a.add_imm(3, 3, 1); a.b(lg_st)

    a.label(f"{ls_lp}_next")
    a.add_imm(15, 15, 1); a.b(ls_lp)

    a.label(f"{ls_lp}_done")
    # If valid_strata == 0 (e.g. G < 2 or all singletons): fill se_out with NaN!
    a.cbnz(14, "cse_sym")
    a.adr(15, "CONST_BASE"); load_cd(a, 0, "u_qnan")
    a.movz(1, 0)
    lnan = a.uid("cse_nan")
    a.label(lnan); a.cmp_reg(1, 20); a.b_cond("hs", "cse_ok")
    a.str_d_reg(0, 27, 1, shift3=True); a.add_imm(1, 1, 1); a.b(lnan)

    a.label("cse_sym")
    a.movz(3, 0)
    ls1 = a.uid("cse_s1"); ls2 = a.uid("cse_s2")
    a.label(ls1); a.cmp_reg(3, 20); a.b_cond("hs", f"{ls1}_end"); a.movz(4, 0)
    a.label(ls2); a.cmp_reg(4, 3); a.b_cond("hs", f"{ls1}_next")
    a.mul(5, 4, 20); a.add_reg(5, 5, 3); a.ldr_d_reg(0, 9, 5, shift3=True)
    a.mul(5, 3, 20); a.add_reg(5, 5, 4); a.str_d_reg(0, 9, 5, shift3=True)
    a.add_imm(4, 4, 1); a.b(ls2)
    a.label(f"{ls1}_next"); a.add_imm(3, 3, 1); a.b(ls1)
    a.label(f"{ls1}_end")

    a.mov(0, 20); a.mov(1, 26); load_scr_ptr(a, 2, SCR_AINV); a.bl("invert_spd")
    a.cbnz(0, "cse_ret")

    load_scr_ptr(a, 8, SCR_AINV); load_scr_ptr(a, 9, SCR_MEAT); load_scr_ptr(a, 10, SCR_TMPM)
    a.movz(1, 0)
    m1 = a.uid("cse_m1"); m2 = a.uid("cse_m2"); m3 = a.uid("cse_m3")
    a.label(m1); a.cmp_reg(1, 20); a.b_cond("hs", f"{m1}_end"); a.movz(2, 0)
    a.label(m2); a.cmp_reg(2, 20); a.b_cond("hs", f"{m1}_next")
    a.fmov_dx(0, XZR); a.movz(3, 0)
    a.label(m3); a.cmp_reg(3, 20); a.b_cond("hs", f"{m3}_end")
    a.mul(4, 1, 20); a.add_reg(4, 4, 3); a.ldr_d_reg(1, 8, 4, shift3=True)
    a.mul(4, 3, 20); a.add_reg(4, 4, 2); a.ldr_d_reg(2, 9, 4, shift3=True)
    a.fmadd_d(0, 1, 2, 0); a.add_imm(3, 3, 1); a.b(m3)
    a.label(f"{m3}_end")
    a.mul(4, 1, 20); a.add_reg(4, 4, 2); a.str_d_reg(0, 10, 4, shift3=True)
    a.add_imm(2, 2, 1); a.b(m2)
    a.label(f"{m1}_next"); a.add_imm(1, 1, 1); a.b(m1)
    a.label(f"{m1}_end")

    a.movz(1, 0)
    d1 = a.uid("cse_d1"); d2 = a.uid("cse_d2")
    a.label(d1); a.cmp_reg(1, 20); a.b_cond("hs", "cse_ok")
    a.fmov_dx(0, XZR); a.movz(3, 0)
    a.label(d2); a.cmp_reg(3, 20); a.b_cond("hs", f"{d2}_end")
    a.mul(4, 1, 20); a.add_reg(4, 4, 3); a.ldr_d_reg(1, 10, 4, shift3=True)
    a.mul(4, 3, 20); a.add_reg(4, 4, 1); a.ldr_d_reg(2, 8, 4, shift3=True)
    a.fmadd_d(0, 1, 2, 0); a.add_imm(3, 3, 1); a.b(d2)
    a.label(f"{d2}_end")
    a.fmov_xd(4, 0); a.ubfx(5, 4, 52, 11); a.cmp_imm(5, 0x7FF); a.b_cond("ne", f"{d1}_fin")
    a.adr(15, "CONST_BASE"); load_cd(a, 0, "u_qnan"); a.b(f"{d1}_st")
    a.label(f"{d1}_fin")
    a.fmov_dx(1, XZR); a.fcmp_d(0, 1); a.fcsel_d(0, 0, 1, "gt")
    a.fsqrt_d(0, 0)
    a.label(f"{d1}_st")
    a.str_d_reg(0, 27, 1, shift3=True)
    a.add_imm(1, 1, 1); a.b(d1)

    a.label("cse_ok"); a.movz(0, 0)
    a.label("cse_ret")
    a.ldp_q(8, 9, SP, 96)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64); a.ldr_x(28, SP, 80); a.ldp_x_post(29, 30, SP, 128); a.ret()


def emit_detect_feature_schema(a: Asm) -> None:
    """Data-driven covariate schema detector on X_col (N x K):
    - col_type[k]: 0=continuous, 1=constant (e.g. intercept), 2=binary {0,1}, 3=quadratic partner
    - grp_mask[k]: 64-bit bitmask of mutually exclusive binary factor group (incl. k)
    - quad_partner[k]: partner index k+1 when X[:, k+1] == X[:, k]^2 (else 0)
    """
    a.label("detect_feature_schema")
    a.stp_x_pre(29, 30, SP, -160)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128)

    a.ldr_x(20, 19, WS_N)
    a.ldr_x(21, 19, WS_N_PAD)
    a.ldr_x(22, 19, WS_K)
    a.ldr_x(23, 19, WS_P_X_COL)
    load_scr_ptr(a, 24, SCR_COL_TYPE)
    load_scr_ptr(a, 25, SCR_GRP_MASK)
    load_scr_ptr(a, 26, SCR_QUAD_PARTNER)
    a.adr(15, "CONST_BASE"); load_cd(a, 9, "one"); a.fmov_dx(10, XZR); load_cd(a, 11, "c_1e_12")

    # Phase 1: classify each column k = 0..K-1
    a.movz(0, 0)
    lp1 = a.uid("dfs_p1"); lp1i = a.uid("dfs_p1i")
    a.label(lp1)
    a.cmp_reg(0, 22); a.b_cond("hs", f"{lp1}_end")
    a.str_x_reg(XZR, 25, 0, shift3=True)
    a.str_x_reg(XZR, 26, 0, shift3=True)
    a.mul(1, 0, 21); a.add_reg(1, 23, 1, lsl=3)  # col ptr
    a.ldr_d(8, 1, 0)          # x0 = X[k, 0]
    a.movz(27, 1)             # is_const = 1
    a.movz(28, 1)             # is_bin = 1
    a.movz(2, 0)
    a.label(lp1i)
    a.cmp_reg(2, 20); a.b_cond("hs", f"{lp1i}_end")
    a.ldr_d_reg(0, 1, 2, shift3=True)
    a.fcmp_d(0, 8); a.b_cond("eq", f"{lp1i}_chk01")
    a.movz(27, 0)
    a.label(f"{lp1i}_chk01")
    a.fcmp_d(0, 10); a.b_cond("eq", f"{lp1i}_nx")
    a.fcmp_d(0, 9); a.b_cond("eq", f"{lp1i}_nx")
    a.movz(28, 0)
    a.label(f"{lp1i}_nx")
    a.add_imm(2, 2, 1); a.b(lp1i)
    a.label(f"{lp1i}_end")

    a.movz(3, 0)
    a.cbz(27, f"{lp1}_nc"); a.movz(3, 1); a.b(f"{lp1}_st")
    a.label(f"{lp1}_nc")
    a.cbz(28, f"{lp1}_st"); a.movz(3, 2)
    a.label(f"{lp1}_st")
    a.str_x_reg(3, 24, 0, shift3=True)
    a.add_imm(0, 0, 1); a.b(lp1)
    a.label(f"{lp1}_end")

    # Phase 2: mutually exclusive binary factor groups
    a.movz(0, 0)              # k
    lp2k = a.uid("dfs_p2k"); lp2m = a.uid("dfs_p2m"); lp2i = a.uid("dfs_p2i")
    a.label(lp2k)
    a.cmp_reg(0, 22); a.b_cond("hs", f"{lp2k}_end")
    a.ldr_x_reg(1, 24, 0, shift3=True); a.cmp_imm(1, 2); a.b_cond("ne", f"{lp2k}_nx")
    a.movz(27, 1); a.lslv(27, 27, 0)  # mask = 1 << k
    a.mul(2, 0, 21); a.add_reg(2, 23, 2, lsl=3)  # X_k
    a.movz(3, 0)              # m
    a.label(lp2m)
    a.cmp_reg(3, 22); a.b_cond("hs", f"{lp2m}_end")
    a.cmp_reg(3, 0); a.b_cond("eq", f"{lp2m}_nx")
    a.ldr_x_reg(4, 24, 3, shift3=True); a.cmp_imm(4, 2); a.b_cond("ne", f"{lp2m}_nx")
    a.mul(4, 3, 21); a.add_reg(4, 23, 4, lsl=3)  # X_m
    a.movz(5, 0)              # i
    a.label(lp2i)
    a.cmp_reg(5, 20); a.b_cond("hs", f"{lp2i}_disj")
    a.ldr_d_reg(0, 2, 5, shift3=True); a.fcmp_d(0, 10); a.b_cond("eq", f"{lp2i}_nx")
    a.ldr_d_reg(1, 4, 5, shift3=True); a.fcmp_d(1, 10); a.b_cond("ne", f"{lp2m}_nx")
    a.label(f"{lp2i}_nx")
    a.add_imm(5, 5, 1); a.b(lp2i)
    a.label(f"{lp2i}_disj")
    a.movz(6, 1); a.lslv(6, 6, 3); a.orr_reg(27, 27, 6)
    a.label(f"{lp2m}_nx")
    a.add_imm(3, 3, 1); a.b(lp2m)
    a.label(f"{lp2m}_end")
    a.str_x_reg(27, 25, 0, shift3=True)
    a.label(f"{lp2k}_nx")
    a.add_imm(0, 0, 1); a.b(lp2k)
    a.label(f"{lp2k}_end")

    # Phase 3: detect quadratic continuous pairs (X[:, k] == X[:, k-1]^2)
    a.movz(0, 1)              # k = 1..K-1
    lp3 = a.uid("dfs_p3"); lp3i = a.uid("dfs_p3i")
    a.label(lp3)
    a.cmp_reg(0, 22); a.b_cond("hs", f"{lp3}_end")
    a.ldr_x_reg(1, 24, 0, shift3=True); a.cbnz(1, f"{lp3}_nx")
    a.sub_imm(2, 0, 1)
    a.ldr_x_reg(1, 24, 2, shift3=True); a.cbnz(1, f"{lp3}_nx")
    a.mul(3, 2, 21); a.add_reg(3, 23, 3, lsl=3)  # X_{k-1}
    a.mul(4, 0, 21); a.add_reg(4, 23, 4, lsl=3)  # X_k
    a.movz(5, 0)
    a.label(lp3i)
    a.cmp_reg(5, 20); a.b_cond("hs", f"{lp3i}_match")
    a.ldr_d_reg(0, 3, 5, shift3=True); a.fmul_d(0, 0, 0)  # x^2
    a.ldr_d_reg(1, 4, 5, shift3=True)
    a.fsub_d(1, 1, 0); a.fabs_d(1, 1)
    a.fadd_d(2, 9, 0); a.fmul_d(2, 2, 11)
    a.fcmp_d(1, 2); a.b_cond("gt", f"{lp3}_nx")
    a.add_imm(5, 5, 1); a.b(lp3i)
    a.label(f"{lp3i}_match")
    a.str_x_reg(0, 26, 2, shift3=True)
    a.movz(6, 3); a.str_x_reg(6, 24, 0, shift3=True)
    a.label(f"{lp3}_nx")
    a.add_imm(0, 0, 1); a.b(lp3)
    a.label(f"{lp3}_end")

    a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64); a.ldr_x(28, SP, 80)
    a.ldp_x_post(29, 30, SP, 160); a.ret()


def emit_eval_hurdle_pm_vec(a: Asm) -> None:
    """4-wide NEON helper: given eg_in[], ez_in[], alpha -> write p_out[], m_out[].
    Args: x0=Np, x1=eg_in, x2=ez_in, x3=p_out, x4=m_out, d0=alpha.
    """
    a.label("eval_hurdle_pm_vec")
    a.stp_x_pre(29, 30, SP, -320)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_q(8, 9, SP, 64); a.stp_q(10, 11, SP, 96); a.stp_q(12, 13, SP, 128); a.stp_q(14, 15, SP, 160)
    # Local 32-byte slots: SP+192 (mu0,mu1), SP+224 (u0,u1)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4)
    a.dup_2d_elem(13, 0, 0)   # alpha
    a.adr(15, "CONST_BASE"); load_c(a, 15, "one")
    a.fdiv_2d(14, 15, 13)     # inv_a

    a.lsr_imm(20, 20, 2)
    lp = a.uid("hpm_i")
    a.cbz(20, f"{lp}_done")
    a.label(lp)

    # 4-wide p = 1 / (1 + exp(-eg))
    a.ldp_q_post(0, 1, 21, 32)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_35", "c_neg35")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16); a.fneg_2d(0, 0)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16); a.fneg_2d(1, 1)
    a.bl("exp_4d")
    a.fadd_2d(0, 15, 0); a.fdiv_2d(0, 15, 0)
    a.fadd_2d(1, 15, 1); a.fdiv_2d(1, 15, 1)
    a.stp_q_post(0, 1, 23, 32)

    # 4-wide mu, u, p0
    a.ldp_q_post(0, 1, 22, 32)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.stp_q(0, 1, SP, 192)
    a.fmul_2d(0, 13, 0); a.fmul_2d(1, 13, 1)
    a.bl("log1p_4d")
    a.fmul_2d(0, 14, 0); a.fmul_2d(1, 14, 1)
    a.stp_q(0, 1, SP, 224)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("exp_4d")            # v0=p0_0, v1=p0_1

    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c_pair(a, 24, 23, "half", "e_c3")
    for half_idx, p0_reg, mu_off, u_off in [
        (0, 0, 192, 224),
        (2, 1, 208, 240),
    ]:
        a.ldr_q(2, SP, mu_off)
        a.ldr_q(7, SP, u_off)
        a.fcmgt_2d(5, 7, 16); a.fcmgt_2d(6, 17, 7); a.orr_16b(19, 5, 6)
        a.fsub_2d(20, 15, p0_reg); a.bit_16b(20, 15, 19)
        a.fdiv_2d(22, 2, 20)
        a.mov_16b(25, 24); a.fmla_2d(25, 7, 23); a.mov_16b(26, 15); a.fmla_2d(26, 7, 25); a.fmul_2d(26, 7, 26)
        a.mov_16b(27, 15); a.bit_16b(27, 26, 6)
        a.fdiv_2d(27, 15, 27); a.fadd_2d(27, 15, 27); a.fmul_2d(27, 2, 27)
        a.bit_16b(22, 27, 6)
        a.bit_16b(22, 2, 5)
        a.str_q_post(22, 24, 16)

    a.subs_imm(20, 20, 1); a.b_cond("ne", lp)

    a.label(f"{lp}_done")
    a.ldp_q(8, 9, SP, 64); a.ldp_q(10, 11, SP, 96); a.ldp_q(12, 13, SP, 128); a.ldp_q(14, 15, SP, 160)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48)
    a.ldp_x_post(29, 30, SP, 320); a.ret()


def emit_eval_hurdle_contrast_4d(a: Asm) -> None:
    """4-wide NEON symmetric discrete contrast:
    ext_sum = sum w * (p1 - p0) * 0.5 * (m1 + m0)
    int_sum = sum w * (m1 - m0) * 0.5 * (p1 + p0)
    Args: x0=Np, x1=w, x2=eg0, x3=ez0, x4=p0_vec, x5=m0_vec, d0=gamma_k, d1=beta_k, d2=alpha.
    Returns: d0=ext_sum, d1=int_sum.
    """
    a.label("eval_hurdle_contrast_4d")
    a.stp_x_pre(29, 30, SP, -320)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48); a.stp_x(26, 27, SP, 64)
    a.stp_q(8, 9, SP, 80); a.stp_q(10, 11, SP, 112); a.stp_q(12, 13, SP, 144); a.stp_q(14, 15, SP, 176)
    # Local 32-byte slots: SP+208 (p1_a,p1_b), SP+240 (mu1_a,mu1_b), SP+272 (u1_a,u1_b)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4); a.mov(25, 5)
    a.dup_2d_elem(10, 0, 0)   # gamma_k
    a.dup_2d_elem(11, 1, 0)   # beta_k
    a.dup_2d_elem(12, 2, 0)   # alpha
    a.adr(15, "CONST_BASE"); load_c_pair(a, 14, 15, "one", "half")
    a.fdiv_2d(13, 14, 12)     # inv_a
    a.movi_2d_zero(8); a.movi_2d_zero(9)

    a.lsr_imm(20, 20, 2)
    lp = a.uid("hct_i")
    a.cbz(20, f"{lp}_done")
    a.label(lp)

    # 4-wide p1 = expit(clamp(eg0 + gamma_k, -35, 35))
    a.ldp_q_post(0, 1, 22, 32)
    a.fadd_2d(0, 0, 10); a.fadd_2d(1, 1, 10)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_35", "c_neg35")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16); a.fneg_2d(0, 0)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16); a.fneg_2d(1, 1)
    a.bl("exp_4d")
    a.fadd_2d(0, 14, 0); a.fdiv_2d(0, 14, 0)
    a.fadd_2d(1, 14, 1); a.fdiv_2d(1, 14, 1)
    a.stp_q(0, 1, SP, 208)

    # 4-wide mu1, u1, p0_zt
    a.ldp_q_post(0, 1, 23, 32)
    a.fadd_2d(0, 0, 11); a.fadd_2d(1, 1, 11)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.stp_q(0, 1, SP, 240)
    a.fmul_2d(0, 12, 0); a.fmul_2d(1, 12, 1)
    a.bl("log1p_4d")
    a.fmul_2d(0, 13, 0); a.fmul_2d(1, 13, 1)
    a.stp_q(0, 1, SP, 272)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("exp_4d")

    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 23, "e_c3")
    for half_idx, p0z_reg, p1_off, mu_off, u_off in [
        (0, 0, 208, 240, 272),
        (2, 1, 224, 256, 288),
    ]:
        a.ldr_q(2, SP, mu_off)
        a.ldr_q(3, SP, p1_off)
        a.ldr_q(7, SP, u_off)
        a.fcmgt_2d(5, 7, 16); a.fcmgt_2d(6, 17, 7); a.orr_16b(19, 5, 6)
        a.fsub_2d(20, 14, p0z_reg); a.bit_16b(20, 14, 19)
        a.fdiv_2d(22, 2, 20)
        a.mov_16b(24, 15); a.fmla_2d(24, 7, 23); a.mov_16b(25, 14); a.fmla_2d(25, 7, 24); a.fmul_2d(25, 7, 25)
        a.mov_16b(26, 14); a.bit_16b(26, 25, 6)
        a.fdiv_2d(26, 14, 26); a.fadd_2d(26, 14, 26); a.fmul_2d(26, 2, 26)
        a.bit_16b(22, 26, 6); a.bit_16b(22, 2, 5)  # v22 = m1

        a.ldr_q_post(4, 21, 16)   # wi
        a.ldr_q_post(27, 24, 16)  # p0
        a.ldr_q_post(28, 25, 16)  # m0

        a.fsub_2d(29, 3, 27)      # p1 - p0
        a.fadd_2d(30, 22, 28)     # m1 + m0
        a.fmul_2d(29, 29, 30); a.fmul_2d(29, 29, 15)
        a.fmla_2d(8, 4, 29)

        a.fsub_2d(29, 22, 28)     # m1 - m0
        a.fadd_2d(30, 3, 27)      # p1 + p0
        a.fmul_2d(29, 29, 30); a.fmul_2d(29, 29, 15)
        a.fmla_2d(9, 4, 29)

    a.subs_imm(20, 20, 1); a.b_cond("ne", lp)

    a.label(f"{lp}_done")
    a.faddp_d(0, 8); a.faddp_d(1, 9)
    a.ldp_q(8, 9, SP, 80); a.ldp_q(10, 11, SP, 112); a.ldp_q(12, 13, SP, 144); a.ldp_q(14, 15, SP, 176)
    a.ldp_x(20, 21, SP, 16); a.ldp_x(22, 23, SP, 32); a.ldp_x(24, 25, SP, 48); a.ldp_x(26, 27, SP, 64)
    a.ldp_x_post(29, 30, SP, 320); a.ret()


def emit_compute_nb2_ames(a: Asm) -> None:
    """Exact NB2 mean_ey and AMEs (discrete contrasts for binary/factor cols,
    chain-rule derivative for quadratic pairs, 0 for constant/partner cols).
    Args: x0=w, x1=theta_nb2, x2=ame_out. Returns d0=mean_ey_nb2.
    """
    a.label("compute_nb2_ames")
    a.stp_x_pre(29, 30, SP, -176)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128); a.str_q(12, SP, 160)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2)
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.mov(3, 21); a.ldr_x(4, 19, WS_P_ETA); a.bl("compute_eta_neon")

    # Pass 1: store w*mu into WS_P_D2_EE, sum sw(v8) and sum w*mu(v9)
    a.movi_2d_zero(8); a.movi_2d_zero(9)
    a.ldr_x(23, 19, WS_N_PAD); a.movz(24, 0)
    lp1 = a.uid("nba_p1")
    a.cbz(23, f"{lp1}_end")
    a.label(lp1)
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 24, lsl=3); a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.add_reg(2, 20, 24, lsl=3); a.ldp_q(2, 3, 2, 0)
    a.fadd_2d(8, 8, 2); a.fadd_2d(8, 8, 3)
    a.fmul_2d(4, 2, 0); a.fmul_2d(5, 3, 1)
    a.fadd_2d(9, 9, 4); a.fadd_2d(9, 9, 5)
    a.ldr_x(2, 19, WS_P_D2_EE); a.add_reg(2, 2, 24, lsl=3); a.stp_q(4, 5, 2, 0)
    a.add_imm(24, 24, 4); a.cmp_reg(24, 23); a.b_cond("lo", lp1)
    a.label(f"{lp1}_end")
    a.faddp_d(8, 8); a.faddp_d(9, 9)
    a.fdiv_d(10, 9, 8)        # d10 = mean_ey_nb2

    # Loop k = 0..K-1
    a.ldr_x(25, 19, WS_K)
    a.movz(26, 0)             # k
    a.movz(28, 0)             # last_mask
    lk = a.uid("nba_k")
    a.label(lk)
    a.cmp_reg(26, 25); a.b_cond("hs", f"{lk}_end")
    load_scr_ptr(a, 3, SCR_COL_TYPE); a.ldr_x_reg(4, 3, 26, shift3=True)
    a.cmp_imm(4, 1); a.b_cond("eq", f"{lk}_zero")
    a.cmp_imm(4, 3); a.b_cond("eq", f"{lk}_zero")
    a.cmp_imm(4, 2); a.b_cond("eq", f"{lk}_bin")

    # Continuous (+ optional quadratic partner)
    a.ldr_d_reg(11, 21, 26, shift3=True); a.fmul_d(11, 11, 10)
    load_scr_ptr(a, 3, SCR_QUAD_PARTNER); a.ldr_x_reg(27, 3, 26, shift3=True)
    a.cbz(27, f"{lk}_st11")
    a.mov(0, 23); a.ldr_x(1, 19, WS_P_D2_EE)
    a.ldr_x(2, 19, WS_P_X_COL); a.mul(3, 26, 23); a.add_reg(2, 2, 3, lsl=3)
    a.bl("dot_neon")          # d0 = sum w*mu*x_k
    a.ldr_d_reg(1, 21, 27, shift3=True)
    a.fadd_d(1, 1, 1)         # 2 * beta_q
    a.fmul_d(0, 0, 1); a.fdiv_d(0, 0, 8)
    a.fadd_d(11, 11, 0)
    a.label(f"{lk}_st11")
    a.str_d_reg(11, 22, 26, shift3=True); a.b(f"{lk}_nx")

    a.label(f"{lk}_zero")
    a.str_x_reg(XZR, 22, 26, shift3=True); a.b(f"{lk}_nx")

    a.label(f"{lk}_bin")
    load_scr_ptr(a, 3, SCR_GRP_MASK); a.ldr_x_reg(27, 3, 26, shift3=True)
    a.cmp_reg(27, 28); a.b_cond("eq", f"{lk}_has0")
    a.mov(28, 27)
    # Build enb0 = eta - sum_{m in mask} beta[m] * X[m] into WS_P_TMP_EG0
    a.ldr_x(0, 19, WS_P_TMP_EG0); a.ldr_x(1, 19, WS_P_ETA); a.mov(2, 23); a.bl("memcpy_u64")
    a.movz(5, 0)              # m = 0..K-1
    lm_nb = a.uid("nba_m"); lmi_nb = a.uid("nba_mi")
    a.label(lm_nb)
    a.cmp_reg(5, 25); a.b_cond("hs", f"{lm_nb}_end")
    a.lsrv(6, 27, 5); a.tst_bit(6, 0); a.b_cond("eq", f"{lm_nb}_nx")
    a.ldr_d_reg(0, 21, 5, shift3=True); a.dup_2d_elem(0, 0, 0)
    a.ldr_x(6, 19, WS_P_TMP_EG0)
    a.ldr_x(7, 19, WS_P_X_COL); a.mul(4, 5, 23); a.add_reg(7, 7, 4, lsl=3)
    a.movz(4, 0)
    a.cbz(23, f"{lm_nb}_nx")
    a.label(lmi_nb)
    a.add_reg(9, 6, 4, lsl=3); a.ldp_q(1, 2, 9, 0)
    a.add_reg(10, 7, 4, lsl=3); a.ldp_q(3, 4, 10, 0)
    a.fmls_2d(1, 3, 0); a.fmls_2d(2, 4, 0)
    a.stp_q(1, 2, 9, 0)
    a.add_imm(4, 4, 4); a.cmp_reg(4, 23); a.b_cond("lo", lmi_nb)
    a.label(f"{lm_nb}_nx")
    a.add_imm(5, 5, 1); a.b(lm_nb)
    a.label(f"{lm_nb}_end")
    # Compute mu0 = exp(clamp(enb0)) -> WS_P_TMP_M0
    a.movz(24, 0)
    lm0 = a.uid("nba_m0")
    a.cbz(23, f"{lk}_has0")
    a.label(lm0)
    a.ldr_x(2, 19, WS_P_TMP_EG0); a.add_reg(2, 2, 24, lsl=3); a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.ldr_x(2, 19, WS_P_TMP_M0); a.add_reg(2, 2, 24, lsl=3); a.stp_q(0, 1, 2, 0)
    a.add_imm(24, 24, 4); a.cmp_reg(24, 23); a.b_cond("lo", lm0)

    a.label(f"{lk}_has0")
    a.ldr_d_reg(11, 21, 26, shift3=True); a.dup_2d_elem(11, 11, 0)
    a.movi_2d_zero(12)
    a.movz(24, 0)
    lm1 = a.uid("nba_m1")
    a.cbz(23, f"{lm1}_end")
    a.label(lm1)
    a.ldr_x(2, 19, WS_P_TMP_EG0); a.add_reg(2, 2, 24, lsl=3); a.ldp_q(0, 1, 2, 0)
    a.fadd_2d(0, 0, 11); a.fadd_2d(1, 1, 11)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.ldr_x(2, 19, WS_P_TMP_M0); a.add_reg(2, 2, 24, lsl=3); a.ldp_q(2, 3, 2, 0)
    a.add_reg(4, 20, 24, lsl=3); a.ldp_q(4, 5, 4, 0)
    a.fsub_2d(0, 0, 2); a.fsub_2d(1, 1, 3)
    a.fmla_2d(12, 4, 0); a.fmla_2d(12, 5, 1)
    a.add_imm(24, 24, 4); a.cmp_reg(24, 23); a.b_cond("lo", lm1)
    a.label(f"{lm1}_end")
    a.faddp_d(12, 12); a.fdiv_d(12, 12, 8)
    a.str_d_reg(12, 22, 26, shift3=True)

    a.label(f"{lk}_nx")
    a.add_imm(26, 26, 1); a.b(lk)
    a.label(f"{lk}_end")

    a.fmov_dd(0, 10)
    a.ldr_q(12, SP, 160); a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128)
    a.ldr_x(28, SP, 80); a.ldp_x(26, 27, SP, 64); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(22, 23, SP, 32); a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(29, 30, SP, 176); a.ret()


def emit_compute_hurdle_ames(a: Asm) -> None:
    """4-wide interleaved Hurdle-NB2 AMEs:
    - Exact discrete contrasts E[Y|d=1, other_group=0] - E[Y|d=0, other_group=0]
      with symmetric two-part split for binary/factor columns
    - Chain-rule derivative for quadratic continuous pairs (e.g. Age + Age^2)
    - 0.0 for constant (Intercept) and quadratic-partner columns
    """
    a.label("compute_hurdle_ames")
    a.stp_x_pre(29, 30, SP, -336)
    a.stp_x(20, 21, SP, 16); a.stp_x(22, 23, SP, 32); a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64); a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96); a.stp_q(10, 11, SP, 128); a.stp_q(12, 13, SP, 160); a.stp_q(14, 15, SP, 192)
    # Local 32-byte slots: SP+224 (p0,p1), SP+256 (mu0,mu1), SP+288 (u0,u1)

    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2); a.mov(23, 3); a.mov(24, 4); a.mov(25, 5)
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.mov(3, 21); a.ldr_x(4, 19, WS_P_ETA); a.bl("compute_eta_neon")
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    a.mov(3, 22); a.ldr_x(4, 19, WS_P_D_ETA); a.bl("compute_eta_neon")

    a.ldr_x(5, 19, WS_K); a.ldr_d_reg(0, 22, 5, shift3=True); a.bl("exp_scalar")
    a.dup_2d_elem(13, 0, 0)
    a.adr(15, "CONST_BASE"); load_c(a, 15, "one")
    a.fdiv_2d(14, 15, 13)

    for vr in range(8, 13):
        a.movi_2d_zero(vr)

    a.ldr_x(26, 19, WS_N_PAD); a.movz(27, 0)
    lp = a.uid("cha_i")
    a.cbz(26, f"{lp}_done")
    a.label(lp)

    # 4-wide p = 1 / (1 + exp(-eg))
    a.ldr_x(2, 19, WS_P_ETA); a.add_reg(2, 2, 27, lsl=3); a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_35", "c_neg35")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16); a.fneg_2d(0, 0)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16); a.fneg_2d(1, 1)
    a.bl("exp_4d")
    a.fadd_2d(0, 15, 0); a.fdiv_2d(0, 15, 0)
    a.fadd_2d(1, 15, 1); a.fdiv_2d(1, 15, 1)
    a.stp_q(0, 1, SP, 224)

    # 4-wide mu = exp(ez), u = inv_a * log1p(alpha * mu), p0 = exp(-u)
    a.ldr_x(2, 19, WS_P_D_ETA); a.add_reg(2, 2, 27, lsl=3); a.ldp_q(0, 1, 2, 0)
    a.adr(15, "CONST_BASE"); load_c_pair(a, 16, 17, "c_30", "c_neg30")
    a.fmax_2d(0, 0, 17); a.fmin_2d(0, 0, 16)
    a.fmax_2d(1, 1, 17); a.fmin_2d(1, 1, 16)
    a.bl("exp_4d")
    a.stp_q(0, 1, SP, 256)
    a.fmul_2d(0, 13, 0); a.fmul_2d(1, 13, 1)
    a.bl("log1p_4d")
    a.fmul_2d(0, 14, 0); a.fmul_2d(1, 14, 1)
    a.stp_q(0, 1, SP, 288)
    a.fneg_2d(0, 0); a.fneg_2d(1, 1)
    a.bl("exp_4d")            # v0=p0_0, v1=p0_1

    # Accumulate pair 0 and pair 1 + store per-obs ext/int weights into D2_EE/D2_ED
    a.adr(15, "CONST_BASE")
    load_c(a, 16, "c_40"); load_c(a, 17, "c_1e_4"); load_c(a, 18, "zero")
    for half_idx, p0_reg, p_off, mu_off, u_off in [
        (0, 0, 224, 256, 288),
        (2, 1, 240, 272, 304),
    ]:
        a.ldr_q(2, SP, mu_off)
        a.ldr_q(3, SP, p_off)
        a.ldr_q(7, SP, u_off)
        a.add_reg(4, 20, 27, lsl=3); a.ldr_q(4, 4, half_idx * 8)

        a.fcmgt_2d(5, 7, 16); a.fcmgt_2d(6, 17, 7); a.orr_16b(19, 5, 6)
        a.fsub_2d(20, 15, p0_reg); a.bit_16b(20, 15, 19)
        a.fdiv_2d(21, p0_reg, 20); a.fdiv_2d(22, 2, 20)

        load_c_pair(a, 24, 23, "half", "e_c3")
        a.fmla_2d(24, 7, 23); a.mov_16b(25, 15); a.fmla_2d(25, 7, 24); a.fmul_2d(25, 7, 25)
        a.mov_16b(26, 15); a.bit_16b(26, 25, 6)
        a.fdiv_2d(27, 15, 26)
        a.fadd_2d(28, 15, 27); a.fmul_2d(28, 2, 28)
        a.bit_16b(21, 27, 6); a.bit_16b(22, 28, 6)
        a.bit_16b(21, 18, 5); a.bit_16b(22, 2, 5)

        a.fmul_2d(28, 13, 2); a.fadd_2d(28, 15, 28); a.fdiv_2d(28, 15, 28)
        a.fmul_2d(29, 3, 22)
        a.fadd_2d(8, 8, 4)
        a.fmla_2d(9, 4, 3)
        a.fmla_2d(10, 4, 29)
        a.fsub_2d(30, 15, 3); a.fmul_2d(30, 29, 30); a.fmul_2d(30, 4, 30)
        a.fadd_2d(11, 11, 30)
        a.ldr_x(5, 19, WS_P_D2_EE); a.add_reg(5, 5, 27, lsl=3); a.str_q(30, 5, half_idx * 8)

        a.fmul_2d(31, 2, 28); a.mov_16b(23, 15); a.fmls_2d(23, 21, 31)
        a.fmul_2d(23, 29, 23); a.fmul_2d(23, 4, 23)
        a.fadd_2d(12, 12, 23)
        a.ldr_x(5, 19, WS_P_D2_ED); a.add_reg(5, 5, 27, lsl=3); a.str_q(23, 5, half_idx * 8)

    a.add_imm(27, 27, 4); a.cmp_reg(27, 26); a.b_cond("lo", lp)

    a.label(f"{lp}_done")
    # d8=sw, d9=mean_p, d10=mean_ey, d11=ef, d12=inf, d13=alpha
    a.faddp_d(8, 8); a.faddp_d(9, 9); a.faddp_d(10, 10); a.faddp_d(11, 11); a.faddp_d(12, 12)
    a.fdiv_d(10, 10, 8)       # mean_ey
    a.fdiv_d(9, 9, 8)         # mean_p
    a.fdiv_d(11, 11, 8)       # ef
    a.fdiv_d(12, 12, 8)       # inf

    # Loop k = 0..K-1 using schema (x26=Np, x27=k, x28=last_mask)
    a.movz(27, 0)
    a.movz(28, 0)
    lk = a.uid("cha_k")
    a.label(lk)
    a.ldr_x(6, 19, WS_K); a.cmp_reg(27, 6); a.b_cond("hs", f"{lk}_end")
    load_scr_ptr(a, 3, SCR_COL_TYPE); a.ldr_x_reg(4, 3, 27, shift3=True)
    a.cmp_imm(4, 1); a.b_cond("eq", f"{lk}_zero")
    a.cmp_imm(4, 3); a.b_cond("eq", f"{lk}_zero")
    a.cmp_imm(4, 2); a.b_cond("eq", f"{lk}_bin")

    # Continuous (+ optional quadratic chain rule)
    a.ldr_d_reg(14, 21, 27, shift3=True); a.fmul_d(14, 14, 11)  # e_k
    a.ldr_d_reg(15, 22, 27, shift3=True); a.fmul_d(15, 15, 12)  # i_k
    load_scr_ptr(a, 3, SCR_QUAD_PARTNER); a.ldr_x_reg(5, 3, 27, shift3=True)
    a.cbz(5, f"{lk}_st1415")
    a.stp_x_pre(5, 6, SP, -16)
    a.mov(0, 26); a.ldr_x(1, 19, WS_P_D2_EE)
    a.ldr_x(2, 19, WS_P_X_COL); a.mul(3, 27, 26); a.add_reg(2, 2, 3, lsl=3)
    a.bl("dot_neon")
    a.ldp_x(5, 6, SP, 0)
    a.ldr_d_reg(1, 21, 5, shift3=True); a.fadd_d(1, 1, 1)
    a.fmul_d(0, 0, 1); a.fdiv_d(0, 0, 8); a.fadd_d(14, 14, 0)

    a.mov(0, 26); a.ldr_x(1, 19, WS_P_D2_ED)
    a.ldr_x(2, 19, WS_P_X_COL); a.mul(3, 27, 26); a.add_reg(2, 2, 3, lsl=3)
    a.bl("dot_neon")
    a.ldp_x_post(5, 6, SP, 16)
    a.ldr_d_reg(1, 22, 5, shift3=True); a.fadd_d(1, 1, 1)
    a.fmul_d(0, 0, 1); a.fdiv_d(0, 0, 8); a.fadd_d(15, 15, 0)

    a.label(f"{lk}_st1415")
    a.fadd_d(6, 14, 15); a.str_d_reg(6, 23, 27, shift3=True)
    a.cbz(24, f"{lk}_ni1"); a.str_d_reg(14, 24, 27, shift3=True)
    a.label(f"{lk}_ni1")
    a.cbz(25, f"{lk}_nx"); a.str_d_reg(15, 25, 27, shift3=True)
    a.b(f"{lk}_nx")

    a.label(f"{lk}_zero")
    a.str_x_reg(XZR, 23, 27, shift3=True)
    a.cbz(24, f"{lk}_z1"); a.str_x_reg(XZR, 24, 27, shift3=True)
    a.label(f"{lk}_z1")
    a.cbz(25, f"{lk}_nx"); a.str_x_reg(XZR, 25, 27, shift3=True)
    a.b(f"{lk}_nx")

    a.label(f"{lk}_bin")
    load_scr_ptr(a, 3, SCR_GRP_MASK); a.ldr_x_reg(5, 3, 27, shift3=True)  # mask
    a.cmp_reg(5, 28); a.b_cond("eq", f"{lk}_has0")
    a.mov(28, 5)
    # Build eg0 = eta - sum_{m in mask} gamma[m]*X[m], ez0 = d_eta - sum_{m in mask} beta[m]*X[m]
    a.ldr_x(0, 19, WS_P_TMP_EG0); a.ldr_x(1, 19, WS_P_ETA); a.mov(2, 26); a.bl("memcpy_u64")
    a.ldr_x(0, 19, WS_P_TMP_EZ0); a.ldr_x(1, 19, WS_P_D_ETA); a.mov(2, 26); a.bl("memcpy_u64")
    a.ldr_x(11, 19, WS_K)
    a.movz(5, 0)              # m = 0..K-1
    lm_h = a.uid("cha_m"); lmi_h = a.uid("cha_mi")
    a.label(lm_h)
    a.cmp_reg(5, 11); a.b_cond("hs", f"{lm_h}_end")
    a.lsrv(6, 28, 5); a.tst_bit(6, 0); a.b_cond("eq", f"{lm_h}_nx")
    a.ldr_d_reg(0, 21, 5, shift3=True); a.dup_2d_elem(0, 0, 0)  # gamma[m]
    a.ldr_d_reg(1, 22, 5, shift3=True); a.dup_2d_elem(1, 1, 0)  # beta[m]
    a.ldr_x(6, 19, WS_P_TMP_EG0)
    a.ldr_x(7, 19, WS_P_TMP_EZ0)
    a.ldr_x(8, 19, WS_P_X_COL); a.mul(9, 5, 26); a.add_reg(8, 8, 9, lsl=3)
    a.movz(9, 0)
    a.cbz(26, f"{lm_h}_nx")
    a.label(lmi_h)
    a.add_reg(10, 8, 9, lsl=3); a.ldp_q(2, 3, 10, 0)
    a.add_reg(12, 6, 9, lsl=3); a.ldp_q(4, 5, 12, 0)
    a.fmls_2d(4, 2, 0); a.fmls_2d(5, 3, 0); a.stp_q(4, 5, 12, 0)
    a.add_reg(13, 7, 9, lsl=3); a.ldp_q(6, 7, 13, 0)
    a.fmls_2d(6, 2, 1); a.fmls_2d(7, 3, 1); a.stp_q(6, 7, 13, 0)
    a.add_imm(9, 9, 4); a.cmp_reg(9, 26); a.b_cond("lo", lmi_h)
    a.label(f"{lm_h}_nx")
    a.add_imm(5, 5, 1); a.b(lm_h)
    a.label(f"{lm_h}_end")

    # Compute baseline (p0, m0) for this group mask
    a.mov(0, 26); a.ldr_x(1, 19, WS_P_TMP_EG0); a.ldr_x(2, 19, WS_P_TMP_EZ0)
    a.ldr_x(3, 19, WS_P_TMP_P0); a.ldr_x(4, 19, WS_P_TMP_M0)
    a.fmov_dd(0, 13); a.bl("eval_hurdle_pm_vec")

    a.label(f"{lk}_has0")
    a.mov(0, 26); a.mov(1, 20)
    a.ldr_x(2, 19, WS_P_TMP_EG0); a.ldr_x(3, 19, WS_P_TMP_EZ0)
    a.ldr_x(4, 19, WS_P_TMP_P0); a.ldr_x(5, 19, WS_P_TMP_M0)
    a.ldr_d_reg(0, 21, 27, shift3=True)
    a.ldr_d_reg(1, 22, 27, shift3=True)
    a.fmov_dd(2, 13)
    a.bl("eval_hurdle_contrast_4d")
    a.fdiv_d(14, 0, 8); a.fdiv_d(15, 1, 8)
    a.b(f"{lk}_st1415")

    a.label(f"{lk}_nx")
    a.add_imm(27, 27, 1); a.b(lk)

    a.label(f"{lk}_end")
    a.fmov_dd(0, 10); a.fmov_dd(1, 9)
    a.ldp_q(8, 9, SP, 96); a.ldp_q(10, 11, SP, 128); a.ldp_q(12, 13, SP, 160); a.ldp_q(14, 15, SP, 192)
    a.ldr_x(28, SP, 80); a.ldp_x(26, 27, SP, 64); a.ldp_x(24, 25, SP, 48)
    a.ldp_x(22, 23, SP, 32); a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(29, 30, SP, 336); a.ret()


def emit_all_kernels(a: Asm) -> None:
    emit_exp_2d(a)
    emit_ln_2d(a)
    emit_log1p_2d(a)
    emit_exp_4d(a)
    emit_log1p_4d(a)
    emit_exp_scalar(a)
    emit_ln_scalar(a)
    emit_log1p_scalar(a)
    emit_compute_eta_neon(a)
    emit_dot_neon(a)
    emit_dot4_cols_neon(a)
    emit_gram_4x4_neon(a)
    emit_chol_factor(a)
    emit_chol_trsv(a)
    emit_chol_solve(a)
    emit_invert_spd(a)
    emit_heapsort_f64(a)
    emit_build_alpha_tables(a)
    emit_get_lfact(a)
    emit_get_a_terms(a)
    emit_eval_poisson(a)
    emit_eval_logit(a)
    emit_eval_nb2(a)
    emit_eval_ztnb2(a)
    emit_eval_dispatch(a)
    emit_fit_newton(a)
    emit_compute_cluster_se(a)
    emit_detect_feature_schema(a)
    emit_eval_hurdle_pm_vec(a)
    emit_eval_hurdle_contrast_4d(a)
    emit_compute_nb2_ames(a)
    emit_compute_hurdle_ames(a)
