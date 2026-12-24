#!/usr/bin/env python3
"""Emit raw standalone AArch64+NEON Mach-O binary `dist/nbhurdle_arm64` (<= 65,536 B).

Zero libc/libm imports (pure Darwin ARM64 syscalls via SVC #0x80), strict finiteness
guards on inputs & outputs, private anonymous input copy, open-WITHOUT-O_TRUNC +
fstat64 (st_dev, st_ino) aliasing check + ftruncate + checked close.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.aarch64_asm import SP, XZR, Asm, write_macho_arm64
from src.arm64_kernels import (
    SC_BND_NB2,
    SC_BND_ZT,
    SC_BOOT_BND_ZT,
    SC_BOOT_OK,
    SC_CONV_LG,
    SC_CONV_NB2,
    SC_CONV_POIS,
    SC_CONV_ZT,
    SC_GN_LG,
    SC_GN_NB2,
    SC_GN_ZT,
    SC_IT_LG,
    SC_IT_NB2,
    SC_IT_ZT,
    SC_LL_LG,
    SC_LL_NB2,
    SC_LL_POIS,
    SC_LL_ZT,
    SC_MEAN_EY_H,
    SC_MEAN_EY_NB2,
    SC_MEAN_P,
    SC_VUONG_BIC_CL,
    SC_VUONG_BIC_IID,
    SC_VUONG_RAW_CL,
    SC_VUONG_RAW_IID,
    SCR_AME_EXT,
    SCR_AME_H,
    SCR_AME_INT,
    SCR_AME_NB2,
    SCR_B_AME,
    SCR_B_LG,
    SCR_B_NB,
    SCR_B_ZT,
    SCR_BETA_POIS,
    SCR_BOOT_HI,
    SCR_BOOT_LO,
    SCR_BOOT_SE,
    SCR_GAMMA_LG,
    SCR_GRAD,
    SCR_NEGH,
    SCR_PROBE,
    SCR_SCALARS,
    SCR_SE_LG,
    SCR_SE_NB2,
    SCR_SE_ZT,
    SCR_STAT_IN,
    SCR_STAT_OUT,
    SCR_THETA_NB2,
    SCR_THETA_ZT,
    SCR_TMP_PATH,
    SCR_TOTAL_SIZE,
    TABLE_CAP,
    WS_ARENA_SIZE,
    WS_ARGV1,
    WS_ARGV2,
    WS_B,
    WS_CNTFRQ,
    WS_FLAGS,
    WS_G,
    WS_HAS_SINGLETON,
    WS_IN_DEV,
    WS_IN_INO,
    WS_IN_SIZE,
    WS_K,
    WS_N,
    WS_N_PAD,
    WS_N_POS,
    WS_N_POS_PAD,
    WS_NON_SINGLETON_STRATA,
    WS_OUT_BYTES,
    WS_OUT_DOUBLES,
    WS_P_A0,
    WS_P_A1,
    WS_P_A2,
    WS_P_ACTIVE,
    WS_P_BOOT,
    WS_P_CL,
    WS_P_CL_POS,
    WS_P_COL_SORT,
    WS_P_D2_ED,
    WS_P_D2_EE,
    WS_P_D_DELTA,
    WS_P_D_ETA,
    WS_P_DG,
    WS_P_DIFF,
    WS_P_DRAWS,
    WS_P_ETA,
    WS_P_LFACT,
    WS_P_MULT,
    WS_P_OUT_BUF,
    WS_P_POS_IDX,
    WS_P_SCRATCH,
    WS_P_SG,
    WS_P_ST,
    WS_P_ST_CLS,
    WS_P_ST_OFF,
    WS_P_TMP_EG0,
    WS_P_TMP_EZ0,
    WS_P_TMP_M0,
    WS_P_TMP_P0,
    WS_P_W,
    WS_P_W_POS,
    WS_P_WB,
    WS_P_WB_POS,
    WS_P_X_COL,
    WS_P_X_POS_COL,
    WS_P_Y,
    WS_P_Y_INT,
    WS_P_Y_POS,
    WS_P_Y_POS_INT,
    WS_P_Z_BIN,
    WS_RAW_PTR,
    WS_S,
    WS_SEED,
    WS_STATUS,
    WS_SUM_W,
    WS_T_END,
    WS_T_START,
    WS_TCAP,
    WS_Y_MAX,
    add_all_constants,
    add_large_imm,
    emit_all_kernels,
    load_cd,
    load_scr_ptr,
)

# Darwin ARM64 syscalls
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_UNLINK = 10
SYS_GETPID = 20
SYS_MUNMAP = 73
SYS_RENAME = 128
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_STAT64 = 338
SYS_FSTAT64 = 339

NBH1_MAGIC = 0x000000013148424E
NBO1_MAGIC = 0x00000001314F424E
MAX_N = 10_000_000
MAX_K = 64
MAX_B = 2000


def emit_syscall_helpers(a: Asm) -> None:
    """Emit exit_code, read_all, write_all, memcpy_bytes, mmap_anon."""
    # exit_code: x0 = exit status -> never returns
    a.label("sys_exit")
    a.movz(16, SYS_EXIT)
    a.svc(0x80)
    a.b("sys_exit")

    # mmap_anon: x0 = size -> x0 = ptr (or 0 on failure)
    a.label("mmap_anon")
    a.mov(1, 0)               # len
    a.movz(0, 0)              # addr = NULL
    a.movz(2, 3)              # PROT_READ | PROT_WRITE
    a.movz(3, 0x1002)         # MAP_PRIVATE | MAP_ANON
    a.movn(4, 0)              # fd = -1
    a.movz(5, 0)              # offset = 0
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond("cc", "mmap_ok")
    a.movz(0, 0)
    a.label("mmap_ok")
    a.ret()

    # read_all: x0=fd, x1=buf, x2=len -> x0=0 on success, -1 on error
    a.label("read_all")
    a.stp_x_pre(29, 30, SP, -48)
    a.stp_x(20, 21, SP, 16)
    a.str_x(22, SP, 32)
    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2)
    lr = a.uid("ra_lp")
    a.label(lr)
    a.cbz(22, "ra_ok")
    a.mov(0, 20); a.mov(1, 21); a.mov(2, 22)
    a.movz(16, SYS_READ)
    a.svc(0x80)
    a.b_cond("cs", "ra_err")
    a.cbz(0, "ra_err")
    a.add_reg(21, 21, 0)
    a.sub_reg(22, 22, 0)
    a.b(lr)
    a.label("ra_ok")
    a.movz(0, 0)
    a.b("ra_ret")
    a.label("ra_err")
    a.movn(0, 0)
    a.label("ra_ret")
    a.ldr_x(22, SP, 32)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(29, 30, SP, 48)
    a.ret()

    # write_all: x0=fd, x1=buf, x2=len -> x0=0 on success, -1 on error
    a.label("write_all")
    a.stp_x_pre(29, 30, SP, -48)
    a.stp_x(20, 21, SP, 16)
    a.str_x(22, SP, 32)
    a.mov(20, 0); a.mov(21, 1); a.mov(22, 2)
    lw = a.uid("wa_lp")
    a.label(lw)
    a.cbz(22, "wa_ok")
    a.mov(0, 20); a.mov(1, 21); a.mov(2, 22)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.b_cond("cs", "wa_err")
    a.cbz(0, "wa_err")
    a.add_reg(21, 21, 0)
    a.sub_reg(22, 22, 0)
    a.b(lw)
    a.label("wa_ok")
    a.movz(0, 0)
    a.b("wa_ret")
    a.label("wa_err")
    a.movn(0, 0)
    a.label("wa_ret")
    a.ldr_x(22, SP, 32)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(29, 30, SP, 48)
    a.ret()

    # memcpy_u64: x0=dst, x1=src, x2=count_u64
    a.label("memcpy_u64")
    a.movz(3, 0)
    lm = a.uid("mc64")
    a.label(lm)
    a.cmp_reg(3, 2)
    a.b_cond("hs", f"{lm}_end")
    a.ldr_x_reg(4, 1, 3, shift3=True)
    a.str_x_reg(4, 0, 3, shift3=True)
    a.add_imm(3, 3, 1)
    a.b(lm)
    a.label(f"{lm}_end")
    a.ret()

    # memcpy_u32: x0=dst, x1=src, x2=count_u32
    a.label("memcpy_u32")
    a.movz(3, 0)
    lm3 = a.uid("mc32")
    a.label(lm3)
    a.cmp_reg(3, 2)
    a.b_cond("hs", f"{lm3}_end")
    a.ldr_w_reg(4, 1, 3, shift2=True)
    a.str_w_reg(4, 0, 3, shift2=True)
    a.add_imm(3, 3, 1)
    a.b(lm3)
    a.label(f"{lm3}_end")
    a.ret()

    # write_output_safe: atomic output via sibling temp file + rename.
    # 1. stat64(argv2) -> reject if (st_dev, st_ino) aliases input!
    # 2. Build sibling path "<argv2>.tmp.<8-hex-pid>" in SCR_TMP_PATH.
    # 3. open(tmp, O_WRONLY | O_CREAT | O_EXCL, 0644), fstat64 alias check,
    #    write_all, checked close, rename(tmp, argv2). Unlinks tmp on error.
    # Args: x0=out_buf, x1=out_bytes. Returns x0=0 on ok, 6 on error.
    a.label("write_output_safe")
    a.stp_x_pre(29, 30, SP, -48)
    a.stp_x(20, 21, SP, 16)
    a.str_x(22, SP, 32)
    a.mov(20, 0); a.mov(21, 1)

    # Check if argv2 already exists and aliases input (follows symlinks via stat64!)
    a.ldr_x(0, 19, WS_ARGV2)
    load_scr_ptr(a, 1, SCR_STAT_OUT)
    a.movz(16, SYS_STAT64)
    a.svc(0x80)
    a.b_cond("cs", "wos_mkpath")  # ENOENT or error -> proceed to temp creation
    load_scr_ptr(a, 1, SCR_STAT_OUT)
    a.ldr_w(2, 1, 0)          # out st_dev
    a.ldr_x(3, 1, 8)          # out st_ino
    a.ldr_x(4, 19, WS_IN_DEV)
    a.ldr_x(5, 19, WS_IN_INO)
    a.cmp_reg(2, 4); a.b_cond("ne", "wos_mkpath")
    a.cmp_reg(3, 5); a.b_cond("eq", "wos_err")

    # Build sibling temp path in SCR_TMP_PATH: copy argv2 + ".tmp." + 8 hex digits of pid
    a.label("wos_mkpath")
    a.ldr_x(0, 19, WS_ARGV2)
    load_scr_ptr(a, 1, SCR_TMP_PATH)
    a.movz(2, 0)              # len
    lcp_p = a.uid("wos_cp")
    a.label(lcp_p)
    a.cmp_imm(2, 3900); a.b_cond("hs", "wos_err")
    a.add_reg(3, 0, 2); a.ldr_b(4, 3, 0)
    a.cbz(4, f"{lcp_p}_end")
    a.add_reg(5, 1, 2); a.str_b(4, 5, 0)
    a.add_imm(2, 2, 1); a.b(lcp_p)
    a.label(f"{lcp_p}_end")
    a.cbz(2, "wos_err")

    # Append ".tmp."
    a.add_reg(5, 1, 2)
    for idx_ch, ch in enumerate(b".tmp."):
        a.movz(4, ch)
        a.str_b(4, 5, idx_ch)
    a.add_imm(5, 5, 5)

    # getpid() -> x0, emit 8 hex chars
    a.stp_x_pre(5, 6, SP, -16)
    a.movz(16, SYS_GETPID); a.svc(0x80)
    a.ldp_x_post(5, 6, SP, 16)
    a.mov(6, 0)               # pid
    a.movz(7, 0)              # digit idx 0..7
    lhex = a.uid("wos_hx")
    a.label(lhex)
    a.cmp_imm(7, 8); a.b_cond("hs", f"{lhex}_end")
    a.and_lowbits(8, 6, 4)    # nibble
    a.cmp_imm(8, 10); a.b_cond("lo", f"{lhex}_d")
    a.add_imm(8, 8, 87); a.b(f"{lhex}_st")  # 'a' - 10 = 87
    a.label(f"{lhex}_d")
    a.add_imm(8, 8, 48)       # '0' = 48
    a.label(f"{lhex}_st")
    a.add_reg(9, 5, 7); a.str_b(8, 9, 0)
    a.lsr_imm(6, 6, 4)
    a.add_imm(7, 7, 1); a.b(lhex)
    a.label(f"{lhex}_end")
    a.str_b(XZR, 5, 8)        # NUL terminator

    # open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0644) -> 0x0A01
    load_scr_ptr(a, 0, SCR_TMP_PATH)
    a.movz(1, 0x0A01)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond("cs", "wos_err")
    a.mov(22, 0)              # tmp_fd

    # fstat64(tmp_fd) defensive aliasing check
    a.mov(0, 22)
    load_scr_ptr(a, 1, SCR_STAT_OUT)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond("cs", "wos_close_unlink")
    load_scr_ptr(a, 1, SCR_STAT_OUT)
    a.ldr_w(2, 1, 0); a.ldr_x(3, 1, 8)
    a.ldr_x(4, 19, WS_IN_DEV); a.ldr_x(5, 19, WS_IN_INO)
    a.cmp_reg(2, 4); a.b_cond("ne", "wos_wr")
    a.cmp_reg(3, 5); a.b_cond("eq", "wos_close_unlink")

    a.label("wos_wr")
    a.mov(0, 22); a.mov(1, 20); a.mov(2, 21)
    a.bl("write_all")
    a.cbnz(0, "wos_close_unlink")

    # Checked close(tmp_fd)
    a.mov(0, 22)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond("cs", "wos_unlink_err")

    # Atomic rename(tmp_path, argv2)
    load_scr_ptr(a, 0, SCR_TMP_PATH)
    a.ldr_x(1, 19, WS_ARGV2)
    a.movz(16, SYS_RENAME)
    a.svc(0x80)
    a.b_cond("cs", "wos_unlink_err")
    a.movz(0, 0)
    a.b("wos_ret")

    a.label("wos_close_unlink")
    a.mov(0, 22)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.label("wos_unlink_err")
    load_scr_ptr(a, 0, SCR_TMP_PATH)
    a.movz(16, SYS_UNLINK)
    a.svc(0x80)
    a.label("wos_err")
    a.movz(0, 6)
    a.label("wos_ret")
    a.ldr_x(22, SP, 32)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(29, 30, SP, 48)
    a.ret()


def emit_vuong_and_bootstrap(a: Asm) -> None:
    """Emit compute_vuong and run_bootstrap subroutines."""
    # ---- compute_vuong ----
    a.label("compute_vuong")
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

    # Zero D_g (G doubles)
    a.ldr_x(20, 19, WS_N)
    a.ldr_x(21, 19, WS_G)
    a.ldr_x(22, 19, WS_P_DG)
    a.ldr_x(23, 19, WS_P_DIFF)
    a.movz(0, 0)
    lzd = a.uid("vg_zd")
    a.label(lzd)
    a.cmp_reg(0, 21)
    a.b_cond("hs", f"{lzd}_end")
    a.str_x_reg(XZR, 22, 0, shift3=True)
    a.add_imm(0, 0, 1)
    a.b(lzd)
    a.label(f"{lzd}_end")

    # Pass 1: eta = X*beta_nb2, d_eta = X*gamma_lg
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    load_scr_ptr(a, 3, SCR_THETA_NB2); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    load_scr_ptr(a, 3, SCR_GAMMA_LG); a.ldr_x(4, 19, WS_P_D_ETA)
    a.bl("compute_eta_neon")

    # alpha_nb, inv_anb
    a.ldr_x(5, 19, WS_K)
    load_scr_ptr(a, 6, SCR_THETA_NB2)
    a.ldr_d_reg(0, 6, 5, shift3=True)
    a.bl("exp_scalar")
    a.fmov_dd(8, 0)           # d8 = alpha_nb
    a.adr(15, "CONST_BASE"); load_cd(a, 10, "one")
    a.fdiv_d(9, 10, 8)        # d9 = inv_anb
    a.fmov_dd(0, 8)
    a.bl("build_alpha_tables")

    a.movz(24, 0)             # i = 0
    lp1 = a.uid("vg_p1")
    a.label(lp1)
    a.cmp_reg(24, 20)
    a.b_cond("hs", f"{lp1}_end")
    # enb -> d11, mu_nb = exp(enb) -> d12
    a.ldr_x(2, 19, WS_P_ETA); a.ldr_d_reg(11, 2, 24, shift3=True)
    a.fmov_dd(0, 11); a.bl("exp_scalar"); a.fmov_dd(12, 0)
    a.fmul_d(0, 8, 12); a.bl("log1p_scalar"); a.fmov_dd(13, 0)  # L_nb
    a.ldr_x(2, 19, WS_P_Y_INT); a.ldr_w_reg(0, 2, 24, shift2=True)
    a.fmov_dd(0, 8); a.bl("get_a_terms")  # d0 = a0 - lfact
    a.ldr_x(2, 19, WS_P_Y); a.ldr_d_reg(1, 2, 24, shift3=True)  # yi
    a.fmadd_d(0, 1, 11, 0)
    a.fadd_d(2, 1, 9)
    a.fmsub_d(14, 2, 13, 0)   # d14 = ll_nb_i

    # elg -> d11
    a.ldr_x(2, 19, WS_P_D_ETA); a.ldr_d_reg(11, 2, 24, shift3=True)
    a.fabs_d(0, 11); a.fneg_d(0, 0); a.bl("exp_scalar"); a.bl("log1p_scalar")  # d0 = log1p(exp(-|elg|))
    a.ldr_x(2, 19, WS_P_Z_BIN); a.ldr_d_reg(1, 2, 24, shift3=True)
    a.fmul_d(1, 1, 11)
    a.fmov_dx(2, XZR)
    a.fcmp_d(11, 2); a.fcsel_d(2, 11, 2, "ge")
    a.fsub_d(1, 1, 2)
    a.fsub_d(1, 1, 0)         # ll_lg_i
    a.fsub_d(1, 1, 14)        # diff = ll_lg_i - ll_nb_i
    a.str_d_reg(1, 23, 24, shift3=True)
    a.add_imm(24, 24, 1)
    a.b(lp1)
    a.label(f"{lp1}_end")

    # Pass 2: eta = X*beta_zt, add ll_zt_i for y > 0, sum_diff -> d15, accumulate D_g
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_K); a.ldr_x(2, 19, WS_P_X_COL)
    load_scr_ptr(a, 3, SCR_THETA_ZT); a.ldr_x(4, 19, WS_P_ETA)
    a.bl("compute_eta_neon")

    a.ldr_x(5, 19, WS_K)
    load_scr_ptr(a, 6, SCR_THETA_ZT)
    a.ldr_d_reg(0, 6, 5, shift3=True)
    a.bl("exp_scalar")
    a.fmov_dd(8, 0)           # alpha_zt
    a.adr(15, "CONST_BASE"); load_cd(a, 10, "one")
    a.fdiv_d(9, 10, 8)        # inv_azt
    a.fmov_dd(0, 8)
    a.bl("build_alpha_tables")

    a.fmov_dx(15, XZR)        # d15 = sum_diff = 0
    a.movz(24, 0)
    lp2 = a.uid("vg_p2")
    a.label(lp2)
    a.cmp_reg(24, 20)
    a.b_cond("hs", f"{lp2}_end")
    a.ldr_d_reg(14, 23, 24, shift3=True)  # diff[i]
    a.ldr_x(2, 19, WS_P_Y_INT); a.ldr_w_reg(25, 2, 24, shift2=True)
    a.cbz(25, f"{lp2}_acc")

    a.ldr_x(2, 19, WS_P_ETA); a.ldr_d_reg(11, 2, 24, shift3=True)
    a.fmov_dd(0, 11); a.bl("exp_scalar"); a.fmov_dd(12, 0)  # mu_zt
    a.fmul_d(0, 8, 12); a.bl("log1p_scalar"); a.fmov_dd(13, 0)  # L
    a.fmul_d(10, 9, 13)       # u = inv_azt * L
    a.adr(15, "CONST_BASE"); load_cd(a, 1, "c_40")
    a.fcmp_d(10, 1)
    a.b_cond("gt", f"{lp2}_c0")
    a.fneg_d(0, 10); a.bl("exp_scalar"); a.fneg_d(0, 0); a.bl("log1p_scalar"); a.fneg_d(10, 0)
    a.b(f"{lp2}_c1")
    a.label(f"{lp2}_c0")
    a.fmov_dx(10, XZR)
    a.label(f"{lp2}_c1")      # d10 = c_val
    a.mov(0, 25); a.fmov_dd(0, 8); a.bl("get_a_terms")  # d0 = a0 - lfact
    a.ldr_x(2, 19, WS_P_Y); a.ldr_d_reg(1, 2, 24, shift3=True)
    a.fmadd_d(0, 1, 11, 0)
    a.fadd_d(2, 1, 9)
    a.fmsub_d(0, 2, 13, 0)
    a.fadd_d(0, 0, 10)        # ll_zt_i
    a.fadd_d(14, 14, 0)
    a.str_d_reg(14, 23, 24, shift3=True)

    a.label(f"{lp2}_acc")
    a.ldr_x(2, 19, WS_P_W); a.ldr_d_reg(1, 2, 24, shift3=True)
    a.fmul_d(1, 1, 14)        # wd
    a.fadd_d(15, 15, 1)
    a.ldr_x(2, 19, WS_P_CL); a.ldr_w_reg(3, 2, 24, shift2=True)
    a.ldr_d_reg(2, 22, 3, shift3=True)
    a.fadd_d(2, 2, 1)
    a.str_d_reg(2, 22, 3, shift3=True)
    a.add_imm(24, 24, 1)
    a.b(lp2)
    a.label(f"{lp2}_end")

    # dbar = sum_diff / sum_w -> d8; var_iid -> d9
    a.ldr_d(0, 19, WS_SUM_W)
    a.fdiv_d(8, 15, 0)
    a.fmov_dx(9, XZR)
    a.ldr_x(2, 19, WS_P_W)
    a.movz(24, 0)
    lv1 = a.uid("vg_v1")
    a.label(lv1)
    a.cmp_reg(24, 20)
    a.b_cond("hs", f"{lv1}_end")
    a.ldr_d_reg(0, 23, 24, shift3=True)
    a.fsub_d(0, 0, 8)
    a.fmul_d(0, 0, 0)
    a.ldr_d_reg(1, 2, 24, shift3=True)
    a.fmadd_d(9, 1, 0, 9)
    a.add_imm(24, 24, 1)
    a.b(lv1)
    a.label(f"{lv1}_end")

    # D_bar = sum_diff / G -> d10; var_cl -> d11
    a.ucvtf_dx(0, 21)
    a.fdiv_d(10, 15, 0)
    a.fmov_dx(11, XZR)
    a.movz(24, 0)
    lv2 = a.uid("vg_v2")
    a.label(lv2)
    a.cmp_reg(24, 21)
    a.b_cond("hs", f"{lv2}_end")
    a.ldr_d_reg(0, 22, 24, shift3=True)
    a.fsub_d(0, 0, 10)
    a.fmadd_d(11, 0, 0, 11)
    a.add_imm(24, 24, 1)
    a.b(lv2)
    a.label(f"{lv2}_end")
    a.cmp_imm(21, 1)
    a.b_cond("ls", "vg_fin")
    a.ucvtf_dx(0, 21)
    a.sub_imm(1, 21, 1); a.ucvtf_dx(1, 1)
    a.fdiv_d(0, 0, 1)
    a.fmul_d(11, 11, 0)

    a.label("vg_fin")
    # bic_pen = 0.5 * K * ln(N) -> d12
    a.ucvtf_dx(0, 20)
    a.bl("ln_scalar")
    a.ldr_x(1, 19, WS_K); a.ucvtf_dx(1, 1)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "half")
    a.fmul_d(12, 0, 1); a.fmul_d(12, 12, 2)

    # Degenerate variance guard: output NaN instead of dividing by 1e-30!
    load_cd(a, 3, "c_1e_30")
    load_cd(a, 5, "u_qnan")
    load_scr_ptr(a, 4, SCR_SCALARS)
    a.fsub_d(1, 15, 12)       # sum_diff - bic_pen

    a.fcmp_d(9, 3); a.b_cond("le", "vg_iid_nan")
    a.fsqrt_d(9, 9)
    a.fdiv_d(0, 15, 9); a.str_d(0, 4, SC_VUONG_RAW_IID)
    a.fdiv_d(0, 1, 9);  a.str_d(0, 4, SC_VUONG_BIC_IID)
    a.b("vg_chk_cl")
    a.label("vg_iid_nan")
    a.str_d(5, 4, SC_VUONG_RAW_IID)
    a.str_d(5, 4, SC_VUONG_BIC_IID)

    a.label("vg_chk_cl")
    a.cmp_imm(21, 2); a.b_cond("lo", "vg_cl_nan")
    a.fcmp_d(11, 3); a.b_cond("le", "vg_cl_nan")
    a.fsqrt_d(11, 11)
    a.fdiv_d(0, 15, 11); a.str_d(0, 4, SC_VUONG_RAW_CL)
    a.fdiv_d(0, 1, 11);  a.str_d(0, 4, SC_VUONG_BIC_CL)
    a.b("vg_done")
    a.label("vg_cl_nan")
    a.str_d(5, 4, SC_VUONG_RAW_CL)
    a.str_d(5, 4, SC_VUONG_BIC_CL)
    a.label("vg_done")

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

    # ---- run_bootstrap ----
    # Stratified-Cluster Rao-Wu Bootstrap (B replicates, SplitMix64) + percentile CIs
    # Tracks exact boot_bnd_zt (count of retained draws where ZTNB2 ended at dispersion cap)
    # and outputs NaN when B > 0 and (boot_ok < 2 or all strata are singletons).
    a.label("run_bootstrap")
    a.stp_x_pre(29, 30, SP, -128)
    a.stp_x(20, 21, SP, 16)
    a.stp_x(22, 23, SP, 32)
    a.stp_x(24, 25, SP, 48)
    a.stp_x(26, 27, SP, 64)
    a.str_x(28, SP, 80)
    a.stp_q(8, 9, SP, 96)

    a.ldr_x(20, 19, WS_B)
    a.movz(21, 0)             # boot_ok = 0
    load_scr_ptr(a, 4, SCR_SCALARS)
    a.str_x(XZR, 4, SC_BOOT_BND_ZT)
    a.cbz(20, "rb_store_ok")

    a.ldr_x(22, 19, WS_SEED)  # rng state
    a.movz(23, 0)             # b = 0
    lb = a.uid("rb_b")
    ls = a.uid("rb_s")
    lj = a.uid("rb_j")

    a.label(lb)
    a.cmp_reg(23, 20)
    a.b_cond("hs", "rb_summary")

    # Zero mult[0..G-1]
    a.ldr_x(0, 19, WS_P_MULT)
    a.ldr_x(1, 19, WS_G)
    a.movz(2, 0)
    lzm = a.uid("rb_zm")
    a.label(lzm)
    a.cmp_reg(2, 1)
    a.b_cond("hs", f"{lzm}_end")
    a.str_x_reg(XZR, 0, 2, shift3=True)
    a.add_imm(2, 2, 1)
    a.b(lzm)
    a.label(f"{lzm}_end")

    # Draw Rao-Wu cluster multiplicities per stratum s = 0..S-1
    a.ldr_x(3, 19, WS_S)
    a.ldr_x(4, 19, WS_P_ST_OFF)
    a.ldr_x(5, 19, WS_P_ST_CLS)
    a.movz(6, 0)              # s = 0
    a.label(ls)
    a.cmp_reg(6, 3)
    a.b_cond("hs", f"{ls}_end")
    a.ldr_w_reg(7, 4, 6, shift2=True)    # off = st_off[s]
    a.add_imm(8, 6, 1)
    a.ldr_w_reg(8, 4, 8, shift2=True)    # end = st_off[s+1]
    a.sub_reg(9, 8, 7)                   # ns = end - off
    a.cmp_imm(9, 1)
    a.b_cond("hi", f"{ls}_draw")
    # Singleton stratum fallback: mult = 1.0
    a.cbz(9, f"{ls}_next")
    a.adr(15, "CONST_BASE"); load_cd(a, 0, "one")
    a.ldr_w_reg(10, 5, 7, shift2=True)
    a.str_d_reg(0, 0, 10, shift3=True)
    a.b(f"{ls}_next")

    a.label(f"{ls}_draw")
    a.sub_imm(10, 9, 1)       # ms = ns - 1
    a.ucvtf_dx(0, 9); a.ucvtf_dx(1, 10); a.fdiv_d(8, 0, 1)  # d8 = sc = ns / ms
    a.mov_imm64(11, 0x9E3779B97F4A7C15)
    a.mov_imm64(12, 0xBF58476D1CE4E5B9)
    a.mov_imm64(13, 0x94D049BB133111EB)
    a.movz(14, 0)             # j = 0
    a.label(lj)
    a.cmp_reg(14, 10)
    a.b_cond("hs", f"{ls}_next")
    # SplitMix64 next -> x15
    a.add_reg(22, 22, 11)
    a.eor_lsr(15, 22, 22, 30)
    a.mul(15, 15, 12)
    a.eor_lsr(15, 15, 15, 27)
    a.mul(15, 15, 13)
    a.eor_lsr(15, 15, 15, 31)
    # idx = umulh(u64, ns)
    a.umulh(15, 15, 9)
    a.add_reg(15, 7, 15)
    a.ldr_w_reg(15, 5, 15, shift2=True)  # cluster id
    a.ldr_d_reg(0, 0, 15, shift3=True)
    a.fadd_d(0, 0, 8)
    a.str_d_reg(0, 0, 15, shift3=True)
    a.add_imm(14, 14, 1)
    a.b(lj)

    a.label(f"{ls}_next")
    a.add_imm(6, 6, 1)
    a.b(ls)
    a.label(f"{ls}_end")

    # Build wb[0..N-1] and check positive-weight support on both y==0 (d8) and y>0 (d9)
    a.ldr_x(1, 19, WS_N)
    a.ldr_x(2, 19, WS_P_W)
    a.ldr_x(3, 19, WS_P_CL)
    a.ldr_x(4, 19, WS_P_WB)
    a.ldr_x(7, 19, WS_P_Y_INT)
    a.fmov_dx(8, XZR); a.fmov_dx(9, XZR)
    a.movz(5, 0)
    lwb = a.uid("rb_wb")
    a.label(lwb)
    a.cmp_reg(5, 1)
    a.b_cond("hs", f"{lwb}_end")
    a.ldr_w_reg(6, 3, 5, shift2=True)
    a.ldr_d_reg(0, 2, 5, shift3=True)
    a.ldr_d_reg(1, 0, 6, shift3=True)
    a.fmul_d(0, 0, 1)
    a.str_d_reg(0, 4, 5, shift3=True)
    a.ldr_w_reg(6, 7, 5, shift2=True)
    a.cbz(6, f"{lwb}_z0")
    a.fadd_d(9, 9, 0); a.b(f"{lwb}_nx")
    a.label(f"{lwb}_z0")
    a.fadd_d(8, 8, 0)
    a.label(f"{lwb}_nx")
    a.add_imm(5, 5, 1)
    a.b(lwb)
    a.label(f"{lwb}_end")
    # Skip draw if either class has zero effective weight!
    a.fcmp_d0(8); a.b_cond("le", f"{lb}_next")
    a.fcmp_d0(9); a.b_cond("le", f"{lb}_next")

    a.ldr_x(1, 19, WS_N_POS)
    a.ldr_x(2, 19, WS_P_POS_IDX)
    a.ldr_x(3, 19, WS_P_WB_POS)
    a.movz(5, 0)
    lwbp = a.uid("rb_wbp")
    a.label(lwbp)
    a.cmp_reg(5, 1)
    a.b_cond("hs", f"{lwbp}_end")
    a.ldr_w_reg(6, 2, 5, shift2=True)
    a.ldr_d_reg(0, 4, 6, shift3=True)
    a.str_d_reg(0, 3, 5, shift3=True)
    a.add_imm(5, 5, 1)
    a.b(lwbp)
    a.label(f"{lwbp}_end")

    # Warm-start copies from full-sample MLE
    a.ldr_x(24, 19, WS_K)
    a.add_imm(25, 24, 1)      # P = K + 1
    load_scr_ptr(a, 0, SCR_B_NB); load_scr_ptr(a, 1, SCR_THETA_NB2); a.mov(2, 25); a.bl("memcpy_u64")
    load_scr_ptr(a, 0, SCR_B_LG); load_scr_ptr(a, 1, SCR_GAMMA_LG);  a.mov(2, 24); a.bl("memcpy_u64")
    load_scr_ptr(a, 0, SCR_B_ZT); load_scr_ptr(a, 1, SCR_THETA_ZT);  a.mov(2, 25); a.bl("memcpy_u64")

    # Fit NB2, Logit, ZTNB2 with tol=1e-8, max_iter=40
    a.movz(0, 1); a.mov(1, 25); load_scr_ptr(a, 2, SCR_B_NB); a.ldr_x(3, 19, WS_P_WB)
    a.movz(4, 40); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_8")
    a.bl("fit_newton")
    a.mov(26, 0)

    a.movz(0, 2); a.mov(1, 24); load_scr_ptr(a, 2, SCR_B_LG); a.ldr_x(3, 19, WS_P_WB)
    a.movz(4, 40); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_8")
    a.bl("fit_newton")
    a.and_reg(26, 26, 0)

    a.movz(0, 3); a.mov(1, 25); load_scr_ptr(a, 2, SCR_B_ZT); a.ldr_x(3, 19, WS_P_WB_POS)
    a.movz(4, 40); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_8")
    a.bl("fit_newton")
    a.and_reg(26, 26, 0)
    a.mov(27, 2)              # bnd3 (active dispersion boundary on ZTNB2)

    a.cbz(26, f"{lb}_next")

    # Increment SC_BOOT_BND_ZT if ZTNB2 ended on dispersion cap
    a.cbz(27, f"{lb}_nobnd")
    load_scr_ptr(a, 4, SCR_SCALARS)
    a.ldr_x(5, 4, SC_BOOT_BND_ZT); a.add_imm(5, 5, 1); a.str_x(5, 4, SC_BOOT_BND_ZT)
    a.label(f"{lb}_nobnd")

    # Combined Hurdle AME (exact discrete contrasts + combined age!) for bootstrap replicate
    a.ldr_x(0, 19, WS_P_WB)
    load_scr_ptr(a, 1, SCR_B_LG)
    load_scr_ptr(a, 2, SCR_B_ZT)
    load_scr_ptr(a, 3, SCR_B_AME)
    a.movz(4, 0); a.movz(5, 0)
    a.bl("compute_hurdle_ames")

    # Store draw into draws[boot_ok * p_boot]
    a.ldr_x(27, 19, WS_P_BOOT)
    a.ldr_x(28, 19, WS_P_DRAWS)
    a.mul(6, 21, 27)
    a.add_reg(28, 28, 6, lsl=3)
    a.mov(0, 28); load_scr_ptr(a, 1, SCR_B_NB); a.mov(2, 25); a.bl("memcpy_u64")
    a.add_reg(28, 28, 25, lsl=3)
    a.mov(0, 28); load_scr_ptr(a, 1, SCR_B_LG); a.mov(2, 24); a.bl("memcpy_u64")
    a.add_reg(28, 28, 24, lsl=3)
    a.mov(0, 28); load_scr_ptr(a, 1, SCR_B_ZT); a.mov(2, 25); a.bl("memcpy_u64")
    a.add_reg(28, 28, 25, lsl=3)
    a.mov(0, 28); load_scr_ptr(a, 1, SCR_B_AME); a.mov(2, 24); a.bl("memcpy_u64")
    a.add_imm(21, 21, 1)

    a.label(f"{lb}_next")
    a.add_imm(23, 23, 1)
    a.b(lb)

    # Summarize bootstrap draws -> boot_se, boot_ci_lo, boot_ci_hi
    # If boot_ok < 2 OR all strata are singletons -> fill with NaN!
    a.label("rb_summary")
    a.ldr_x(0, 19, WS_NON_SINGLETON_STRATA)
    a.cbz(0, "rb_fill_nan")
    a.cmp_imm(21, 2)
    a.b_cond("hs", "rb_do_sum")

    a.label("rb_fill_nan")
    a.adr(15, "CONST_BASE"); load_cd(a, 0, "u_qnan")
    a.ldr_x(24, 19, WS_P_BOOT)
    load_scr_ptr(a, 1, SCR_BOOT_SE)
    load_scr_ptr(a, 2, SCR_BOOT_LO)
    load_scr_ptr(a, 3, SCR_BOOT_HI)
    a.movz(4, 0)
    lfn = a.uid("rb_fn")
    a.label(lfn); a.cmp_reg(4, 24); a.b_cond("hs", "rb_store_ok")
    a.str_d_reg(0, 1, 4, shift3=True)
    a.str_d_reg(0, 2, 4, shift3=True)
    a.str_d_reg(0, 3, 4, shift3=True)
    a.add_imm(4, 4, 1); a.b(lfn)

    a.label("rb_do_sum")

    a.ldr_x(24, 19, WS_P_BOOT)
    a.ldr_x(25, 19, WS_P_DRAWS)
    a.ldr_x(26, 19, WS_P_COL_SORT)
    a.movz(27, 0)             # j = 0
    lsj = a.uid("rb_sj")
    lsb = a.uid("rb_sb")
    lsv = a.uid("rb_sv")

    a.label(lsj)
    a.cmp_reg(27, 24)
    a.b_cond("hs", "rb_store_ok")
    a.fmov_dx(8, XZR)         # mean sum
    a.movz(28, 0)             # b = 0
    a.label(lsb)
    a.cmp_reg(28, 21)
    a.b_cond("hs", f"{lsb}_end")
    a.mul(0, 28, 24); a.add_reg(0, 0, 27)
    a.ldr_d_reg(0, 25, 0, shift3=True)
    a.str_d_reg(0, 26, 28, shift3=True)
    a.fadd_d(8, 8, 0)
    a.add_imm(28, 28, 1)
    a.b(lsb)
    a.label(f"{lsb}_end")

    a.ucvtf_dx(0, 21)
    a.fdiv_d(8, 8, 0)         # mean
    a.fmov_dx(9, XZR)         # ss
    a.movz(28, 0)
    a.label(lsv)
    a.cmp_reg(28, 21)
    a.b_cond("hs", f"{lsv}_end")
    a.ldr_d_reg(0, 26, 28, shift3=True)
    a.fsub_d(0, 0, 8)
    a.fmadd_d(9, 0, 0, 9)
    a.add_imm(28, 28, 1)
    a.b(lsv)
    a.label(f"{lsv}_end")

    a.sub_imm(0, 21, 1); a.ucvtf_dx(0, 0)
    a.fdiv_d(9, 9, 0); a.fsqrt_d(9, 9)
    load_scr_ptr(a, 1, SCR_BOOT_SE)
    a.str_d_reg(9, 1, 27, shift3=True)

    # Sort col_sort[0..boot_ok-1]
    a.mov(0, 26); a.mov(1, 21)
    a.bl("heapsort_f64")

    # Interpolated 2.5% and 97.5% quantiles
    a.sub_imm(1, 21, 1); a.ucvtf_dx(1, 1)  # d1 = boot_ok - 1
    a.adr(15, "CONST_BASE")
    for cname, scr_dest in [("c_0p025", SCR_BOOT_LO), ("c_0p975", SCR_BOOT_HI)]:
        load_cd(a, 2, cname)
        a.fmul_d(2, 2, 1)     # pos
        a.fcvtzs_xd(3, 2)     # idx = floor(pos)
        a.ucvtf_dx(3, 3)
        a.fsub_d(4, 2, 3)     # frac
        load_cd(a, 5, "one")
        a.fsub_d(5, 5, 4)     # 1 - frac
        a.ldr_d_reg(6, 26, 3, shift3=True)
        a.add_imm(4, 3, 1)
        a.cmp_reg(4, 21)
        a.csel(4, 4, 3, "lo")
        a.ldr_d_reg(7, 26, 4, shift3=True)
        a.fmul_d(6, 6, 5)
        a.fmadd_d(6, 7, 4, 6)
        load_scr_ptr(a, 5, scr_dest)
        a.str_d_reg(6, 5, 27, shift3=True)

    a.add_imm(27, 27, 1)
    a.b(lsj)

    a.label("rb_store_ok")
    load_scr_ptr(a, 4, SCR_SCALARS)
    a.str_x(21, 4, SC_BOOT_OK)

    a.ldp_q(8, 9, SP, 96)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x(22, 23, SP, 32)
    a.ldp_x(24, 25, SP, 48)
    a.ldp_x(26, 27, SP, 64)
    a.ldr_x(28, SP, 80)
    a.ldp_x_post(29, 30, SP, 128)
    a.ret()


def emit_main(a: Asm) -> None:
    """Entry point _main(argc=x0, argv=x1)."""
    a.label("_main")
    # Save argc, argv in x20, x21
    a.cmp_imm(0, 3)
    a.b_cond("eq", "args_ok")
    a.movz(0, 2); a.b("sys_exit")

    a.label("args_ok")
    a.ldr_x(20, 1, 8)         # argv[1]
    a.ldr_x(21, 1, 16)        # argv[2]

    # Allocate initial control block + fixed scratch (0x44000 bytes, zeroed)
    a.mov_imm64(0, 0x1000 + SCR_TOTAL_SIZE)
    a.bl("mmap_anon")
    a.cbnz(0, "ws_ok")
    a.movz(0, 8); a.b("sys_exit")

    a.label("ws_ok")
    a.mov(19, 0)              # x19 = WS* (global!)
    a.str_x(20, 19, WS_ARGV1)
    a.str_x(21, 19, WS_ARGV2)
    add_large_imm(a, 1, 19, 0x1000)
    a.str_x(1, 19, WS_P_SCRATCH)

    # open(argv[1], O_RDONLY, 0)
    a.mov(0, 20); a.movz(1, 0); a.movz(2, 0)
    a.movz(16, SYS_OPEN); a.svc(0x80)
    a.b_cond("cc", "in_open_ok")
    a.movz(0, 3); a.b("sys_exit")

    a.label("in_open_ok")
    a.mov(22, 0)              # in_fd
    a.mov(0, 22)
    load_scr_ptr(a, 1, SCR_STAT_IN)
    a.movz(16, SYS_FSTAT64); a.svc(0x80)
    a.b_cond("cs", "err_in3")

    # Verify S_ISREG and size >= 64
    load_scr_ptr(a, 1, SCR_STAT_IN)
    a.ldr_w(2, 1, 0); a.str_x(2, 19, WS_IN_DEV)
    a.ldr_h(3, 1, 4)          # st_mode
    a.movz(4, 0xF000); a.and_reg(3, 3, 4)
    a.movz(4, 0x8000); a.cmp_reg(3, 4)
    a.b_cond("ne", "err_in3")
    a.ldr_x(2, 1, 8); a.str_x(2, 19, WS_IN_INO)
    a.ldr_x(23, 1, 96)        # fsize
    a.cmp_imm(23, 64)
    a.b_cond("lo", "err_in3")
    a.str_x(23, 19, WS_IN_SIZE)

    # Read 64-byte header FIRST into SCR_PROBE before allocating full file!
    a.mov(0, 22); load_scr_ptr(a, 1, SCR_PROBE); a.movz(2, 64)
    a.bl("read_all")
    a.cbz(0, "hdr_parse")
    a.b("err_in3")

    a.label("err_in3")
    a.mov(0, 22); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, 3); a.b("sys_exit")

    a.label("err_in4")
    a.mov(0, 22); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, 4); a.b("sys_exit")

    # Parse and strictly validate 64-byte NBH1 header (reject reserved flag bits!)
    a.label("hdr_parse")
    load_scr_ptr(a, 24, SCR_PROBE)
    a.ldr_x(0, 24, 0)
    a.mov_imm64(1, NBH1_MAGIC)
    a.cmp_reg(0, 1)
    a.b_cond("ne", "err_in4")

    a.ldr_x(1, 24, 8);  a.str_x(1, 19, WS_N)
    a.ldr_x(2, 24, 16); a.str_x(2, 19, WS_K)
    a.ldr_x(3, 24, 24); a.str_x(3, 19, WS_G)
    a.ldr_x(4, 24, 32); a.str_x(4, 19, WS_S)
    a.ldr_x(5, 24, 40); a.str_x(5, 19, WS_B)
    a.ldr_x(6, 24, 48); a.str_x(6, 19, WS_SEED)
    a.ldr_x(7, 24, 56); a.str_x(7, 19, WS_FLAGS)
    # Reject any reserved flag bits (only flags in {0, 1, 2} allowed!)
    a.cmp_imm(7, 2)
    a.b_cond("hi", "err_in4")
    a.mov(8, 7)               # mode = flags (0, 1, or 2)

    # Validate header dimensions & expected fsize BEFORE allocating full file buffer!
    a.cmp_imm(8, 2)
    a.b_cond("ne", "chk_hdr_01_pre")
    a.cbz(1, "err_in4")
    a.mov_imm64(9, MAX_N); a.cmp_reg(1, 9); a.b_cond("hi", "err_in4")
    # Mode 2 requires K=G=S=B=0
    a.orr_reg(9, 2, 3); a.orr_reg(9, 9, 4); a.orr_reg(9, 9, 5)
    a.cbnz(9, "err_in4")
    a.lsl_imm(9, 1, 3); a.add_imm(9, 9, 64)
    a.cmp_reg(23, 9); a.b_cond("ne", "err_in4")
    a.b("read_body")

    a.label("chk_hdr_01_pre")
    a.cbz(1, "err_in4"); a.mov_imm64(9, MAX_N); a.cmp_reg(1, 9); a.b_cond("hi", "err_in4")
    a.cbz(2, "err_in4"); a.cmp_imm(2, MAX_K); a.b_cond("hi", "err_in4")
    a.cbz(3, "err_in4"); a.cmp_reg(3, 1); a.b_cond("hi", "err_in4")
    a.cbz(4, "err_in4"); a.cmp_reg(4, 3); a.b_cond("hi", "err_in4")
    a.movz(9, MAX_B); a.cmp_reg(5, 9); a.b_cond("hi", "err_in4")

    # Expected size = 64 + 20*N + 4*G + 8*K*N + (mode==1 ? (3*K+2)*8 : 0)
    a.movz(9, 20); a.mul(10, 1, 9)
    a.add_imm(10, 10, 64)
    a.add_reg(10, 10, 3, lsl=2)
    a.mul(11, 2, 1)
    a.add_reg(10, 10, 11, lsl=3)
    a.cmp_imm(8, 1)
    a.b_cond("ne", "chk_sz_pre")
    a.movz(12, 3); a.mul(12, 2, 12); a.add_imm(12, 12, 2)
    a.add_reg(10, 10, 12, lsl=3)
    a.label("chk_sz_pre")
    a.cmp_reg(23, 10)
    a.b_cond("ne", "err_in3")

    # Private anonymous copy of validated input file (ZERO file-backed mmap TOCTOU!)
    a.label("read_body")
    a.mov(0, 23)
    a.bl("mmap_anon")
    a.cbnz(0, "raw_ok")
    a.mov(0, 22); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, 8); a.b("sys_exit")

    a.label("raw_ok")
    a.mov(24, 0)
    a.str_x(24, 19, WS_RAW_PTR)
    # Copy 64-byte header from SCR_PROBE into raw_buf[0..63]
    a.mov(0, 24); load_scr_ptr(a, 1, SCR_PROBE); a.movz(2, 8); a.bl("memcpy_u64")
    # Read remaining fsize - 64 bytes into raw_buf + 64
    a.mov(0, 22); a.add_imm(1, 24, 64); a.sub_imm(2, 23, 64)
    a.bl("read_all")
    a.mov(25, 0)
    a.mov(0, 22); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.cbz(25, "dispatch_mode")
    a.movz(0, 3); a.b("sys_exit")

    a.label("dispatch_mode")
    a.ldr_x(1, 19, WS_N); a.ldr_x(2, 19, WS_K); a.ldr_x(3, 19, WS_G)
    a.ldr_x(4, 19, WS_S); a.ldr_x(5, 19, WS_B); a.ldr_x(8, 19, WS_FLAGS)

    # ---- MODE 2: Transcendental ULP probe directly on shipped exp_2d / ln_2d ----
    a.cmp_imm(8, 2)
    a.b_cond("ne", "check_hdr_01")

    # Allocate output buffer 64 + 16*N
    a.lsl_imm(25, 1, 4); a.add_imm(25, 25, 64)
    a.mov(0, 25); a.bl("mmap_anon")
    a.cbnz(0, "m2_ok"); a.movz(0, 8); a.b("sys_exit")
    a.label("m2_ok")
    a.mov(26, 0)              # out_buf
    a.add_imm(27, 24, 64)     # in_x
    a.add_imm(28, 26, 64)     # exp_out
    a.ldr_x(20, 19, WS_N)     # N
    a.add_reg(21, 28, 20, lsl=3)  # ln_out

    a.mrs_cntfrq(22)
    a.mrs_cntvct(23)
    a.movz(10, 0)             # i = 0
    m2_lp = a.uid("m2_v")
    m2_tail = a.uid("m2_t")
    a.label(m2_lp)
    a.add_imm(11, 10, 2)
    a.cmp_reg(11, 20)
    a.b_cond("hi", m2_tail)
    a.add_reg(12, 27, 10, lsl=3)
    a.ldr_q(0, 12, 0)
    a.bl("exp_2d")
    a.add_reg(13, 28, 10, lsl=3); a.str_q(0, 13, 0)
    a.add_reg(12, 27, 10, lsl=3)
    a.ldr_q(0, 12, 0)
    a.bl("ln_2d")
    a.add_reg(13, 21, 10, lsl=3); a.str_q(0, 13, 0)
    a.add_imm(10, 10, 2)
    a.b(m2_lp)
    a.label(m2_tail)
    a.cmp_reg(10, 20)
    a.b_cond("hs", "m2_done")
    a.ldr_d_reg(0, 27, 10, shift3=True); a.bl("exp_scalar"); a.str_d_reg(0, 28, 10, shift3=True)
    a.ldr_d_reg(0, 27, 10, shift3=True); a.bl("ln_scalar");  a.str_d_reg(0, 21, 10, shift3=True)

    a.label("m2_done")
    a.mrs_cntvct(24)
    a.sub_reg(24, 24, 23)     # elapsed_ticks
    a.mov_imm64(0, NBO1_MAGIC); a.str_x(0, 26, 0)
    a.movz(0, 2); a.str_x(0, 26, 8)
    a.str_x(20, 26, 16)
    a.str_x(XZR, 26, 24); a.str_x(XZR, 26, 32)
    a.str_x(24, 26, 40); a.str_x(22, 26, 48); a.str_x(XZR, 26, 56)
    a.mov(0, 26); a.mov(1, 25); a.bl("write_output_safe")
    a.b("sys_exit")

    # ---- MODE 0 / 1 Input Pointers ----
    a.label("check_hdr_01")

    # Input data pointers in raw_buf (x24)
    # y_in = x24+64, w_in = y_in+8N, cl_in = w_in+8N, st_in = cl_in+4N, X_in = st_in+4G
    a.add_imm(20, 24, 64)               # y_in
    a.add_reg(21, 20, 1, lsl=3)         # w_in
    a.add_reg(22, 21, 1, lsl=3)         # cl_in
    a.add_reg(25, 22, 1, lsl=2)         # st_in
    a.add_reg(26, 25, 3, lsl=2)         # X_in

    # Strict input validation (NaN/Inf 0x7FF, y>=0 integer <=1e7, w>=0 sum>0, cl<G, st<S, X finite)
    a.adr(15, "CONST_BASE")
    load_cd(a, 7, "c_1e7")
    a.fmov_dx(8, XZR)         # sum_w = 0
    a.movz(27, 0)             # n_pos = 0
    a.movz(28, 0)             # y_max = 0
    a.movz(10, 0)             # i = 0
    lv_i = a.uid("val_i")
    a.label(lv_i)
    a.cmp_reg(10, 1)
    a.b_cond("hs", f"{lv_i}_end")
    # Check y[i]
    a.ldr_d_reg(0, 20, 10, shift3=True)
    a.fmov_xd(11, 0); a.ubfx(12, 11, 52, 11); a.cmp_imm(12, 0x7FF); a.b_cond("eq", "err5")
    a.fcmp_d0(0); a.b_cond("lt", "err5")
    a.fcmp_d(0, 7); a.b_cond("gt", "err5")
    a.frintm_d(1, 0); a.fcmp_d(0, 1); a.b_cond("ne", "err5")
    a.fcvtzs_xd(12, 0)
    a.cbz(12, f"{lv_i}_w")
    a.add_imm(27, 27, 1)
    a.cmp_reg(12, 28); a.csel(28, 12, 28, "hi")
    a.label(f"{lv_i}_w")
    a.ldr_d_reg(0, 21, 10, shift3=True)
    a.fmov_xd(11, 0); a.ubfx(12, 11, 52, 11); a.cmp_imm(12, 0x7FF); a.b_cond("eq", "err5")
    a.fcmp_d0(0); a.b_cond("lt", "err5")
    a.fadd_d(8, 8, 0)
    a.ldr_w_reg(11, 22, 10, shift2=True)
    a.cmp_reg(11, 3); a.b_cond("hs", "err5")
    a.add_imm(10, 10, 1)
    a.b(lv_i)
    a.label(f"{lv_i}_end")

    # Check sum_w finite & > 0, and 0 < n_pos < N
    a.fmov_xd(11, 8); a.ubfx(12, 11, 52, 11); a.cmp_imm(12, 0x7FF); a.b_cond("eq", "err5")
    a.fcmp_d0(8); a.b_cond("le", "err5")
    a.cbz(27, "err5")
    a.cmp_reg(27, 1); a.b_cond("hs", "err5")
    a.str_d(8, 19, WS_SUM_W)
    a.str_x(27, 19, WS_N_POS)
    a.str_x(28, 19, WS_Y_MAX)

    # Check stratum_of_cluster < S
    a.movz(10, 0)
    lv_s = a.uid("val_s")
    a.label(lv_s)
    a.cmp_reg(10, 3); a.b_cond("hs", f"{lv_s}_end")
    a.ldr_w_reg(11, 25, 10, shift2=True)
    a.cmp_reg(11, 4); a.b_cond("hs", "err5")
    a.add_imm(10, 10, 1); a.b(lv_s)
    a.label(f"{lv_s}_end")

    # Check X_in finite (K*N doubles)
    a.mul(13, 2, 1)
    a.movz(10, 0)
    lv_x = a.uid("val_x")
    a.label(lv_x)
    a.cmp_reg(10, 13); a.b_cond("hs", f"{lv_x}_end")
    a.ldr_x_reg(11, 26, 10, shift3=True)
    a.ubfx(12, 11, 52, 11); a.cmp_imm(12, 0x7FF); a.b_cond("eq", "err5")
    a.add_imm(10, 10, 1); a.b(lv_x)
    a.label(f"{lv_x}_end")

    # If mode==1, check probe finite (3*K+2 doubles) and copy to SCR_PROBE
    a.ldr_x(8, 19, WS_FLAGS); a.and_lowbits(8, 8, 4)
    a.cmp_imm(8, 1); a.b_cond("ne", "alloc_arena")
    a.add_reg(9, 26, 13, lsl=3)         # probe_in
    a.movz(12, 3); a.mul(12, 2, 12); a.add_imm(12, 12, 2)
    load_scr_ptr(a, 14, SCR_PROBE)
    a.movz(10, 0)
    lv_p = a.uid("val_p")
    a.label(lv_p)
    a.cmp_reg(10, 12); a.b_cond("hs", "alloc_arena")
    a.ldr_x_reg(11, 9, 10, shift3=True)
    a.ubfx(15, 11, 52, 11); a.cmp_imm(15, 0x7FF); a.b_cond("eq", "err5")
    a.str_x_reg(11, 14, 10, shift3=True)
    a.add_imm(10, 10, 1); a.b(lv_p)

    # ---- Allocate Single Aligned Data Arena ----
    a.label("alloc_arena")
    # N_pad = (N+7)&~7, N_pos_pad = (N_pos+7)&~7, tcap = min(y_max, TABLE_CAP)+1, p_boot = 4*K+2
    a.ldr_x(1, 19, WS_N); a.add_imm(0, 1, 7); a.bic_lowbits(0, 0, 3); a.str_x(0, 19, WS_N_PAD)
    a.ldr_x(1, 19, WS_N_POS); a.add_imm(0, 1, 7); a.bic_lowbits(0, 0, 3); a.str_x(0, 19, WS_N_POS_PAD)
    a.ldr_x(0, 19, WS_Y_MAX); a.mov_imm64(1, TABLE_CAP)
    a.cmp_reg(0, 1); a.csel(0, 0, 1, "lo"); a.add_imm(0, 0, 1); a.str_x(0, 19, WS_TCAP)
    a.ldr_x(2, 19, WS_K); a.lsl_imm(0, 2, 2); a.add_imm(0, 0, 2); a.str_x(0, 19, WS_P_BOOT)

    # Compute out_doubles & out_bytes
    a.ldr_x(8, 19, WS_FLAGS); a.and_lowbits(8, 8, 4)
    a.cmp_imm(8, 1); a.b_cond("eq", "sz_out_m1")
    a.movz(0, 23); a.mul(0, 2, 0); a.add_imm(0, 0, 34)
    a.b("sz_out_st")
    a.label("sz_out_m1")
    a.movz(0, 3); a.mul(0, 2, 0); a.add_imm(0, 0, 5)
    a.label("sz_out_st")
    a.str_x(0, 19, WS_OUT_DOUBLES)
    a.lsl_imm(0, 0, 3); a.add_imm(0, 0, 64); a.str_x(0, 19, WS_OUT_BYTES)

    # Bump-size every dynamic array (64-byte aligned each)
    # x10 = running offset
    def bump(ws_ptr_off: int, size_reg: int) -> None:
        a.str_x(10, 19, ws_ptr_off)  # temporarily stores offset; later add arena base!
        a.add_reg(10, 10, size_reg)
        a.add_imm(10, 10, 63)
        a.bic_lowbits(10, 10, 6)

    a.movz(10, 0)
    a.ldr_x(11, 19, WS_N_PAD); a.lsl_imm(12, 11, 3)      # Np * 8
    a.lsl_imm(13, 11, 2)                                  # Np * 4
    a.ldr_x(14, 19, WS_N_POS_PAD); a.lsl_imm(15, 14, 3)  # Npos_p * 8
    a.lsl_imm(16, 14, 2)                                  # Npos_p * 4

    for off in (
        WS_P_Y, WS_P_W, WS_P_Z_BIN, WS_P_ETA, WS_P_D_ETA, WS_P_D_DELTA,
        WS_P_D2_EE, WS_P_D2_ED, WS_P_WB, WS_P_DIFF,
        WS_P_TMP_EG0, WS_P_TMP_EZ0, WS_P_TMP_P0, WS_P_TMP_M0,
    ):
        bump(off, 12)
    for off in (WS_P_Y_INT, WS_P_CL):
        bump(off, 13)
    for off in (WS_P_Y_POS, WS_P_W_POS, WS_P_WB_POS):
        bump(off, 15)
    for off in (WS_P_Y_POS_INT, WS_P_CL_POS, WS_P_POS_IDX):
        bump(off, 16)

    a.ldr_x(2, 19, WS_K)
    a.mul(17, 2, 12); bump(WS_P_X_COL, 17)
    a.mul(17, 2, 15); bump(WS_P_X_POS_COL, 17)

    a.ldr_x(17, 19, WS_TCAP); a.lsl_imm(17, 17, 3)
    for off in (WS_P_LFACT, WS_P_A0, WS_P_A1, WS_P_A2):
        bump(off, 17)

    a.ldr_x(3, 19, WS_G)
    a.lsl_imm(17, 3, 2); bump(WS_P_ST, 17); bump(WS_P_ST_CLS, 17)
    a.lsl_imm(17, 3, 3); bump(WS_P_MULT, 17); bump(WS_P_DG, 17)
    bump(WS_P_ACTIVE, 3)
    a.add_imm(17, 2, 1); a.mul(17, 3, 17); a.lsl_imm(17, 17, 3); bump(WS_P_SG, 17)

    a.ldr_x(4, 19, WS_S); a.add_imm(17, 4, 1); a.lsl_imm(17, 17, 2); bump(WS_P_ST_OFF, 17)

    a.ldr_x(5, 19, WS_B); a.add_imm(5, 5, 1)  # >= 1
    a.ldr_x(6, 19, WS_P_BOOT); a.mul(17, 5, 6); a.lsl_imm(17, 17, 3); bump(WS_P_DRAWS, 17)
    a.lsl_imm(17, 5, 3); bump(WS_P_COL_SORT, 17)

    a.ldr_x(17, 19, WS_OUT_BYTES); bump(WS_P_OUT_BUF, 17)

    a.str_x(10, 19, WS_ARENA_SIZE)
    a.mov(0, 10); a.bl("mmap_anon")
    a.cbnz(0, "arena_ok")
    a.movz(0, 8); a.b("sys_exit")

    a.label("arena_ok")
    # Convert stored offsets into pointers by adding arena base (x0)
    all_ptrs = [
        WS_P_Y, WS_P_W, WS_P_Z_BIN, WS_P_ETA, WS_P_D_ETA, WS_P_D_DELTA, WS_P_D2_EE, WS_P_D2_ED,
        WS_P_WB, WS_P_DIFF, WS_P_TMP_EG0, WS_P_TMP_EZ0, WS_P_TMP_P0, WS_P_TMP_M0,
        WS_P_Y_INT, WS_P_CL, WS_P_Y_POS, WS_P_W_POS, WS_P_WB_POS,
        WS_P_Y_POS_INT, WS_P_CL_POS, WS_P_POS_IDX, WS_P_X_COL, WS_P_X_POS_COL,
        WS_P_LFACT, WS_P_A0, WS_P_A1, WS_P_A2, WS_P_ST, WS_P_ST_CLS, WS_P_MULT, WS_P_DG,
        WS_P_ACTIVE, WS_P_SG, WS_P_ST_OFF, WS_P_DRAWS, WS_P_COL_SORT, WS_P_OUT_BUF,
    ]
    for off in all_ptrs:
        a.ldr_x(1, 19, off)
        a.add_reg(1, 1, 0)
        a.str_x(1, 19, off)

    # Copy validated input arrays into aligned zero-padded private arena
    a.ldr_x(0, 19, WS_P_Y); a.mov(1, 20); a.ldr_x(2, 19, WS_N); a.bl("memcpy_u64")
    a.ldr_x(0, 19, WS_P_W); a.mov(1, 21); a.ldr_x(2, 19, WS_N); a.bl("memcpy_u64")
    a.ldr_x(0, 19, WS_P_CL); a.mov(1, 22); a.ldr_x(2, 19, WS_N); a.bl("memcpy_u32")
    a.ldr_x(0, 19, WS_P_ST); a.mov(1, 25); a.ldr_x(2, 19, WS_G); a.bl("memcpy_u32")

    # Copy X_in (K columns of N doubles) into X_col (K columns of N_pad doubles)
    a.ldr_x(27, 19, WS_K); a.ldr_x(28, 19, WS_N); a.ldr_x(23, 19, WS_N_PAD)
    a.movz(20, 0)
    lx_cp = a.uid("cp_x")
    a.label(lx_cp)
    a.cmp_reg(20, 27); a.b_cond("hs", f"{lx_cp}_end")
    a.ldr_x(0, 19, WS_P_X_COL); a.mul(1, 20, 23); a.add_reg(0, 0, 1, lsl=3)
    a.mul(1, 20, 28); a.add_reg(1, 26, 1, lsl=3)
    a.mov(2, 28)
    a.bl("memcpy_u64")
    a.add_imm(20, 20, 1); a.b(lx_cp)
    a.label(f"{lx_cp}_end")

    # munmap raw_buf now that private aligned copies exist!
    a.ldr_x(0, 19, WS_RAW_PTR); a.ldr_x(1, 19, WS_IN_SIZE)
    a.movz(16, SYS_MUNMAP); a.svc(0x80)

    # Populate y_int, z_bin, positive subsample arrays (y_pos, y_pos_int, w_pos, cl_pos, pos_idx)
    a.ldr_x(20, 19, WS_N)
    a.ldr_x(21, 19, WS_P_Y)
    a.ldr_x(22, 19, WS_P_Y_INT)
    a.ldr_x(23, 19, WS_P_Z_BIN)
    a.ldr_x(24, 19, WS_P_W)
    a.ldr_x(25, 19, WS_P_CL)
    a.adr(15, "CONST_BASE"); load_cd(a, 7, "one")
    a.movz(0, 0)              # i = 0
    a.movz(1, 0)              # pi = 0
    lp_pos = a.uid("mk_pos")
    a.label(lp_pos)
    a.cmp_reg(0, 20); a.b_cond("hs", f"{lp_pos}_end")
    a.ldr_d_reg(0, 21, 0, shift3=True)
    a.fcvtzs_xd(2, 0)
    a.str_w_reg(2, 22, 0, shift2=True)
    a.cbz(2, f"{lp_pos}_nx")
    a.str_d_reg(7, 23, 0, shift3=True)
    a.ldr_x(3, 19, WS_P_Y_POS);     a.str_d_reg(0, 3, 1, shift3=True)
    a.ldr_x(3, 19, WS_P_Y_POS_INT); a.str_w_reg(2, 3, 1, shift2=True)
    a.ldr_d_reg(4, 24, 0, shift3=True)
    a.ldr_x(3, 19, WS_P_W_POS);     a.str_d_reg(4, 3, 1, shift3=True)
    a.ldr_w_reg(5, 25, 0, shift2=True)
    a.ldr_x(3, 19, WS_P_CL_POS);    a.str_w_reg(5, 3, 1, shift2=True)
    a.ldr_x(3, 19, WS_P_POS_IDX);   a.str_w_reg(0, 3, 1, shift2=True)
    a.add_imm(1, 1, 1)
    a.label(f"{lp_pos}_nx")
    a.add_imm(0, 0, 1); a.b(lp_pos)
    a.label(f"{lp_pos}_end")

    # Compact X_pos_col
    a.ldr_x(20, 19, WS_K); a.ldr_x(21, 19, WS_N_POS)
    a.ldr_x(22, 19, WS_N_PAD); a.ldr_x(23, 19, WS_N_POS_PAD)
    a.ldr_x(24, 19, WS_P_POS_IDX)
    a.movz(0, 0)              # k = 0
    lxp_k = a.uid("xpk"); lxp_j = a.uid("xpj")
    a.label(lxp_k)
    a.cmp_reg(0, 20); a.b_cond("hs", f"{lxp_k}_end")
    a.ldr_x(1, 19, WS_P_X_COL); a.mul(2, 0, 22); a.add_reg(1, 1, 2, lsl=3)
    a.ldr_x(3, 19, WS_P_X_POS_COL); a.mul(2, 0, 23); a.add_reg(3, 3, 2, lsl=3)
    a.movz(4, 0)
    a.label(lxp_j)
    a.cmp_reg(4, 21); a.b_cond("hs", f"{lxp_k}_nx")
    a.ldr_w_reg(5, 24, 4, shift2=True)
    a.ldr_d_reg(0, 1, 5, shift3=True)
    a.str_d_reg(0, 3, 4, shift3=True)
    a.add_imm(4, 4, 1); a.b(lxp_j)
    a.label(f"{lxp_k}_nx")
    a.add_imm(0, 0, 1); a.b(lxp_k)
    a.label(f"{lxp_k}_end")

    # Precompute lfact[0..tcap-1]
    a.ldr_x(20, 19, WS_TCAP); a.ldr_x(21, 19, WS_P_LFACT)
    a.str_x(XZR, 21, 0)
    a.fmov_dx(8, XZR)
    a.movz(22, 1)
    llf = a.uid("mk_lf")
    a.label(llf)
    a.cmp_reg(22, 20); a.b_cond("hs", f"{llf}_end")
    a.ucvtf_dx(0, 22); a.bl("ln_scalar")
    a.fadd_d(8, 8, 0)
    a.str_d_reg(8, 21, 22, shift3=True)
    a.add_imm(22, 22, 1); a.b(llf)
    a.label(f"{llf}_end")

    # Build strata CSR (st_off, st_cls) using WS_P_ACTIVE/SCR_COL? Use WS_P_SG as temp cur[S]!
    a.ldr_x(20, 19, WS_G); a.ldr_x(21, 19, WS_S)
    a.ldr_x(22, 19, WS_P_ST); a.ldr_x(23, 19, WS_P_ST_OFF); a.ldr_x(24, 19, WS_P_ST_CLS)
    a.movz(0, 0)
    lsc1 = a.uid("csr1")
    a.label(lsc1)
    a.cmp_reg(0, 20); a.b_cond("hs", f"{lsc1}_end")
    a.ldr_w_reg(1, 22, 0, shift2=True); a.add_imm(1, 1, 1)
    a.ldr_w_reg(2, 23, 1, shift2=True); a.add_imm(2, 2, 1); a.str_w_reg(2, 23, 1, shift2=True)
    a.add_imm(0, 0, 1); a.b(lsc1)
    a.label(f"{lsc1}_end")

    a.movz(0, 0)
    lsc2 = a.uid("csr2")
    a.label(lsc2)
    a.cmp_reg(0, 21); a.b_cond("hs", f"{lsc2}_end")
    a.ldr_w_reg(1, 23, 0, shift2=True); a.add_imm(2, 0, 1)
    a.ldr_w_reg(3, 23, 2, shift2=True); a.add_reg(3, 3, 1); a.str_w_reg(3, 23, 2, shift2=True)
    a.add_imm(0, 0, 1); a.b(lsc2)
    a.label(f"{lsc2}_end")

    a.ldr_x(25, 19, WS_P_SG)  # zeroed already, size >= 8*G >= 4*S
    a.movz(0, 0)
    lsc3 = a.uid("csr3")
    a.label(lsc3)
    a.cmp_reg(0, 20); a.b_cond("hs", f"{lsc3}_end")
    a.ldr_w_reg(1, 22, 0, shift2=True)   # s
    a.ldr_w_reg(2, 23, 1, shift2=True)   # st_off[s]
    a.ldr_w_reg(3, 25, 1, shift2=True)   # cur[s]
    a.add_reg(4, 2, 3)
    a.str_w_reg(0, 24, 4, shift2=True)
    a.add_imm(3, 3, 1); a.str_w_reg(3, 25, 1, shift2=True)
    a.add_imm(0, 0, 1); a.b(lsc3)
    a.label(f"{lsc3}_end")

    # Scan strata for singleton presence & count non-singleton strata
    a.movz(2, 0)              # has_singleton = 0
    a.movz(3, 0)              # non_singleton_strata = 0
    a.movz(0, 0)
    lsc4 = a.uid("csr4")
    a.label(lsc4)
    a.cmp_reg(0, 21); a.b_cond("hs", f"{lsc4}_end")
    a.ldr_w_reg(4, 23, 0, shift2=True)
    a.add_imm(5, 0, 1); a.ldr_w_reg(5, 23, 5, shift2=True)
    a.sub_reg(4, 5, 4)        # ns
    a.cmp_imm(4, 1)
    a.b_cond("hi", f"{lsc4}_ns2")
    a.cbz(4, f"{lsc4}_nx")
    a.movz(2, 1); a.b(f"{lsc4}_nx")
    a.label(f"{lsc4}_ns2")
    a.add_imm(3, 3, 1)
    a.label(f"{lsc4}_nx")
    a.add_imm(0, 0, 1); a.b(lsc4)
    a.label(f"{lsc4}_end")
    a.str_x(2, 19, WS_HAS_SINGLETON)
    a.str_x(3, 19, WS_NON_SINGLETON_STRATA)

    # Detect covariate schema (const, binary/factor groups, quadratic pairs) on X_col
    a.bl("detect_feature_schema")

    # ================================================================
    # START COMPUTE TIMER (identical boundary to C baselines!)
    # ================================================================
    a.mrs_cntfrq(0); a.str_x(0, 19, WS_CNTFRQ)
    a.mrs_cntvct(0); a.str_x(0, 19, WS_T_START)

    a.ldr_x(8, 19, WS_FLAGS); a.and_lowbits(8, 8, 4)
    a.cmp_imm(8, 1); a.b_cond("eq", "run_mode1")

    # ================================================================
    # MODE 0: Full Econometric Estimation + B=500 Bootstrap
    # ================================================================
    a.ldr_x(20, 19, WS_K)
    a.add_imm(21, 20, 1)      # P = K + 1

    # 1. Poisson MLE
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_P_W); a.ldr_x(2, 19, WS_P_Y)
    a.bl("dot_neon")
    a.ldr_d(1, 19, WS_SUM_W); a.fdiv_d(0, 0, 1)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "c_1e_3")
    a.fcmp_d(0, 2); a.fcsel_d(0, 0, 2, "gt")
    a.bl("ln_scalar")
    load_scr_ptr(a, 3, SCR_BETA_POIS); a.str_d(0, 3, 0)

    a.movz(0, 0); a.mov(1, 20); load_scr_ptr(a, 2, SCR_BETA_POIS); a.ldr_x(3, 19, WS_P_W)
    a.movz(4, 60); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_10")
    a.bl("fit_newton")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_LL_POIS); a.str_x(0, 5, SC_CONV_POIS)

    # 2. NB2 MLE (warm-start from beta_pois, delta=0.0)
    load_scr_ptr(a, 0, SCR_THETA_NB2); load_scr_ptr(a, 1, SCR_BETA_POIS); a.mov(2, 20); a.bl("memcpy_u64")
    load_scr_ptr(a, 0, SCR_THETA_NB2); a.str_x_reg(XZR, 0, 20, shift3=True)
    a.movz(0, 1); a.mov(1, 21); load_scr_ptr(a, 2, SCR_THETA_NB2); a.ldr_x(3, 19, WS_P_W)
    a.movz(4, 80); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_10")
    a.bl("fit_newton")
    load_scr_ptr(a, 5, SCR_SCALARS)
    a.str_x(0, 5, SC_CONV_NB2); a.str_x(1, 5, SC_IT_NB2); a.str_x(2, 5, SC_BND_NB2)
    # Final eval at converged MLE to populate d_eta, d_delta, negH, grad
    load_scr_ptr(a, 0, SCR_THETA_NB2); a.ldr_x(1, 19, WS_P_W); a.movz(2, 1)
    load_scr_ptr(a, 3, SCR_GRAD); load_scr_ptr(a, 4, SCR_NEGH)
    a.bl("eval_nb2")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_LL_NB2)
    # grad_norm_nb2
    load_scr_ptr(a, 3, SCR_GRAD); a.fmov_dx(0, XZR); a.movz(6, 0)
    gn1 = a.uid("gn1"); a.label(gn1); a.cmp_reg(6, 21); a.b_cond("hs", f"{gn1}_e")
    a.ldr_d_reg(1, 3, 6, shift3=True); a.fabs_d(1, 1); a.fcmp_d(1, 0); a.fcsel_d(0, 1, 0, "gt")
    a.add_imm(6, 6, 1); a.b(gn1); a.label(f"{gn1}_e")
    a.str_d(0, 5, SC_GN_NB2)
    # Cluster SE NB2
    a.mov(0, 21); a.ldr_x(1, 19, WS_N); a.ldr_x(2, 19, WS_N_PAD); a.ldr_x(3, 19, WS_P_X_COL)
    a.ldr_x(4, 19, WS_P_D_DELTA); a.ldr_x(5, 19, WS_P_CL); load_scr_ptr(a, 6, SCR_NEGH); load_scr_ptr(a, 7, SCR_SE_NB2)
    a.bl("compute_cluster_se"); a.cbnz(0, "err8")

    # 3. Logit MLE
    a.ldr_x(0, 19, WS_N_PAD); a.ldr_x(1, 19, WS_P_W); a.ldr_x(2, 19, WS_P_Z_BIN)
    a.bl("dot_neon")
    a.ldr_d(1, 19, WS_SUM_W); a.fdiv_d(0, 0, 1)
    a.adr(15, "CONST_BASE"); load_cd(a, 2, "one"); a.fsub_d(2, 2, 0); a.fdiv_d(0, 0, 2)
    a.bl("ln_scalar")
    load_scr_ptr(a, 3, SCR_GAMMA_LG); a.str_d(0, 3, 0)

    a.movz(0, 2); a.mov(1, 20); load_scr_ptr(a, 2, SCR_GAMMA_LG); a.ldr_x(3, 19, WS_P_W)
    a.movz(4, 80); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_10")
    a.bl("fit_newton")
    load_scr_ptr(a, 5, SCR_SCALARS)
    a.str_x(0, 5, SC_CONV_LG); a.str_x(1, 5, SC_IT_LG)
    load_scr_ptr(a, 0, SCR_GAMMA_LG); a.ldr_x(1, 19, WS_P_W); a.movz(2, 1)
    load_scr_ptr(a, 3, SCR_GRAD); load_scr_ptr(a, 4, SCR_NEGH)
    a.bl("eval_logit")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_LL_LG)
    load_scr_ptr(a, 3, SCR_GRAD); a.fmov_dx(0, XZR); a.movz(6, 0)
    gn2 = a.uid("gn2"); a.label(gn2); a.cmp_reg(6, 20); a.b_cond("hs", f"{gn2}_e")
    a.ldr_d_reg(1, 3, 6, shift3=True); a.fabs_d(1, 1); a.fcmp_d(1, 0); a.fcsel_d(0, 1, 0, "gt")
    a.add_imm(6, 6, 1); a.b(gn2); a.label(f"{gn2}_e")
    a.str_d(0, 5, SC_GN_LG)
    a.mov(0, 20); a.ldr_x(1, 19, WS_N); a.ldr_x(2, 19, WS_N_PAD); a.ldr_x(3, 19, WS_P_X_COL)
    a.movz(4, 0); a.ldr_x(5, 19, WS_P_CL); load_scr_ptr(a, 6, SCR_NEGH); load_scr_ptr(a, 7, SCR_SE_LG)
    a.bl("compute_cluster_se"); a.cbnz(0, "err8")

    # 4. ZTNB2 MLE (warm-start from theta_nb2)
    load_scr_ptr(a, 0, SCR_THETA_ZT); load_scr_ptr(a, 1, SCR_THETA_NB2); a.mov(2, 21); a.bl("memcpy_u64")
    a.movz(0, 3); a.mov(1, 21); load_scr_ptr(a, 2, SCR_THETA_ZT); a.ldr_x(3, 19, WS_P_W_POS)
    a.movz(4, 80); a.adr(15, "CONST_BASE"); load_cd(a, 0, "c_1e_10")
    a.bl("fit_newton")
    load_scr_ptr(a, 5, SCR_SCALARS)
    a.str_x(0, 5, SC_CONV_ZT); a.str_x(1, 5, SC_IT_ZT); a.str_x(2, 5, SC_BND_ZT)
    load_scr_ptr(a, 0, SCR_THETA_ZT); a.ldr_x(1, 19, WS_P_W_POS); a.movz(2, 1)
    load_scr_ptr(a, 3, SCR_GRAD); load_scr_ptr(a, 4, SCR_NEGH)
    a.bl("eval_ztnb2")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_LL_ZT)
    load_scr_ptr(a, 3, SCR_GRAD); a.fmov_dx(0, XZR); a.movz(6, 0)
    gn3 = a.uid("gn3"); a.label(gn3); a.cmp_reg(6, 21); a.b_cond("hs", f"{gn3}_e")
    a.ldr_d_reg(1, 3, 6, shift3=True); a.fabs_d(1, 1); a.fcmp_d(1, 0); a.fcsel_d(0, 1, 0, "gt")
    a.add_imm(6, 6, 1); a.b(gn3); a.label(f"{gn3}_e")
    a.str_d(0, 5, SC_GN_ZT)
    a.mov(0, 21); a.ldr_x(1, 19, WS_N_POS); a.ldr_x(2, 19, WS_N_POS_PAD); a.ldr_x(3, 19, WS_P_X_POS_COL)
    a.ldr_x(4, 19, WS_P_D_DELTA); a.ldr_x(5, 19, WS_P_CL_POS); load_scr_ptr(a, 6, SCR_NEGH); load_scr_ptr(a, 7, SCR_SE_ZT)
    a.bl("compute_cluster_se"); a.cbnz(0, "err8")

    # 5. NB2 mean_ey & AMEs (exact discrete contrasts + quadratic chain rule)
    a.ldr_x(0, 19, WS_P_W)
    load_scr_ptr(a, 1, SCR_THETA_NB2)
    load_scr_ptr(a, 2, SCR_AME_NB2)
    a.bl("compute_nb2_ames")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_MEAN_EY_NB2)

    # 6. Hurdle AMEs & Vuong & Bootstrap
    a.ldr_x(0, 19, WS_P_W)
    load_scr_ptr(a, 1, SCR_GAMMA_LG); load_scr_ptr(a, 2, SCR_THETA_ZT)
    load_scr_ptr(a, 3, SCR_AME_H); load_scr_ptr(a, 4, SCR_AME_EXT); load_scr_ptr(a, 5, SCR_AME_INT)
    a.bl("compute_hurdle_ames")
    load_scr_ptr(a, 5, SCR_SCALARS); a.str_d(0, 5, SC_MEAN_EY_H); a.str_d(1, 5, SC_MEAN_P)

    a.bl("compute_vuong")
    a.bl("run_bootstrap")

    # Pack Mode 0 output payload
    a.ldr_x(24, 19, WS_P_OUT_BUF); a.add_imm(24, 24, 64)
    load_scr_ptr(a, 25, SCR_SCALARS)
    a.ldr_d(8, 25, SC_LL_POIS)
    a.ldr_d(9, 25, SC_LL_NB2)
    a.ldr_d(10, 25, SC_LL_LG)
    a.ldr_d(11, 25, SC_LL_ZT)
    a.fadd_d(12, 10, 11)      # ll_hurdle
    a.ldr_x(0, 19, WS_N); a.ucvtf_dx(0, 0); a.bl("ln_scalar"); a.fmov_dd(13, 0)  # ln(N)

    a.adr(15, "CONST_BASE"); load_cd(a, 14, "c_2")
    a.ucvtf_dx(0, 20)         # K
    a.ucvtf_dx(1, 21)         # K + 1
    a.lsl_imm(2, 20, 1); a.add_imm(2, 2, 1); a.ucvtf_dx(2, 2)  # 2K + 1

    a.str_d(8, 24, 0); a.str_d(9, 24, 8); a.str_d(10, 24, 16); a.str_d(11, 24, 24); a.str_d(12, 24, 32)
    # AIC/BIC = -2*ll + 2*k  /  -2*ll + k*ln(N)
    a.fneg_d(3, 14)           # -2.0
    a.fmul_d(4, 3, 8);  a.fmadd_d(5, 14, 0, 4); a.str_d(5, 24, 40); a.fmadd_d(5, 13, 0, 4); a.str_d(5, 24, 48)
    a.fmul_d(4, 3, 9);  a.fmadd_d(5, 14, 1, 4); a.str_d(5, 24, 56); a.fmadd_d(5, 13, 1, 4); a.str_d(5, 24, 64)
    a.fmul_d(4, 3, 12); a.fmadd_d(5, 14, 2, 4); a.str_d(5, 24, 72); a.fmadd_d(5, 13, 2, 4); a.str_d(5, 24, 80)

    a.ldr_d(0, 25, SC_VUONG_RAW_IID); a.str_d(0, 24, 88)
    a.ldr_d(0, 25, SC_VUONG_BIC_IID); a.str_d(0, 24, 96)
    a.ldr_d(0, 25, SC_VUONG_RAW_CL);  a.str_d(0, 24, 104)
    a.ldr_d(0, 25, SC_VUONG_BIC_CL);  a.str_d(0, 24, 112)
    a.ldr_d(0, 25, SC_GN_NB2);        a.str_d(0, 24, 120)
    a.ldr_d(0, 25, SC_GN_LG);         a.str_d(0, 24, 128)
    a.ldr_d(0, 25, SC_GN_ZT);         a.str_d(0, 24, 136)
    a.ldr_d(0, 25, SC_MEAN_EY_NB2);   a.str_d(0, 24, 144)
    a.ldr_d(0, 25, SC_MEAN_EY_H);     a.str_d(0, 24, 152)
    a.ldr_d(0, 25, SC_MEAN_P);        a.str_d(0, 24, 160)
    a.ldr_d(0, 19, WS_SUM_W);         a.str_d(0, 24, 168)
    a.ldr_x(0, 19, WS_N_POS); a.ucvtf_dx(0, 0); a.str_d(0, 24, 176)
    a.fsub_d(0, 9, 8); a.fmul_d(0, 0, 14); a.str_d(0, 24, 184)

    a.add_imm(24, 24, 192)
    a.ldr_x(26, 19, WS_P_BOOT)
    copies = [
        (SCR_BETA_POIS, 20), (SCR_THETA_NB2, 21), (SCR_SE_NB2, 21), (SCR_AME_NB2, 20),
        (SCR_GAMMA_LG, 20), (SCR_SE_LG, 20), (SCR_THETA_ZT, 21), (SCR_SE_ZT, 21),
        (SCR_AME_H, 20), (SCR_AME_EXT, 20), (SCR_AME_INT, 20),
        (SCR_BOOT_SE, 26), (SCR_BOOT_LO, 26), (SCR_BOOT_HI, 26),
    ]
    for scr_off, cnt_reg in copies:
        a.mov(0, 24); load_scr_ptr(a, 1, scr_off); a.mov(2, cnt_reg); a.bl("memcpy_u64")
        a.add_reg(24, 24, cnt_reg, lsl=3)

    # Assemble status_flags:
    # bits 0..2: conv_nb2, conv_lg, conv_zt
    # bits 3..4: bnd_nb2, bnd_zt (active at final solution)
    # bit 5: conv_pois; bit 6: has_singleton_strata
    # bits 8..31: it_nb2, it_lg, it_zt (8 bits each)
    # bits 32..47: boot_ok (16 bits); bits 48..63: boot_bnd_zt (16 bits)
    a.movz(0, 0)
    a.ldr_x(1, 25, SC_CONV_NB2); a.cbz(1, "sf1"); a.movz(2, 1);  a.orr_reg(0, 0, 2); a.label("sf1")
    a.ldr_x(1, 25, SC_CONV_LG);  a.cbz(1, "sf2"); a.movz(2, 2);  a.orr_reg(0, 0, 2); a.label("sf2")
    a.ldr_x(1, 25, SC_CONV_ZT);  a.cbz(1, "sf3"); a.movz(2, 4);  a.orr_reg(0, 0, 2); a.label("sf3")
    a.ldr_x(1, 25, SC_BND_NB2);  a.cbz(1, "sf4"); a.movz(2, 8);  a.orr_reg(0, 0, 2); a.label("sf4")
    a.ldr_x(1, 25, SC_BND_ZT);   a.cbz(1, "sf5"); a.movz(2, 16); a.orr_reg(0, 0, 2); a.label("sf5")
    a.ldr_x(1, 25, SC_CONV_POIS); a.cbz(1, "sf6"); a.movz(2, 32); a.orr_reg(0, 0, 2); a.label("sf6")
    a.ldr_x(1, 19, WS_HAS_SINGLETON); a.cbz(1, "sf7"); a.movz(2, 64); a.orr_reg(0, 0, 2); a.label("sf7")
    a.ldr_x(1, 25, SC_IT_NB2); a.and_lowbits(1, 1, 8); a.lsl_imm(1, 1, 8);  a.orr_reg(0, 0, 1)
    a.ldr_x(1, 25, SC_IT_LG);  a.and_lowbits(1, 1, 8); a.lsl_imm(1, 1, 16); a.orr_reg(0, 0, 1)
    a.ldr_x(1, 25, SC_IT_ZT);  a.and_lowbits(1, 1, 8); a.lsl_imm(1, 1, 24); a.orr_reg(0, 0, 1)
    a.ldr_x(1, 25, SC_BOOT_OK); a.and_lowbits(1, 1, 16); a.lsl_imm(1, 1, 32); a.orr_reg(0, 0, 1)
    a.ldr_x(1, 25, SC_BOOT_BND_ZT); a.and_lowbits(1, 1, 16); a.lsl_imm(1, 1, 48); a.orr_reg(0, 0, 1)
    a.str_x(0, 19, WS_STATUS)
    a.b("finish_compute")

    # ================================================================
    # MODE 1: Class A Fixed-Parameter Exactness Probe
    # ================================================================
    a.label("run_mode1")
    a.ldr_x(20, 19, WS_K); a.add_imm(21, 20, 1)
    a.ldr_x(24, 19, WS_P_OUT_BUF); a.add_imm(24, 24, 64)
    load_scr_ptr(a, 25, SCR_PROBE)

    # eval_nb2(probe, w, 0, out_d + 3, 0)
    a.mov(0, 25); a.ldr_x(1, 19, WS_P_W); a.movz(2, 0)
    a.add_imm(3, 24, 24); a.movz(4, 0)
    a.bl("eval_nb2"); a.str_d(0, 24, 0)

    # eval_logit(probe + K+1, w, 0, out_d + 3 + K+1, 0)
    a.add_reg(0, 25, 21, lsl=3); a.ldr_x(1, 19, WS_P_W); a.movz(2, 0)
    a.add_imm(3, 24, 24); a.add_reg(3, 3, 21, lsl=3); a.movz(4, 0)
    a.bl("eval_logit"); a.str_d(0, 24, 8)

    # eval_ztnb2(probe + 2K+1, w_pos, 0, out_d + 3 + 2K+1, 0)
    a.add_reg(6, 21, 20)
    a.add_reg(0, 25, 6, lsl=3); a.ldr_x(1, 19, WS_P_W_POS); a.movz(2, 0)
    a.add_imm(3, 24, 24); a.add_reg(3, 3, 6, lsl=3); a.movz(4, 0)
    a.bl("eval_ztnb2"); a.str_d(0, 24, 16)
    a.str_x(XZR, 19, WS_STATUS)

    # ================================================================
    # STOP TIMER, OUTPUT FINITENESS GUARD, SAFE WRITE
    # ================================================================
    a.label("finish_compute")
    a.mrs_cntvct(0); a.str_x(0, 19, WS_T_END)

    # Strict output finiteness guard:
    # - Always reject ±Inf everywhere (exit 7)
    # - Reject NaN everywhere in mode 1, and in all core MLE/LL/AME slots in mode 0 (exit 7)
    # - Permit intentional NaN ONLY in degenerate design uncertainty slots:
    #   vuong [11..14], se_nb2 [24+2K+1 .. 24+3K+2), se_lg [24+5K+2 .. 24+6K+2),
    #   se_zt [24+7K+3 .. 24+8K+4), and boot_* [24+11K+4 .. 24+23K+10)
    a.ldr_x(1, 19, WS_P_OUT_BUF); a.add_imm(1, 1, 64)
    a.ldr_x(2, 19, WS_OUT_DOUBLES)
    a.ldr_x(8, 19, WS_FLAGS)
    a.ldr_x(9, 19, WS_K)
    a.movz(3, 0)
    lf_o = a.uid("fin_o")
    a.label(lf_o)
    a.cmp_reg(3, 2); a.b_cond("hs", "write_hdr")
    a.ldr_x_reg(4, 1, 3, shift3=True)
    a.ubfx(5, 4, 52, 11); a.cmp_imm(5, 0x7FF); a.b_cond("ne", f"{lf_o}_nx")
    # Exponent is 0x7FF -> Inf if mantissa == 0, NaN if mantissa != 0
    a.and_lowbits(6, 4, 52); a.cbz(6, "err7")  # ±Inf always -> exit 7!
    a.cbnz(8, "err7")                          # mode != 0 -> NaN always exit 7!
    # Check if index x3 is in an allowed degenerate-uncertainty NaN range:
    # 1) Vuong: 11 <= i < 15
    a.cmp_imm(3, 11); a.b_cond("lo", "err7")
    a.cmp_imm(3, 15); a.b_cond("lo", f"{lf_o}_nx")
    # 2) se_nb2: 25 + 2K <= i < 26 + 3K
    a.lsl_imm(6, 9, 1); a.add_imm(6, 6, 25)
    a.cmp_reg(3, 6); a.b_cond("lo", "err7")
    a.add_reg(6, 6, 9); a.add_imm(6, 6, 1)
    a.cmp_reg(3, 6); a.b_cond("lo", f"{lf_o}_nx")
    # 3) se_lg: 26 + 5K <= i < 26 + 6K
    a.add_reg(6, 6, 9); a.add_reg(6, 6, 9)
    a.cmp_reg(3, 6); a.b_cond("lo", "err7")
    a.add_reg(6, 6, 9)
    a.cmp_reg(3, 6); a.b_cond("lo", f"{lf_o}_nx")
    # 4) se_zt: 27 + 7K <= i < 28 + 8K
    a.add_reg(6, 6, 9); a.add_imm(6, 6, 1)
    a.cmp_reg(3, 6); a.b_cond("lo", "err7")
    a.add_reg(6, 6, 9); a.add_imm(6, 6, 1)
    a.cmp_reg(3, 6); a.b_cond("lo", f"{lf_o}_nx")
    # 5) boot_se / boot_ci_lo / boot_ci_hi: 28 + 11K <= i < out_doubles
    a.add_reg(6, 6, 9); a.add_reg(6, 6, 9); a.add_reg(6, 6, 9)
    a.cmp_reg(3, 6); a.b_cond("lo", "err7")
    a.label(f"{lf_o}_nx")
    a.add_imm(3, 3, 1); a.b(lf_o)

    a.label("write_hdr")
    a.ldr_x(0, 19, WS_P_OUT_BUF)
    a.mov_imm64(1, NBO1_MAGIC); a.str_x(1, 0, 0)
    a.ldr_x(1, 19, WS_FLAGS); a.and_lowbits(1, 1, 4); a.str_x(1, 0, 8)
    a.ldr_x(1, 19, WS_N); a.str_x(1, 0, 16)
    a.ldr_x(1, 19, WS_K); a.str_x(1, 0, 24)
    a.ldr_x(1, 19, WS_B); a.str_x(1, 0, 32)
    a.ldr_x(1, 19, WS_T_END); a.ldr_x(2, 19, WS_T_START); a.sub_reg(1, 1, 2); a.str_x(1, 0, 40)
    a.ldr_x(1, 19, WS_CNTFRQ); a.str_x(1, 0, 48)
    a.ldr_x(1, 19, WS_STATUS); a.str_x(1, 0, 56)

    a.ldr_x(1, 19, WS_OUT_BYTES)
    a.bl("write_output_safe")
    a.b("sys_exit")

    # Deterministic error exits
    for code_num, lbl in [(3, "err3"), (4, "err4"), (5, "err5"), (7, "err7"), (8, "err8")]:
        a.label(lbl)
        a.movz(0, code_num)
        a.b("sys_exit")


def build(out_path: Path) -> None:
    a = Asm()
    add_all_constants(a)
    emit_main(a)
    emit_syscall_helpers(a)
    emit_vuong_and_bootstrap(a)
    emit_all_kernels(a)

    code_bytes, rodata_bytes, const_off = a.finalize()
    entry_off = a.labels["_main"]
    write_macho_arm64(out_path, code_bytes, rodata_bytes, entry_offset=entry_off, const_offset=const_off)
    subprocess.run(["codesign", "-s", "-", "--force", str(out_path)], check=True)
    size = out_path.stat().st_size
    print(
        f"Built {out_path}: {size:,} B (code={len(code_bytes):,} B, "
        f"rodata={len(rodata_bytes):,} B, insns={len(code_bytes)//4:,})"
    )
    if size > 65536:
        raise RuntimeError(f"Binary size {size} exceeds 65,536 B limit!")


def main() -> int:
    out_path = REPO_ROOT / "dist" / "nbhurdle_arm64"
    build(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
