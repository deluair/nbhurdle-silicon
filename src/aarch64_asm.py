#!/usr/bin/env python3
"""Minimal, strictly-checked AArch64 + NEON FP64 assembler and Mach-O emitter.

Guards enforced at assembly time:
- Never allows x18 (Darwin platform register) on any GP operand.
- Separates SP vs XZR explicitly so reg 31 cannot be misused across instructions.
- Verifies all branch/ADR immediates and alignment invariants before writing.
"""

from __future__ import annotations

import struct
from pathlib import Path


class _Reg31:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name


SP = _Reg31("SP")
XZR = _Reg31("XZR")

# Condition codes
COND = {
    "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
    "mi": 4, "pl": 5, "vs": 6, "vc": 7,
    "hi": 8, "ls": 9, "ge": 10, "lt": 11, "gt": 12, "le": 13, "al": 14,
}


def _gp(r: int | _Reg31, *, allow_sp: bool = False, allow_zr: bool = False) -> int:
    if isinstance(r, _Reg31):
        if r is SP:
            if not allow_sp:
                raise ValueError("SP not permitted in this operand position")
            return 31
        if r is XZR:
            if not allow_zr:
                raise ValueError("XZR not permitted in this operand position")
            return 31
        raise ValueError(f"Unknown sentinel {r}")
    if not isinstance(r, int) or not (0 <= r <= 30):
        raise ValueError(f"Invalid GP register {r!r}; use SP or XZR for reg 31")
    if r == 18:
        raise ValueError("x18 is reserved on Apple Darwin and strictly forbidden")
    return r


def _v(r: int) -> int:
    if not isinstance(r, int) or not (0 <= r <= 31):
        raise ValueError(f"Invalid SIMD/FP register {r!r}")
    return r


class Asm:
    def __init__(self) -> None:
        self.code: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.consts: bytearray = bytearray()
        self.const_labels: dict[str, int] = {}
        self._uid = 0

    def uid(self, prefix: str = "L") -> str:
        self._uid += 1
        return f".{prefix}_{self._uid}"

    def pos(self) -> int:
        return len(self.code) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pos()

    def emit(self, insn: int) -> None:
        self.code.append(insn & 0xFFFFFFFF)

    def add_const_f64x2(self, name: str, lo: float, hi: float | None = None) -> str:
        if hi is None:
            hi = lo
        while len(self.consts) % 16 != 0:
            self.consts.append(0)
        self.const_labels[name] = len(self.consts)
        self.consts.extend(struct.pack("<2d", lo, hi))
        return name

    def add_const_u64x2(self, name: str, lo: int, hi: int | None = None) -> str:
        if hi is None:
            hi = lo
        while len(self.consts) % 16 != 0:
            self.consts.append(0)
        self.const_labels[name] = len(self.consts)
        self.consts.extend(struct.pack("<2Q", lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF))
        return name

    def add_const_u64(self, name: str, val: int) -> str:
        while len(self.consts) % 8 != 0:
            self.consts.append(0)
        self.const_labels[name] = len(self.consts)
        self.consts.extend(struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))
        return name

    # --- Basic GP instructions ---
    def nop(self) -> None:
        self.emit(0xD503201F)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | _gp(rd))

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | _gp(rd))

    def mov(self, rd: int, rn: int | _Reg31) -> None:
        if rd is SP or rn is SP:
            self.add_imm(rd, rn, 0)
        else:
            # ORR Xd, XZR, Xn
            self.emit(0xAA0003E0 | (_gp(rn, allow_zr=True) << 16) | _gp(rd))

    def mov_w(self, rd: int, rn: int | _Reg31) -> None:
        self.emit(0x2A0003E0 | (_gp(rn, allow_zr=True) << 16) | _gp(rd))

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0:
            self.movz(rd, 0, 0)
            return
        if val == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        # Check if negative small signed 16-bit
        if val >= 0xFFFFFFFFFFFF0000:
            self.movn(rd, (~val) & 0xFFFF, 0)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (val >> sh) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)

    def add_imm(self, rd: int | _Reg31, rn: int | _Reg31, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 <= 4095
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rd, allow_sp=True))

    def sub_imm(self, rd: int | _Reg31, rn: int | _Reg31, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 <= 4095
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rd, allow_sp=True))

    def subs_imm(self, rd: int | _Reg31, rn: int | _Reg31, imm12: int) -> None:
        assert 0 <= imm12 <= 4095
        self.emit(0xF1000000 | (imm12 << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rd, allow_zr=True))

    def cmp_imm(self, rn: int | _Reg31, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def add_reg(self, rd: int, rn: int | _Reg31, rm: int | _Reg31, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (_gp(rm, allow_zr=True) << 16) | (lsl << 10) | (_gp(rn, allow_zr=True) << 5) | _gp(rd))

    def sub_reg(self, rd: int, rn: int | _Reg31, rm: int | _Reg31, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (_gp(rm, allow_zr=True) << 16) | (lsl << 10) | (_gp(rn, allow_zr=True) << 5) | _gp(rd))

    def subs_reg(self, rd: int | _Reg31, rn: int | _Reg31, rm: int | _Reg31) -> None:
        self.emit(0xEB000000 | (_gp(rm, allow_zr=True) << 16) | (_gp(rn, allow_zr=True) << 5) | _gp(rd, allow_zr=True))

    def cmp_reg(self, rn: int | _Reg31, rm: int | _Reg31) -> None:
        self.subs_reg(XZR, rn, rm)

    def csel(self, rd: int, rn: int | _Reg31, rm: int | _Reg31, cond: str) -> None:
        self.emit(0x9A800000 | (_gp(rm, allow_zr=True) << 16) | (COND[cond] << 12) | (_gp(rn, allow_zr=True) << 5) | _gp(rd))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (_gp(rm) << 16) | (_gp(ra) << 10) | (_gp(rn) << 5) | _gp(rd))

    def umulh(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9BC07C00 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def lslv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC02000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def lsrv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC02400 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xAA000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def eor_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xCA000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def eor_lsr(self, rd: int, rn: int, rm: int, shift: int) -> None:
        assert 0 <= shift <= 63
        self.emit(0xCA400000 | (_gp(rm) << 16) | (shift << 10) | (_gp(rn) << 5) | _gp(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gp(rn) << 5) | _gp(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_gp(rn) << 5) | _gp(rd))

    def asr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0x9340FC00 | (shift << 16) | (_gp(rn) << 5) | _gp(rd))

    def ubfx(self, rd: int, rn: int, lsb: int, width: int) -> None:
        assert 0 <= lsb <= 63 and 1 <= width <= 64 - lsb
        immr = lsb
        imms = lsb + width - 1
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gp(rn) << 5) | _gp(rd))

    def and_lowbits(self, rd: int, rn: int, width: int) -> None:
        """Keep lowest `width` bits (1..63), zero high bits: UBFX rd, rn, #0, #width."""
        self.ubfx(rd, rn, 0, width)

    def bic_lowbits(self, rd: int, rn: int, k: int) -> None:
        """Clear lowest k bits (1..63): LSR then LSL? Even faster: AND with bitmask."""
        # Bitmask N=1, immr=(64-k)&63, imms=63-k -> clears lowest k bits!
        assert 1 <= k <= 63
        immr = (64 - k) & 63
        imms = 63 - k
        self.emit(0x92400000 | (immr << 16) | (imms << 10) | (_gp(rn) << 5) | _gp(rd))

    def tst_bit(self, rn: int, bit: int) -> None:
        """Test single bit `bit` (0..63), setting Z flag."""
        assert 0 <= bit <= 63
        immr = (-bit) & 63
        self.emit(0xF240001F | (immr << 16) | (_gp(rn) << 5))

    # --- Branches & PC-relative ---
    def adr(self, rd: int, label: str) -> None:
        self.fixups.append((len(self.code), label, "adr"))
        self.emit(0x10000000 | _gp(rd))

    def b(self, label: str) -> None:
        self.fixups.append((len(self.code), label, "b26"))
        self.emit(0x14000000)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.code), label, "b26"))
        self.emit(0x94000000)

    def b_cond(self, cond: str, label: str) -> None:
        self.fixups.append((len(self.code), label, "b19"))
        self.emit(0x54000000 | COND[cond])

    def cbz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.code), label, "b19"))
        self.emit(0xB4000000 | _gp(rt))

    def cbnz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.code), label, "b19"))
        self.emit(0xB5000000 | _gp(rt))

    def tbz(self, rt: int, bit: int, label: str) -> None:
        assert 0 <= bit <= 63
        b5 = (bit >> 5) & 1
        b40 = bit & 31
        self.fixups.append((len(self.code), label, "b14"))
        self.emit(0x36000000 | (b5 << 31) | (b40 << 19) | _gp(rt))

    def tbnz(self, rt: int, bit: int, label: str) -> None:
        assert 0 <= bit <= 63
        b5 = (bit >> 5) & 1
        b40 = bit & 31
        self.fixups.append((len(self.code), label, "b14"))
        self.emit(0x37000000 | (b5 << 31) | (b40 << 19) | _gp(rt))

    # --- Loads & Stores (GP) ---
    def ldr_x(self, rt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 8 == 0 and (offset // 8) < 4096
        self.emit(0xF9400000 | ((offset // 8) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def str_x(self, rt: int | _Reg31, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 8 == 0 and (offset // 8) < 4096
        self.emit(0xF9000000 | ((offset // 8) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt, allow_zr=True))

    def ldr_w(self, rt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 4 == 0 and (offset // 4) < 4096
        self.emit(0xB9400000 | ((offset // 4) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def str_w(self, rt: int | _Reg31, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 4 == 0 and (offset // 4) < 4096
        self.emit(0xB9000000 | ((offset // 4) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt, allow_zr=True))

    def ldr_h(self, rt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 2 == 0 and (offset // 2) < 4096
        self.emit(0x79400000 | ((offset // 2) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def ldr_b(self, rt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert 0 <= offset < 4096
        self.emit(0x39400000 | (offset << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def str_b(self, rt: int | _Reg31, rn: int | _Reg31, offset: int = 0) -> None:
        assert 0 <= offset < 4096
        self.emit(0x39000000 | (offset << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt, allow_zr=True))

    def ldr_x_reg(self, rt: int, rn: int | _Reg31, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xF8606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def str_x_reg(self, rt: int | _Reg31, rn: int | _Reg31, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xF8206800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _gp(rt, allow_zr=True))

    def ldr_w_reg(self, rt: int, rn: int | _Reg31, rm: int, shift2: bool = True) -> None:
        s = 1 if shift2 else 0
        self.emit(0xB8606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _gp(rt))

    def str_w_reg(self, rt: int | _Reg31, rn: int | _Reg31, rm: int, shift2: bool = True) -> None:
        s = 1 if shift2 else 0
        self.emit(0xB8206800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _gp(rt, allow_zr=True))

    def stp_x_pre(self, rt1: int, rt2: int, rn: int | _Reg31, offset: int) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt1))

    def ldp_x_post(self, rt1: int, rt2: int, rn: int | _Reg31, offset: int) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt1))

    def stp_x(self, rt1: int, rt2: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt1))

    def ldp_x(self, rt1: int, rt2: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _gp(rt1))

    # --- FP64 Scalar & NEON Q/D Loads & Stores ---
    def ldr_d(self, vt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 8 == 0 and (offset // 8) < 4096
        self.emit(0xFD400000 | ((offset // 8) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def str_d(self, vt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 8 == 0 and (offset // 8) < 4096
        self.emit(0xFD000000 | ((offset // 8) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def ldr_d_reg(self, vt: int, rn: int | _Reg31, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xFC606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def str_d_reg(self, vt: int, rn: int | _Reg31, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xFC206800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def ldr_q(self, vt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 16 == 0 and (offset // 16) < 4096
        self.emit(0x3DC00000 | ((offset // 16) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def str_q(self, vt: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset >= 0 and offset % 16 == 0 and (offset // 16) < 4096
        self.emit(0x3D800000 | ((offset // 16) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def ldr_q_post(self, vt: int, rn: int | _Reg31, offset: int = 16) -> None:
        assert -256 <= offset <= 255
        self.emit(0x3CC00400 | ((offset & 0x1FF) << 12) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def str_q_post(self, vt: int, rn: int | _Reg31, offset: int = 16) -> None:
        assert -256 <= offset <= 255
        self.emit(0x3C800400 | ((offset & 0x1FF) << 12) | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    def ldp_q(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset % 16 == 0 and -1024 <= offset <= 1008
        imm7 = (offset // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def stp_q(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int = 0) -> None:
        assert offset % 16 == 0 and -1024 <= offset <= 1008
        imm7 = (offset // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def ldp_q_post(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int = 32) -> None:
        assert offset % 16 == 0 and -1024 <= offset <= 1008
        imm7 = (offset // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def stp_q_post(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int = 32) -> None:
        assert offset % 16 == 0 and -1024 <= offset <= 1008
        imm7 = (offset // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def stp_d_pre(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0x6D800000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def ldp_d_post(self, vt1: int, vt2: int, rn: int | _Reg31, offset: int) -> None:
        assert offset % 8 == 0 and -512 <= offset <= 504
        imm7 = (offset // 8) & 0x7F
        self.emit(0x6CC00000 | (imm7 << 15) | (_v(vt2) << 10) | (_gp(rn, allow_sp=True) << 5) | _v(vt1))

    def ld1r_2d(self, vt: int, rn: int | _Reg31) -> None:
        self.emit(0x4D40CC00 | (_gp(rn, allow_sp=True) << 5) | _v(vt))

    # --- Scalar FP64 ---
    def fmov_dx(self, vd: int, rn: int | _Reg31) -> None:
        self.emit(0x9E670000 | (_gp(rn, allow_zr=True) << 5) | _v(vd))

    def fmov_xd(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_v(vn) << 5) | _gp(rd))

    def fmov_dd(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (_v(vn) << 5) | _v(vd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_v(vm) << 16) | (_v(va) << 10) | (_v(vn) << 5) | _v(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F408000 | (_v(vm) << 16) | (_v(va) << 10) | (_v(vn) << 5) | _v(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_v(vn) << 5) | _v(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_v(vn) << 5) | _v(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_v(vn) << 5) | _v(vd))

    def frintm_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E654000 | (_v(vn) << 5) | _v(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_v(vm) << 16) | (_v(vn) << 5))

    def fcmp_d0(self, vn: int) -> None:
        self.emit(0x1E602008 | (_v(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        self.emit(0x1E600C00 | (_v(vm) << 16) | (COND[cond] << 12) | (_v(vn) << 5) | _v(vd))

    def scvtf_dx(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (_gp(rn) << 5) | _v(vd))

    def ucvtf_dx(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_gp(rn) << 5) | _v(vd))

    def fcvtzs_xd(self, rd: int, vn: int) -> None:
        self.emit(0x9E780000 | (_v(vn) << 5) | _gp(rd))

    # --- NEON Vector .2D / .16B ---
    def dup_2d_elem(self, vd: int, vn: int, lane: int = 0) -> None:
        assert lane in (0, 1)
        imm5 = (lane << 4) | 0b01000
        self.emit(0x4E000400 | (imm5 << 16) | (_v(vn) << 5) | _v(vd))

    def dup_2d_gp(self, vd: int, rn: int | _Reg31) -> None:
        self.emit(0x4E080C00 | (_gp(rn, allow_zr=True) << 5) | _v(vd))

    def ins_2d_gp(self, vd: int, lane: int, rn: int | _Reg31) -> None:
        assert lane in (0, 1)
        imm5 = (lane << 4) | 0b01000
        self.emit(0x4E001C00 | (imm5 << 16) | (_gp(rn, allow_zr=True) << 5) | _v(vd))

    def ins_2d_elem(self, vd: int, dst_lane: int, vn: int, src_lane: int) -> None:
        assert dst_lane in (0, 1) and src_lane in (0, 1)
        imm5 = (dst_lane << 4) | 0b01000
        imm4 = src_lane << 3
        self.emit(0x6E000400 | (imm5 << 16) | (imm4 << 11) | (_v(vn) << 5) | _v(vd))

    def umov_x_2d(self, rd: int, vn: int, lane: int) -> None:
        assert lane in (0, 1)
        imm5 = (lane << 4) | 0b01000
        self.emit(0x4E003C00 | (imm5 << 16) | (_v(vn) << 5) | _gp(rd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def movi_2d_zero(self, vd: int) -> None:
        """Zero-cycle vector zeroing idiom on Apple Silicon: MOVI Vd.2D, #0."""
        self.emit(0x6F00E400 | _v(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def not_16b(self, vd: int, vn: int) -> None:
        self.emit(0x6E205800 | (_v(vn) << 5) | _v(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        """vd = (vd & vn) | (~vd & vm). Note: mask must be in vd before call."""
        self.emit(0x6E601C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def bit_16b(self, vd: int, vn: int, vm: int) -> None:
        """vd = (vm & vn) | (~vm & vd). Preserves mask vm; inserts vn where vm=1."""
        self.emit(0x6EA01C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def bif_16b(self, vd: int, vn: int, vm: int) -> None:
        """vd = (~vm & vn) | (vm & vd). Inserts vn where vm=0."""
        self.emit(0x6EE01C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_v(vn) << 5) | _v(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_v(vn) << 5) | _v(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_v(vn) << 5) | _v(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_v(vn) << 5) | _v(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_v(vn) << 5) | _v(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        """Scalar pairwise add: Dd = Vn.2d[0] + Vn.2d[1]."""
        self.emit(0x7E70D800 | (_v(vn) << 5) | _v(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immh = 0b1000 | ((shift >> 3) & 0b111)
        immb = shift & 0b111
        self.emit(0x4F005400 | (immh << 19) | (immb << 16) | (_v(vn) << 5) | _v(vd))

    def ushr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        v = 128 - shift
        immh = (v >> 3) & 0xF
        immb = v & 0x7
        self.emit(0x6F000400 | (immh << 19) | (immb << 16) | (_v(vn) << 5) | _v(vd))

    def sshr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        v = 128 - shift
        immh = (v >> 3) & 0xF
        immb = v & 0x7
        self.emit(0x4F000400 | (immh << 19) | (immb << 16) | (_v(vn) << 5) | _v(vd))

    def cmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def cmeq_2d_zero(self, vd: int, vn: int) -> None:
        self.emit(0x4EE09800 | (_v(vn) << 5) | _v(vd))

    def cmhs_2d(self, vd: int, vn: int, vm: int) -> None:
        """Unsigned >= on 2D lanes."""
        self.emit(0x6EE03C00 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fcmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60E400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60E400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_v(vm) << 16) | (_v(vn) << 5) | _v(vd))

    def finalize(self) -> tuple[bytes, bytes, int]:
        """Resolve all labels/fixups and return (code_bytes, const_bytes, const_offset_from_code)."""
        code_bytes_len = len(self.code) * 4
        const_off = (code_bytes_len + 15) & ~15
        pad_len = const_off - code_bytes_len

        resolved = dict(self.labels)
        for name, coff in self.const_labels.items():
            resolved[name] = const_off + coff

        patched = list(self.code)
        for idx, target, kind in self.fixups:
            if target not in resolved:
                raise KeyError(f"Unresolved label {target!r}")
            pc = idx * 4
            delta = resolved[target] - pc
            insn = patched[idx]
            if kind == "b26":
                if delta % 4 != 0 or not (-(1 << 27) <= delta < (1 << 27)):
                    raise ValueError(f"b26 out of range for {target}: {delta}")
                patched[idx] = (insn & 0xFC000000) | ((delta >> 2) & 0x03FFFFFF)
            elif kind == "b19":
                if delta % 4 != 0 or not (-(1 << 20) <= delta < (1 << 20)):
                    raise ValueError(f"b19 out of range for {target}: {delta}")
                patched[idx] = (insn & 0xFF00001F) | (((delta >> 2) & 0x7FFFF) << 5)
            elif kind == "b14":
                if delta % 4 != 0 or not (-(1 << 15) <= delta < (1 << 15)):
                    raise ValueError(f"b14 out of range for {target}: {delta}")
                patched[idx] = (insn & 0xFFF8001F) | (((delta >> 2) & 0x3FFF) << 5)
            elif kind == "adr":
                if not (-(1 << 20) <= delta < (1 << 20)):
                    raise ValueError(f"adr out of range for {target}: {delta}")
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                patched[idx] = (insn & 0x9F00001F) | (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        code_bytes = struct.pack(f"<{len(patched)}I", *patched)
        return code_bytes, bytes(pad_len) + bytes(self.consts), const_off


def write_macho_arm64(
    path: Path,
    code_bytes: bytes,
    rodata_bytes: bytes,
    entry_offset: int = 0,
    const_offset: int | None = None,
) -> None:
    """Emit a self-contained arm64 Mach-O executable with zero imported symbols."""
    PAGE = 0x4000
    code_file_off = 0x1000
    payload = code_bytes + rodata_bytes
    text_end = code_file_off + len(payload)
    text_seg_size = (text_end + PAGE - 1) & ~(PAGE - 1)
    if text_seg_size > 0xC000:
        raise ValueError(f"__TEXT segment too large ({text_seg_size} B); keep binary <= 65536 B")

    if const_offset is None:
        const_offset = len(code_bytes)
    pad_len = const_offset - len(code_bytes)
    const_real_size = len(rodata_bytes) - pad_len

    dylinker_name = b"/usr/lib/dyld\x00"
    dylinker_len = (12 + len(dylinker_name) + 7) & ~7
    lc_dylinker = struct.pack("<3I", 0x0E, dylinker_len, 12) + dylinker_name.ljust(
        dylinker_len - 12, b"\x00"
    )

    # Required by macOS dyld loader; zero symbols imported (nm -u is completely empty).
    dylib_name = b"/usr/lib/libSystem.B.dylib\x00"
    dylib_len = (24 + len(dylib_name) + 7) & ~7
    lc_dylib = struct.pack("<6I", 0x0C, dylib_len, 24, 2, 0x05470000, 0x00010000) + dylib_name.ljust(
        dylib_len - 24, b"\x00"
    )

    nlist = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100000000 + code_file_off + entry_offset)
    strtab = b"\x00_main\x00\x00\x00"
    linkedit_data = nlist + strtab
    linkedit_off = text_seg_size

    lc_pagezero = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0
    )
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text",
        b"__TEXT",
        0x100000000 + code_file_off,
        len(code_bytes),
        code_file_off,
        2,
        0,
        0,
        0x80000400,
        0,
        0,
        0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const",
        b"__TEXT",
        0x100000000 + code_file_off + const_offset,
        const_real_size,
        code_file_off + const_offset,
        4,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    lc_text = (
        struct.pack(
            "<II16sQQQQIIII",
            0x19,
            72 + 160,
            b"__TEXT",
            0x100000000,
            text_seg_size,
            0,
            text_seg_size,
            5,
            5,
            2,
            0,
        )
        + sect_text
        + sect_const
    )
    lc_linkedit = struct.pack(
        "<II16sQQQQIIII",
        0x19,
        72,
        b"__LINKEDIT",
        0x100000000 + text_seg_size,
        PAGE,
        linkedit_off,
        len(linkedit_data),
        1,
        1,
        0,
        0,
    )
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, code_file_off + entry_offset, 0)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000F0000, 0x000F0000, 0)
    lc_symtab = struct.pack(
        "<IIIIII", 0x02, 24, linkedit_off, 1, linkedit_off + len(nlist), len(strtab)
    )
    lc_dysymtab = struct.pack("<20I", 0x0B, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))

    cmds = (
        lc_pagezero
        + lc_text
        + lc_linkedit
        + lc_dylinker
        + lc_dylib
        + lc_main
        + lc_build
        + lc_symtab
        + lc_dysymtab
    )
    hdr = struct.pack(
        "<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 9, len(cmds), 0x00200085, 0
    )
    assert len(hdr) + len(cmds) <= code_file_off

    buf = bytearray(text_seg_size) + bytearray(linkedit_data)
    buf[0 : len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(cmds)] = cmds
    buf[code_file_off : code_file_off + len(payload)] = payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf)
    path.chmod(0o755)
