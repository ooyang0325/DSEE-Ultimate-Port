#!/usr/bin/env python3
"""AArch64 ELF static analysis and annotated disassembler built on capstone + pyelftools."""

from __future__ import annotations

import argparse
import re
import struct
import sys
from pathlib import Path

from capstone import CS_ARCH_ARM64, CS_MODE_ARM, Cs
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection


class Arm64ElfAnalyzer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.raw = path.read_bytes()
        self.fp = path.open("rb")
        self.elf = ELFFile(self.fp)
        self.cs = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
        self.cs.detail = False

        self.sym_by_addr: dict[int, tuple[str, int]] = {}
        self.sym_by_name: dict[str, tuple[int, int]] = {}
        self.got_by_addr: dict[int, str] = {}
        self.plt_by_addr: dict[int, str] = {}
        self.sorted_sym_addrs: list[int] = []

        self._load_symbols()
        self._load_relocs_and_plt()

    def close(self) -> None:
        self.fp.close()

    def vaddr_to_offset(self, vaddr: int) -> int | None:
        for seg in self.elf.iter_segments():
            if seg["p_type"] != "PT_LOAD":
                continue
            start = seg["p_vaddr"]
            end = start + seg["p_filesz"]
            if start <= vaddr < end:
                return seg["p_offset"] + (vaddr - start)
        return None

    def read_vaddr(self, vaddr: int, size: int) -> bytes | None:
        off = self.vaddr_to_offset(vaddr)
        if off is None or off + size > len(self.raw):
            return None
        return self.raw[off : off + size]

    def read_cstring(self, vaddr: int, max_len: int = 128) -> str | None:
        off = self.vaddr_to_offset(vaddr)
        if off is None or off >= len(self.raw):
            return None
        end = self.raw.find(b"\x00", off, min(len(self.raw), off + max_len))
        if end == -1 or end == off:
            return None
        chunk = self.raw[off:end]
        if all(32 <= b < 127 or b in (9, 10, 13) for b in chunk):
            return chunk.decode("ascii", errors="replace")
        return None

    def _load_symbols(self) -> None:
        for sec in self.elf.iter_sections():
            if not isinstance(sec, SymbolTableSection):
                continue
            for sym in sec.iter_symbols():
                val = sym["st_value"]
                size = sym["st_size"]
                name = sym.name
                if val == 0 or not name:
                    continue
                if val not in self.sym_by_addr or size > self.sym_by_addr[val][1]:
                    self.sym_by_addr[val] = (name, size)
                if name not in self.sym_by_name or size > self.sym_by_name[name][1]:
                    self.sym_by_name[name] = (val, size)
        self.sorted_sym_addrs = sorted(self.sym_by_addr.keys())

    def _load_relocs_and_plt(self) -> None:
        dynsym = self.elf.get_section_by_name(".dynsym")
        if dynsym is None:
            return
        for sec in self.elf.iter_sections():
            if not isinstance(sec, RelocationSection):
                continue
            for rel in sec.iter_relocations():
                sym_idx = rel["r_info_sym"]
                if sym_idx == 0:
                    continue
                sym = dynsym.get_symbol(sym_idx)
                if sym and sym.name:
                    self.got_by_addr[rel["r_offset"]] = sym.name

        plt = self.elf.get_section_by_name(".plt")
        if plt is None:
            return
        plt_vaddr = plt["sh_addr"]
        plt_data = plt.data()
        # Scan AArch64 PLT stubs (adrp x16, #got_page; ldr x17, [x16, #off]; add x16, x16, #off; br x17)
        insns = list(self.cs.disasm(plt_data, plt_vaddr))
        for i in range(len(insns) - 2):
            a, b = insns[i], insns[i + 1]
            if a.mnemonic == "adrp" and b.mnemonic == "ldr" and "x16" in a.op_str and "x16" in b.op_str:
                m_page = re.search(r"#0x([0-9a-fA-F]+)", a.op_str)
                m_off = re.search(r"#0x([0-9a-fA-F]+)", b.op_str)
                if m_page:
                    page = int(m_page.group(1), 16)
                    off = int(m_off.group(1), 16) if m_off else 0
                    got_addr = page + off
                    if got_addr in self.got_by_addr:
                        self.plt_by_addr[a.address] = f"{self.got_by_addr[got_addr]}@plt"

    def resolve_target(self, target: str) -> tuple[int, int, str]:
        if target.startswith("0x") or target.startswith("0X"):
            addr = int(target, 16)
            if addr in self.sym_by_addr:
                name, size = self.sym_by_addr[addr]
                return addr, size, name
            return addr, 0, f"sub_{addr:x}"
        if target in self.sym_by_name:
            addr, size = self.sym_by_name[target]
            return addr, size, target
        # Substring fallback
        matches = [(n, v, s) for n, (v, s) in self.sym_by_name.items() if target in n]
        if len(matches) == 1:
            n, v, s = matches[0]
            return v, s, n
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous symbol '{target}', matches:\n"
                + "\n".join(f"  0x{v:08x} ({s:5d}) {n}" for n, v, s in matches[:20])
            )
        raise ValueError(f"Symbol or address not found: {target}")

    def label_for(self, addr: int) -> str | None:
        if addr in self.plt_by_addr:
            return self.plt_by_addr[addr]
        if addr in self.sym_by_addr:
            return self.sym_by_addr[addr][0]
        if addr in self.got_by_addr:
            return f"GOT:{self.got_by_addr[addr]}"
        return None

    def disassemble(self, addr: int, size: int = 0) -> list[str]:
        if size <= 0:
            # Find next symbol address
            for saddr in self.sorted_sym_addrs:
                if saddr > addr:
                    size = min(saddr - addr, 0x2000)
                    break
            if size <= 0:
                size = 0x400
        code = self.read_vaddr(addr, size)
        if code is None:
            raise ValueError(f"Cannot read 0x{size:x} bytes at 0x{addr:x}")

        lines: list[str] = []
        adrp_regs: dict[str, int] = {}

        for insn in self.cs.disasm(code, addr):
            mnem = insn.mnemonic
            ops = insn.op_str
            note = ""

            if mnem == "adrp":
                m = re.match(r"(\w+),\s*#0x([0-9a-fA-F]+)", ops)
                if m:
                    adrp_regs[m.group(1)] = int(m.group(2), 16)
            elif mnem in ("add", "ldr", "ldrsw", "ldrb", "ldrh") and adrp_regs:
                m_add = re.match(r"(\w+),\s*(\w+),\s*#0x([0-9a-fA-F]+)", ops)
                m_ldr = re.match(r"(\w+),\s*\[(\w+)(?:,\s*#0x([0-9a-fA-F]+))?\]", ops)
                m = m_add if mnem == "add" else m_ldr
                if m and m.group(2) in adrp_regs:
                    dst, base, off_hex = m.group(1), m.group(2), m.group(3)
                    off = int(off_hex, 16) if off_hex else 0
                    eff = adrp_regs[base] + off
                    lbl = self.label_for(eff)
                    if lbl:
                        note = f"; 0x{eff:x} <{lbl}>"
                    else:
                        s = self.read_cstring(eff)
                        if s is not None:
                            note = f'; 0x{eff:x} "{s[:80]}"'
                        else:
                            b = self.read_vaddr(eff, 8)
                            if b and len(b) == 8:
                                u64 = struct.unpack("<Q", b)[0]
                                f32 = struct.unpack("<f", b[:4])[0]
                                f64 = struct.unpack("<d", b)[0]
                                note = f"; 0x{eff:x} [u64=0x{u64:x} f32={f32:.6g} f64={f64:.6g}]"
                    if dst in adrp_regs:
                        del adrp_regs[dst]
            elif mnem in ("bl", "b") or mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                m = re.search(r"#0x([0-9a-fA-F]+)", ops)
                if m:
                    tgt = int(m.group(1), 16)
                    lbl = self.label_for(tgt)
                    if lbl:
                        note = f"; <{lbl}>"
                if mnem == "bl":
                    adrp_regs.clear()

            lines.append(f"  0x{insn.address:08x}:  {mnem:<8s} {ops:<38s} {note}".rstrip())
        return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="AArch64 ELF analyzer")
    parser.add_argument("elf", type=Path, help="Path to AArch64 ELF file")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sym = sub.add_parser("symbols", help="List symbols")
    p_sym.add_argument("--filter", "-f", default="", help="Substring filter")

    p_dis = sub.add_parser("disasm", help="Disassemble function or address")
    p_dis.add_argument("target", help="Symbol name (or substring) or 0xADDRESS")
    p_dis.add_argument("--size", type=lambda x: int(x, 0), default=0, help="Override byte size")

    p_str = sub.add_parser("strings", help="Search ASCII strings in .rodata")
    p_str.add_argument("--filter", "-f", default="", help="Case-insensitive substring filter")
    p_str.add_argument("--min-len", type=int, default=4)

    p_dmp = sub.add_parser("dump", help="Dump bytes at virtual address")
    p_dmp.add_argument("vaddr", type=lambda x: int(x, 0))
    p_dmp.add_argument("size", type=lambda x: int(x, 0))
    p_dmp.add_argument("--fmt", choices=["hex", "f32", "u32", "u16", "str"], default="hex")

    args = parser.parse_args()
    az = Arm64ElfAnalyzer(args.elf)
    try:
        if args.cmd == "symbols":
            flt = args.filter.lower()
            for addr in az.sorted_sym_addrs:
                name, size = az.sym_by_addr[addr]
                if not flt or flt in name.lower():
                    print(f"0x{addr:08x}  {size:6d}  {name}")
        elif args.cmd == "disasm":
            addr, size, name = az.resolve_target(args.target)
            use_size = args.size if args.size > 0 else size
            print(f"# {name} @ 0x{addr:08x} (size={use_size})")
            for line in az.disassemble(addr, use_size):
                print(line)
        elif args.cmd == "strings":
            ro = az.elf.get_section_by_name(".rodata")
            if ro is None:
                print("No .rodata section")
                return 1
            base = ro["sh_addr"]
            data = ro.data()
            flt = args.filter.lower()
            for m in re.finditer(rb"[\x20-\x7e]{%d,}" % args.min_len, data):
                s = m.group(0).decode("ascii")
                if not flt or flt in s.lower():
                    print(f"0x{base + m.start():08x}  {s}")
        elif args.cmd == "dump":
            b = az.read_vaddr(args.vaddr, args.size)
            if b is None:
                print(f"Unmapped vaddr 0x{args.vaddr:x}", file=sys.stderr)
                return 1
            if args.fmt == "hex":
                for i in range(0, len(b), 16):
                    chunk = b[i : i + 16]
                    hx = " ".join(f"{x:02x}" for x in chunk)
                    asc = "".join(chr(x) if 32 <= x < 127 else "." for x in chunk)
                    print(f"0x{args.vaddr + i:08x}: {hx:<47s}  {asc}")
            elif args.fmt == "f32":
                vals = struct.unpack(f"<{len(b)//4}f", b[: (len(b) // 4) * 4])
                for i, v in enumerate(vals):
                    print(f"[{i:4d}] 0x{args.vaddr + i*4:08x}: {v:.8g}")
            elif args.fmt == "u32":
                vals = struct.unpack(f"<{len(b)//4}I", b[: (len(b) // 4) * 4])
                for i, v in enumerate(vals):
                    print(f"[{i:4d}] 0x{args.vaddr + i*4:08x}: {v} (0x{v:08x})")
            elif args.fmt == "u16":
                vals = struct.unpack(f"<{len(b)//2}H", b[: (len(b) // 2) * 2])
                for i, v in enumerate(vals):
                    print(f"[{i:4d}] 0x{args.vaddr + i*2:08x}: {v} (0x{v:04x})")
            elif args.fmt == "str":
                print(b.decode("utf-8", errors="replace"))
    finally:
        az.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
