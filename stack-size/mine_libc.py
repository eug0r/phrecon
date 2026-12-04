#!/usr/bin/env python3
"""
mine_libc.py - build the stack-frame-size dataset from musl libc.

WHAT THIS PRODUCES
    dataset.csv, one row per C function:  [ids] + [numeric features] + stack_frame_size

PIPELINE
    1. download + extract a pinned musl release, generate its internal headers
    2. compile every src/*/*.c to an object file (GCC, x86-64, -O0, fixed flags)
    3. disassemble each object with objdump (Intel syntax)
    4. per function: derive the LABEL (bytes reserved by the prologue `sub rsp, imm`)
       and the FEATURES (counts that deliberately do NOT include that instruction)
    5. sanity-check the table and write the CSV

REQUIREMENTS: Linux, gcc, make, binutils (objdump), python3, pandas.

USAGE
    python mine_libc.py --workdir work --out dataset.csv
    python mine_libc.py --opt -O0 -O1 -O2          # more rows (frames differ at -O1+)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd

# =========================================================================== #
# CONFIGURATION - fixed on purpose so the experiment is reproducible
# =========================================================================== #
MUSL_VERSION = "1.2.5"
ARCH = "x86_64"
OPT_LEVELS = ["-O0"]  # rows carry an `opt_level` column, so more levels can be added later

# Compiler flags. The goal is a *plain, comparable* prologue in every function:
BASE_CFLAGS = [
    "-std=c99", "-ffreestanding", "-nostdinc", "-D_XOPEN_SOURCE=700", "-w",  # how musl itself builds
    "-fno-stack-protector",         # no stack canary (would add extra stack slots + instructions)
    "-fno-stack-clash-protection",  # no probing loops for big frames (Ubuntu enables this by default)
    "-fcf-protection=none",         # no `endbr64` at function entry (Ubuntu default)
    "-fno-pie", "-fno-plt", "-fno-builtin",
    "-fno-asynchronous-unwind-tables", "-fno-unwind-tables",  # less noise in the disassembly
]
INCLUDES = [
    f"-Iarch/{ARCH}", "-Iarch/generic", "-Iobj/src/internal",
    "-Isrc/include", "-Isrc/internal", "-Iobj/include", "-Iinclude",
]

# ---------------------------------------------------------------------------
# FEATURE LIST. Every feature is a simple COUNT over the function's assembly.
# Why these? At -O0 GCC keeps *every* variable in memory (no register
# allocation), so the stack frame is essentially "all the local variables,
# temporaries and parameters". A good feature is something that grows when a
# function has more / bigger locals. None of them look at the `sub rsp, N`
# immediate or at any [rbp-offset] VALUE, because that would leak the answer.
# ---------------------------------------------------------------------------
FEATURES = [
    # Bigger functions have more statements -> more variables and temporaries.
    "n_instructions",
    # At -O0 each use of a local is a memory operand like [rbp-0x14]. Many stack
    # references => many/heavily-used locals.
    "n_stack_refs",
    # Stores INTO stack slots = assignments to locals + saved parameters (register
    # spills). Each distinct written variable needs room in the frame.
    "n_stack_stores",
    # Number of DISTINCT stack addresses touched = a direct proxy for "how many
    # scalar variables/temporaries/parameters exist". We count the addresses but
    # never use their offset values (the deepest offset ~ the frame size = leakage).
    "n_stack_slots",
    # Calls need temporaries for results/arguments, and call-heavy functions tend
    # to hold more intermediate values.
    "n_calls",
    # Pushes of callee-saved registers (rbx, r12...). Weak at -O0, kept as a cheap
    # signal for register pressure.
    "n_push",
    # Parameters are copied to the stack right after the prologue. The count of
    # such copies ~ number of parameters, each of which owns a frame slot.
    "n_arg_spills",
    # `lea reg,[rbp-N]` takes the ADDRESS of a local. Scalars are accessed
    # directly, so address-taking mostly means arrays, structs or out-parameters:
    # exactly the big objects that dominate frame size.
    "n_lea_stack",
    # Stack operands with a register index, e.g. [rbp+rax*4-0x30], are array
    # accesses => a local array exists.
    "n_indexed_stack",
    # BYTE PTR stack accesses => char buffers / flags (local char arrays are very
    # common in libc and can be large).
    "n_byte_stack",
    # Control-flow complexity (loops/branches). Weak and strongly correlated with
    # n_instructions, but cheap and well defined.
    "n_basic_blocks",
]
TARGET = "stack_frame_size"
ID_COLS = ["source_id", "function", "source_file", "opt_level"]


# =========================================================================== #
# STEP 1 - obtain and prepare the musl source
# =========================================================================== #
def run(cmd, cwd=None, env=None):
    """Run a command; on failure print the REAL error output and stop."""
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def check_tools():
    for tool in ("gcc", "make", "objdump"):
        if subprocess.run(["which", tool], capture_output=True).returncode != 0:
            sys.exit(f"missing required tool: {tool}")


def prepare_source(workdir: Path, version: str) -> Path:
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / f"musl-{version}"
    if not src.exists():
        tarball = workdir / f"musl-{version}.tar.gz"
        if not tarball.exists():
            url = f"https://musl.libc.org/releases/musl-{version}.tar.gz"
            print(f"[1/4] downloading {url}")
            urllib.request.urlretrieve(url, tarball)
        with tarfile.open(tarball) as tf:
            tf.extractall(workdir)
    if not (src / "obj/include/bits/alltypes.h").exists():
        print("[1/4] configuring musl and generating headers")
        # Native x86_64 host: do NOT pass --target (it would demand x86_64-* cross tools).
        # We only need three generated headers, not a full libc build.
        env = {**os.environ, "CC": "gcc"}
        run(["./configure", "--disable-shared"], cwd=src, env=env)
        run(["make", "obj/include/bits/alltypes.h", "obj/include/bits/syscall.h",
             "obj/src/internal/version.h"], cwd=src, env=env)
    return src


def list_sources(src: Path) -> list[Path]:
    """All src/<dir>/<file>.c, minus generic files musl replaces with x86_64 assembly."""
    overridden = {(p.parent.parent.name, p.stem)
                  for p in (src / "src").glob(f"*/{ARCH}/*")
                  if p.suffix in {".s", ".S", ".c"}}
    return [p for p in sorted((src / "src").glob("*/*.c"))
            if (p.parent.name, p.stem) not in overridden]


# =========================================================================== #
# STEP 2 - compile every file to its own object file
# =========================================================================== #
def _compile_one(job):
    src_root, c_file, opt, out_dir = job
    obj = out_dir / f"{c_file.parent.name}__{c_file.stem}.o"
    cmd = ["gcc", "-c", opt, *BASE_CFLAGS, *INCLUDES,
           str(c_file.relative_to(src_root)), "-o", str(obj)]
    r = subprocess.run(cmd, cwd=src_root, capture_output=True, text=True)
    return c_file, (obj if r.returncode == 0 else None)


def compile_all(src: Path, sources: list[Path], opt: str, workdir: Path, jobs: int):
    out_dir = (workdir.resolve() / "obj" / opt.lstrip("-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = [], []
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        for c_file, obj in ex.map(_compile_one, [(src, s, opt, out_dir) for s in sources]):
            (ok if obj else failed).append((c_file, obj))
    print(f"[2/4] {opt}: compiled {len(ok)}/{len(sources)} files "
          f"({len(failed)} failed and skipped)")
    return ok


# =========================================================================== #
# STEP 3 - disassemble with objdump
# =========================================================================== #
class Insn(NamedTuple):
    addr: int   # offset inside the .text section
    mnem: str   # mnemonic, e.g. "mov"
    ops: str    # operands as text, e.g. "DWORD PTR [rbp-0x14],edi"


FUNC_RE = re.compile(r"^([0-9a-f]+) <([^>]+)>:$")      # "0000000000000000 <strlen>:"
INSN_RE = re.compile(r"^\s*([0-9a-f]+):\t(.*)$")       # "   4:\tmov    rbp,rsp"
PREFIXES = {"rep", "repz", "repnz", "repe", "repne", "lock", "bnd", "notrack",
            "data16", "cs", "ds", "es", "ss", "fs", "gs"}  # instruction prefixes, not mnemonics


def disassemble(obj: Path) -> dict[str, list[Insn]]:
    """Return {function_name: [Insn, ...]} for one object file."""
    out = subprocess.run(
        ["objdump", "-d", "-M", "intel", "--no-show-raw-insn", str(obj)],
        capture_output=True, text=True, check=True).stdout
    funcs: dict[str, list[Insn]] = {}
    cur: Optional[list[Insn]] = None
    for line in out.splitlines():
        m = FUNC_RE.match(line)
        if m:                                   # a new function starts here
            name = m.group(2)
            cur = None if name.startswith(".") else funcs.setdefault(name, [])
            continue
        m = INSN_RE.match(line)
        if not m or cur is None:
            continue
        toks = m.group(2).split("#")[0].split()  # drop objdump's "# comment" tail
        while len(toks) > 1 and toks[0] in PREFIXES:
            toks = toks[1:]
        if not toks:
            continue
        mnem, ops = toks[0], " ".join(toks[1:])
        # nop / `xchg ax,ax` are alignment padding added between functions, not code.
        if mnem.startswith("nop") or (mnem == "xchg" and ops == "ax,ax"):
            continue
        cur.append(Insn(int(m.group(1), 16), mnem, ops))
    return {k: v for k, v in funcs.items() if v}


# =========================================================================== #
# STEP 4 - label + features for ONE function
# =========================================================================== #
STACK_RE = re.compile(r"\[(?:rbp|rsp)[^\]]*\]")                        # any stack-relative operand
STACK_SLOT_RE = re.compile(r"\[((?:rbp|rsp)(?:[+-]0x[0-9a-f]+)?)\]")   # plain [rbp-0x14] / [rsp+0x8]
SUB_RSP_IMM_RE = re.compile(r"^rsp,(0x[0-9a-f]+)$")                    # operand of `sub rsp, 0x20`
JUMP_TARGET_RE = re.compile(r"^([0-9a-f]+)\s*<")                       # "2a <foo+0x2a>" -> 0x2a
INDEXED_STACK_RE = re.compile(r"\[(?:rbp|rsp)\+[a-z0-9]+\*\d")         # [rbp+rax*4-0x30]
BYTE_STACK_RE = re.compile(r"BYTE PTR \[(?:rbp|rsp)")                  # 1-byte stack access
RSP_WRITERS = {"sub", "add", "and", "mov", "lea"}                      # ways code can change rsp
# System V x86-64 argument registers (integer + first 8 SSE), all widths.
ARG_REGS = {"rdi", "edi", "di", "dil", "rsi", "esi", "si", "sil", "rdx", "edx", "dx", "dl",
            "rcx", "ecx", "cx", "cl", "r8", "r8d", "r8w", "r8b", "r9", "r9d", "r9w", "r9b",
            *(f"xmm{i}" for i in range(8))}


def extract_function(insns: list[Insn]) -> tuple[Optional[dict], Optional[str]]:
    """
    Turn one disassembled function into (row, None), or (None, exclusion_reason).

    A typical -O0 x86-64 function looks like this:

        push rbp                  <- [0] frame setup (identical in every function)
        mov  rbp, rsp             <- [1] frame setup
        sub  rsp, 0x20            <- [2] THE LABEL: reserve 32 bytes for locals
        mov  DWORD PTR [rbp-0x14], edi   <- parameters are spilled to the stack
        ...body...
        leave / ret
    """
    # ---- (a) require the standard frame-pointer prologue ------------------- #
    # Without `push rbp; mov rbp,rsp` the prologue is non-standard (hand-written
    # asm, naked functions...), so our label definition would not apply.
    if (len(insns) < 4 or (insns[0].mnem, insns[0].ops) != ("push", "rbp")
            or (insns[1].mnem, insns[1].ops) != ("mov", "rbp,rsp")):
        return None, "no_frame_pointer_prologue"

    # ---- (b) LABEL: the immediate of `sub rsp, imm` ------------------------ #
    # GCC may push callee-saved registers first, so skip over pushes until the
    # first `sub rsp, <immediate>`. Look only at the first few instructions: the
    # prologue is by definition at the start of the function.
    sub_idx, label = None, 0
    for i in range(2, min(len(insns), 10)):
        ins = insns[i]
        m = SUB_RSP_IMM_RE.match(ins.ops) if ins.mnem == "sub" else None
        if m:
            sub_idx, label = i, int(m.group(1), 16)
            break
        if ins.mnem != "push":      # anything else means the prologue is over
            break

    # ---- (c) exclude ambiguous frames -------------------------------------- #
    # Any later change to rsp (alloca / variable-length arrays / re-alignment /
    # extra argument-area adjustments) means the frame is not a single fixed size.
    after = insns[(sub_idx if sub_idx is not None else 1) + 1:]
    if any(x.mnem in RSP_WRITERS and x.ops.startswith("rsp,") for x in after):
        return None, "dynamic_or_extra_rsp_adjust"
    # No `sub rsp` but locals are used: a leaf function using the 128-byte red zone
    # below rsp. It really has locals, yet its "prologue allocation" is 0, which
    # would be a misleading label. Exclude rather than guess.
    if sub_idx is None and any("[rbp-" in x.ops for x in insns):
        return None, "red_zone_ambiguous"

    # ---- (d) FEATURES ------------------------------------------------------- #
    # Remove the three frame-setup instructions from every count: they are the
    # same in every function and `sub rsp,imm` would hand the model the answer
    # (TARGET LEAKAGE). `body` is everything else.
    skip = {0, 1} | ({sub_idx} if sub_idx is not None else set())
    body = [x for i, x in enumerate(insns) if i not in skip]

    # n_stack_slots: distinct plain stack addresses (we keep the text only to tell
    # slots apart; the numeric offsets are never fed to the model).
    slots = {m.group(1) for x in body for m in STACK_SLOT_RE.finditer(x.ops)}

    # n_stack_stores: a `mov*` whose DESTINATION (first operand, Intel syntax) is a
    # stack address. Intel order is "mov dest, src", so split on the first comma.
    stack_stores = sum(1 for x in body
                       if x.mnem.startswith("mov") and STACK_RE.search(x.ops.split(",")[0]))

    # n_arg_spills: GCC -O0 copies each parameter register into its stack slot
    # immediately after the prologue. So: a store to the stack, in the first 12
    # body instructions, whose SOURCE (last operand) is an argument register.
    n_arg_spills = sum(1 for x in body[:12]
                       if x.mnem.startswith("mov")
                       and STACK_RE.search(x.ops.split(",")[0])
                       and x.ops.split(",")[-1] in ARG_REGS)

    # n_basic_blocks: a "leader" starts each block. Leaders are
    #   1) the function entry, 2) every jump target, 3) the instruction after a
    #   jump or `ret` (the fall-through / next block).
    # Block count = number of distinct leaders that are real instruction addresses.
    addrs = {x.addr for x in insns}
    leaders = {insns[0].addr}
    for i, x in enumerate(insns):
        is_jump = x.mnem.startswith("j")          # jmp, je, jne, jg, ...
        if is_jump or x.mnem == "ret":
            if i + 1 < len(insns):
                leaders.add(insns[i + 1].addr)
            if is_jump:
                t = JUMP_TARGET_RE.match(x.ops)   # indirect jumps (jmp rax) have no static target
                if t:
                    leaders.add(int(t.group(1), 16))

    row = {
        "n_instructions": len(body),
        "n_stack_refs": sum(1 for x in body if STACK_RE.search(x.ops)),
        "n_stack_stores": stack_stores,
        "n_stack_slots": len(slots),
        "n_calls": sum(1 for x in body if x.mnem == "call"),
        "n_push": sum(1 for x in body if x.mnem == "push"),
        "n_arg_spills": n_arg_spills,
        "n_lea_stack": sum(1 for x in body if x.mnem == "lea" and STACK_RE.search(x.ops)),
        "n_indexed_stack": sum(1 for x in body if INDEXED_STACK_RE.search(x.ops)),
        "n_byte_stack": sum(1 for x in body if BYTE_STACK_RE.search(x.ops)),
        "n_basic_blocks": len(leaders & addrs),
        TARGET: label,
    }
    return row, None


# =========================================================================== #
# STEP 5 - sanity checks on the finished table
# =========================================================================== #
def sanity_check(df: pd.DataFrame, min_rows: int = 100) -> None:
    """Raise ValueError on hard failures; print warnings for soft ones."""
    errors, warnings = [], []
    needed = ID_COLS + FEATURES + [TARGET]
    miss = [c for c in needed if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns: {miss}")

    # --- hard checks: the dataset is unusable if any of these fail ---
    if len(df) < min_rows:
        errors.append(f"only {len(df)} rows (< {min_rows})")
    if df[needed].isna().any().any():
        errors.append("null values present")
    for c in FEATURES + [TARGET]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            errors.append(f"column {c} is not numeric")
    if (df[FEATURES + [TARGET]] < 0).any().any():
        errors.append("negative values present")
    if df.duplicated(["source_id", "opt_level"]).any():
        errors.append("duplicate (source_id, opt_level) rows")
    if (df["n_instructions"] < 1).any():
        errors.append("function with zero instructions")
    if (df[TARGET] > (1 << 20)).any():
        errors.append("stack frame larger than 1 MiB (parse error?)")
    # Leakage guard: a feature almost perfectly correlated with the label would
    # mean we accidentally encoded the answer.
    corr = df[FEATURES].corrwith(df[TARGET]).abs()
    leaks = corr[corr > 0.99]
    if len(leaks):
        errors.append(f"possible target leakage (|corr| > 0.99): {list(leaks.index)}")

    # --- soft checks: worth a look but not fatal ---
    if (df[TARGET] % 8 != 0).mean() > 0.01:
        warnings.append("more than 1% of frame sizes are not multiples of 8")
    if (df[TARGET] == 0).mean() > 0.5:
        warnings.append("more than half of the labels are 0")
    for c in FEATURES:
        if df[c].nunique() <= 1:
            warnings.append(f"feature {c} is constant")

    print("\n[sanity] rows:", len(df), "| functions:", df["source_id"].nunique(),
          "| source files:", df["source_file"].nunique())
    print("[sanity] label summary (bytes):")
    print(df[TARGET].describe().round(1).to_string())
    print("[sanity] |corr| of each feature with label:")
    print(corr.round(3).to_string())
    for w in warnings:
        print("[sanity] WARNING:", w)
    if errors:
        raise ValueError("sanity check failed: " + "; ".join(errors))
    print("[sanity] all hard checks passed")


# =========================================================================== #
# Orchestration
# =========================================================================== #
def build_dataset(workdir: Path, version: str, opts: list[str], jobs: int) -> pd.DataFrame:
    check_tools()
    src = prepare_source(workdir, version)
    sources = list_sources(src)
    rows, excluded = [], Counter()
    for opt in opts:
        objs = compile_all(src, sources, opt, workdir, jobs)
        print(f"[3/4] disassembling and extracting features ({opt})")
        for c_file, obj in objs:
            rel = str(c_file.relative_to(src))
            for name, insns in disassemble(obj).items():
                row, reason = extract_function(insns)
                if row is None:
                    excluded[reason] += 1
                    continue
                # source_id = file::function is the identity used for group-wise splitting
                row.update(source_id=f"{rel}::{name}", function=name,
                           source_file=rel, opt_level=opt)
                rows.append(row)
    print("[3/4] excluded functions:", dict(excluded) or "none")
    return pd.DataFrame(rows)[ID_COLS + FEATURES + [TARGET]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workdir", type=Path, default=Path("work"))
    ap.add_argument("--out", type=Path, default=Path("dataset.csv"))
    ap.add_argument("--version", default=MUSL_VERSION)
    ap.add_argument("--opt", nargs="+", default=OPT_LEVELS)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    df = build_dataset(args.workdir, args.version, args.opt, args.jobs)
    sanity_check(df)
    df.to_csv(args.out, index=False)
    print(f"[4/4] wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()