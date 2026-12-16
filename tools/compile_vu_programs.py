#!/usr/bin/env python3
"""Compile VU1 microprogram routines to C++ from locally recorded microcode.

Inputs are directories written by a run with PS2_VU_PROGRAM_PROFILE set: 16 KiB
VU1 code images named vu1-<hash>.code and an entries.txt of "<hash> <pc>"
lines. A routine is the code reachable from one entry through branches; calls
and register jumps end it, and their targets become routines of their own.
The output is generated from game microcode and must stay local.
"""

import argparse
import struct
from pathlib import Path

CODE_SIZE = 16384
PAIRS = CODE_SIZE // 8
# Run::kMaxBlockPairs: each block reserves flag queue room for its pairs.
MAX_BLOCK_PAIRS = 128
# Pairs compiled as one function; longer routines are compiled in chunks.
# Optimizers slow down sharply on long functions: MSVC 14.51 spent an hour
# on one 498-pair routine, most of it in a single SSA pass, and 18 seconds
# on 127 pairs.
MAX_ROUTINE_PAIRS = 256
BRANCHES = {0x20, 0x21, 0x24, 0x25, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F}
CONDITIONAL = {0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F}
CALLS = {0x21, 0x25}
REGISTER_JUMPS = {0x24, 0x25}
LOWER_OPS = {0x00, 0x01, 0x04, 0x05, 0x08, 0x09, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
             0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C} | BRANCHES
LOWER_DIRECT = {0x30, 0x31, 0x32, 0x34, 0x35}
# The EFU operations and WAITP; 0x77 and 0x7F are unassigned.
EFU_SPECIAL = set(range(0x70, 0x77)) | set(range(0x78, 0x7F))
LOWER_SPECIAL = {0x30, 0x31, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D,
                 0x3E, 0x3F, 0x64, 0x68, 0x69, 0x6C} | EFU_SPECIAL
FDIV_SPECIAL = {0x38, 0x39, 0x3A, 0x3B}


def upper_supported(upper):
    op = upper & 0x3F
    if op <= 0x2F:
        return True
    if op < 0x3C:
        return False
    special = (upper & 3) | ((upper >> 4) & 0x7C)
    return special <= 0x2A or special in (0x2C, 0x2D, 0x2E, 0x2F, 0x30)


def lower_special(lower):
    return (lower & 3) | ((lower >> 4) & 0x7C)


def lower_supported(lower):
    if lower in (0, 0x8000033C):
        return True
    op = lower >> 25
    if op in LOWER_OPS:
        return True
    if op != 0x40:
        return False
    direct = lower & 0x3F
    if direct in LOWER_DIRECT:
        return True
    return direct >= 0x3C and lower_special(lower) in LOWER_SPECIAL


class Pair:
    __slots__ = ("lower", "upper")

    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

    @property
    def immediate(self):
        return bool(self.upper & 0x80000000)

    @property
    def ebit(self):
        return bool(self.upper & 0x40000000)

    @property
    def op(self):
        return None if self.immediate else self.lower >> 25

    @property
    def branch(self):
        return self.op in BRANCHES

    @property
    def supported(self):
        return upper_supported(self.upper) and (self.immediate or lower_supported(self.lower))

    @property
    def word(self):
        return self.lower | (self.upper << 32)

    def branch_target(self, index):
        offset = self.lower & 0x7FF
        if offset & 0x400:
            offset -= 0x800
        return (index + 1 + offset) & (PAIRS - 1)

    def stall_bound(self):
        """Cycles the pair can take, stalls included, ignoring PATH1 waits."""
        bound = 5
        if self.immediate or self.lower >> 25 != 0x40 or (self.lower & 0x3F) < 0x3C:
            return bound
        special = lower_special(self.lower)
        if special in FDIV_SPECIAL:
            bound += 13
        if special in EFU_SPECIAL:
            bound += 54
        if special == 0x6C:
            bound += 8192
        return bound


def load_images(directories, parser):
    images = {}
    entries = []
    for directory in directories:
        listing = directory / "entries.txt"
        if not listing.is_file():
            parser.error(f"{directory}: no entries.txt; record with PS2_VU_PROGRAM_PROFILE")
        for number, line in enumerate(listing.read_text().splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            try:
                name, pc = fields[0], int(fields[1], 16)
            except (IndexError, ValueError):
                parser.error(f"{listing}:{number}: expected '<hash> <pc>'")
            if name not in images:
                data = (directory / f"vu1-{name}.code").read_bytes()
                if len(data) != CODE_SIZE:
                    parser.error(f"{directory}/vu1-{name}.code: expected a 16 KiB VU1 code image")
                images[name] = [Pair(*struct.unpack_from("<II", data, i)) for i in range(0, CODE_SIZE, 8)]
            if pc % 8 or pc >= CODE_SIZE:
                parser.error(f"{listing}:{number}: invalid entry {pc:#x}")
            entries.append((name, pc // 8))
    return images, entries


def constant_target(pairs, block_start, jump_index):
    """Resolve a register jump set by IADDIU from VI0 earlier in its block."""
    reg = (pairs[jump_index].lower >> 11) & 15
    if reg == 0:
        return 0
    for index in range(jump_index - 1, block_start - 1, -1):
        pair = pairs[index]
        if pair.immediate:
            continue
        lower = pair.lower
        op = lower >> 25
        writes = None
        if op in (0x04, 0x08, 0x09):
            writes = (lower >> 16) & 15
        elif op in (0x14, 0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C):
            writes = (lower >> 16) & 15
        elif op in (0x10, 0x12, 0x13):
            writes = 1
        elif op == 0x40:
            direct = lower & 0x3F
            if direct in (0x30, 0x31, 0x34, 0x35):
                writes = (lower >> 6) & 15
            elif direct == 0x32:
                writes = (lower >> 16) & 15
            elif direct >= 0x3C:
                special = lower_special(lower)
                if special in (0x34, 0x36):
                    writes = (lower >> 11) & 15
                elif special in (0x35, 0x37, 0x3C, 0x3E, 0x68, 0x69):
                    writes = (lower >> 16) & 15
        if writes != reg:
            continue
        if op == 0x08 and (lower >> 11) & 15 == 0:
            return ((lower & 0x7FF) | ((lower >> 10) & 0x7800)) & (PAIRS - 1)
        return None
    return None


class Routine:
    def __init__(self, pairs, entry):
        self.pairs = pairs
        self.entry = entry
        self.blocks = {}   # start -> (pair indices, terminator)
        self.calls = set() # further routine entries this one can reach
        self.build()

    def terminates(self, index):
        """Why the straight line from index cannot simply continue, if at all."""
        pair = self.pairs[index]
        if not pair.supported or index + 1 >= PAIRS:
            return ("leave",)
        if pair.branch or pair.ebit:
            delay = self.pairs[index + 1]
            if not delay.supported or delay.branch or delay.ebit or index + 2 > PAIRS:
                return ("leave",)
        return None

    def build(self):
        leaders = {self.entry}
        work = [self.entry]
        visited = set()
        while work:
            index = work.pop()
            while index not in visited:
                visited.add(index)
                if self.terminates(index):
                    break
                pair = self.pairs[index]
                if pair.branch:
                    op = pair.op
                    targets = []
                    if op in (0x20,) + tuple(CONDITIONAL):
                        targets.append(pair.branch_target(index))
                    if op in CONDITIONAL:
                        targets.append(index + 2)
                    if not pair.ebit:
                        for target in targets:
                            if target not in leaders:
                                leaders.add(target)
                                work.append(target)
                    break
                if pair.ebit:
                    break
                index += 1
                if index >= PAIRS:
                    break
        pending = sorted(leaders)
        while pending:
            start = pending.pop()
            if start in self.blocks:
                continue
            self.blocks[start] = body, terminator = self.walk(start, leaders)
            # A long straight run was cut; the rest becomes a block of its own.
            if terminator[0] == "fall" and terminator[1] not in leaders:
                leaders.add(terminator[1])
                pending.append(terminator[1])

    def walk(self, start, leaders):
        body = []
        index = start
        while True:
            # Room for a branch and its delay slot must remain.
            if len(body) >= MAX_BLOCK_PAIRS - 1:
                return body, ("fall", index)
            reason = self.terminates(index)
            if reason:
                return body, ("leave", index)
            pair = self.pairs[index]
            if pair.branch:
                body += [index, index + 1]
                op = pair.op
                after = index + 2
                if op in REGISTER_JUMPS:
                    target = constant_target(self.pairs, start, index)
                    if op in CALLS:
                        self.calls.add(after)
                    if target is not None:
                        self.calls.add(target)
                    kind = "call" if op in CALLS else "jump"
                    return body, (kind, target, pair.ebit)
                target = pair.branch_target(index)
                if op == 0x21:
                    self.calls.update((target, after))
                    return body, ("call", target, pair.ebit)
                if pair.ebit:
                    return body, ("end-branch", target, op in CONDITIONAL, after)
                if op == 0x20:
                    return body, ("goto", target)
                return body, ("cond", target, after)
            if pair.ebit:
                body += [index, index + 1]
                return body, ("end", index + 2)
            body.append(index)
            index += 1
            if index in leaders:
                return body, ("fall", index)

    def footprint(self):
        indices = set()
        for body, terminator in self.blocks.values():
            indices.update(body)
            if terminator[0] == "leave":
                indices.add(terminator[1])
        return sorted(indices)

    def key(self):
        return (self.entry, tuple((i, self.pairs[i].word) for i in self.footprint()))


def fnv(values):
    value = 14695981039346656037
    for item in values:
        for byte in struct.pack("<Q", item):
            value = ((value ^ byte) * 1099511628211) & (2**64 - 1)
    return value


def pc(index):
    return f"0x{(index * 8) & (CODE_SIZE - 1):04X}u"


def successors(terminator):
    """The blocks a block continues at within its routine, straight line first."""
    kind = terminator[0]
    if kind in ("fall", "goto"):
        return [terminator[1]]
    if kind == "cond":
        return [terminator[2], terminator[1]]
    return []


def loops(routine):
    """Each block's strongly connected component, as a frozenset of block starts."""
    # Tarjan's algorithm without recursion: a routine can chain over a
    # thousand blocks, deeper than Python's recursion limit.
    index, low, stack, on_stack, component = {}, {}, [], set(), {}
    path = []

    def enter(start):
        index[start] = low[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        path.append((start, iter(successors(routine.blocks[start][1]))))

    for root in sorted(routine.blocks):
        if root in index:
            continue
        enter(root)
        while path:
            start, targets = path[-1]
            target = next(targets, None)
            if target is not None:
                if target not in index:
                    enter(target)
                elif target in on_stack:
                    low[start] = min(low[start], index[target])
                continue
            path.pop()
            if path:
                parent = path[-1][0]
                low[parent] = min(low[parent], low[start])
            if low[start] == index[start]:
                members = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    members.append(member)
                    if member == start:
                        break
                for member in members:
                    component[member] = frozenset(members)
    return component


def partition(routine, max_pairs):
    """Cut a routine's blocks, in depth-first order, into runs of at most max_pairs pairs.

    A loop that fits in one run stays in one, so that no iteration changes chunks.
    """
    order, seen, work = [], set(), [routine.entry]
    while work:
        start = work.pop()
        if start in seen:
            continue
        seen.add(start)
        order.append(start)
        work.extend(reversed(successors(routine.blocks[start][1])))
    component = loops(routine)
    size_of = lambda starts: sum(len(routine.blocks[start][0]) for start in starts)
    chunks, size, placed = [[]], 0, set()
    for start in order:
        if start in placed:
            continue
        unit = [start]
        if len(component[start]) > 1 and size_of(component[start]) <= max_pairs:
            unit = [member for member in order if member in component[start]]
        pairs = size_of(unit)
        if chunks[-1] and size + pairs > max_pairs:
            chunks.append([])
            size = 0
        chunks[-1].extend(unit)
        placed.update(unit)
        size += pairs
    return chunks


def is_fmac_upper(pair):
    op = pair.upper & 0x3F
    code = op if op < 0x3C else ((pair.upper & 3) | ((pair.upper >> 4) & 0x7C))
    if (0x10 <= code <= 0x17) or code in (0x1D, 0x1F):
        return False
    if op < 0x3C:
        return code not in (0x2B, 0x2F)
    return code not in (0x2F, 0x30)


def fmac_writes_flags(pair):
    return is_fmac_upper(pair) and ((pair.upper >> 21) & 15) != 0


def is_clip_upper(pair):
    return (pair.upper & 0x3F) >= 0x3C and ((pair.upper & 3) | ((pair.upper >> 4) & 0x7C)) == 0x1F


def is_mac_reader(pair):
    return pair.op in (0x18, 0x1A, 0x1B)


def is_status_op(pair):
    return pair.op in (0x14, 0x15, 0x16, 0x17)


def is_lower_flag_writer(pair):
    return pair.op in (0x11, 0x15)


def is_store_or_kick(pair):
    if pair.immediate:
        return False
    op = pair.op
    if op in (0x01, 0x05):
        return True
    if op == 0x40 and (pair.lower & 0x3F) >= 0x3C:
        return lower_special(pair.lower) in (0x35, 0x37, 0x3F, 0x6C)
    return False


def compute_dead_flags(routines):
    """Compute (has_status, entry_live_in) across all compiled routines.

    Returns (status_set, block_dead_fmacs, block_flag_writes) keyed by id(routine).
    If a routine (or a callee it reaches) touches Status, all FMAC flags stay live.
    Otherwise backward liveness tracks the minimum pair distance to a MAC reader;
    any FMAC at distance >= 4 pairs kills earlier MAC flag writes. The flags a program
    leaves behind stay live, as they do where a routine is left: the next program starts
    from the state the interpreter would have kept.
    """
    entry_has_status = {}
    entry_live_in = {}
    routine_list = list(routines.values())

    for r in routine_list:
        if any(is_status_op(r.pairs[i]) for i in r.footprint()):
            entry_has_status[r.entry] = True

    changed = True
    while changed:
        changed = False
        for r in routine_list:
            if not entry_has_status.get(r.entry, False):
                for call_target in r.calls:
                    if entry_has_status.get(call_target, False):
                        entry_has_status[r.entry] = True
                        changed = True
                        break
            if entry_has_status.get(r.entry, False):
                if entry_live_in.get(r.entry) != 0:
                    entry_live_in[r.entry] = 0
                    changed = True
                continue

            block_in = {}
            bchanged = True
            while bchanged:
                bchanged = False
                for start, (body, term) in r.blocks.items():
                    kind = term[0]
                    if kind in ("fall", "goto", "cond"):
                        ks = [block_in[s] for s in successors(term) if s in block_in]
                        k = min(ks) if ks else None
                    elif kind in ("leave", "end", "end-branch"):
                        k = 0
                    elif kind in ("call", "jump"):
                        if term[2]:
                            k = 0
                        elif term[1] is None:
                            k = 0
                        else:
                            k = entry_live_in.get(term[1])
                    else:
                        k = None

                    for idx in reversed(body):
                        p = r.pairs[idx]
                        if fmac_writes_flags(p):
                            if k is not None:
                                k = None if k >= 3 else k + 1
                        elif k is not None:
                            k = min(k + 1, 3)
                        if is_mac_reader(p):
                            k = 0
                    if k is not None and (start not in block_in or k < block_in[start]):
                        block_in[start] = k
                        bchanged = True
            if r.entry in block_in:
                k = block_in[r.entry]
                old = entry_live_in.get(r.entry)
                if old is None or k < old:
                    entry_live_in[r.entry] = k
                    changed = True

    routine_dead = {}
    routine_flag_writes = {}
    for r in routine_list:
        has_status = entry_has_status.get(r.entry, False)
        if has_status:
            routine_dead[id(r)] = {start: set() for start in r.blocks}
            fw = {}
            for start, (body, _) in r.blocks.items():
                count = 0
                for idx in body:
                    p = r.pairs[idx]
                    if is_clip_upper(p) or fmac_writes_flags(p):
                        count += 1
                    if is_lower_flag_writer(p):
                        count += 1
                fw[start] = count
            routine_flag_writes[id(r)] = fw
            continue

        block_in = {}
        bchanged = True
        while bchanged:
            bchanged = False
            for start, (body, term) in r.blocks.items():
                kind = term[0]
                if kind in ("fall", "goto", "cond"):
                    ks = [block_in[s] for s in successors(term) if s in block_in]
                    k = min(ks) if ks else None
                elif kind in ("leave", "end", "end-branch"):
                    k = 0
                elif kind in ("call", "jump"):
                    if term[2]:
                        k = 0
                    elif term[1] is None:
                        k = 0
                    else:
                        k = entry_live_in.get(term[1])
                else:
                    k = None
                for idx in reversed(body):
                    p = r.pairs[idx]
                    if fmac_writes_flags(p):
                        if k is not None:
                            k = None if k >= 3 else k + 1
                    elif k is not None:
                        k = min(k + 1, 3)
                    if is_mac_reader(p):
                        k = 0
                if k is not None and (start not in block_in or k < block_in[start]):
                    block_in[start] = k
                    bchanged = True

        dead_map = {}
        fw_map = {}
        for start, (body, term) in r.blocks.items():
            kind = term[0]
            if kind in ("fall", "goto", "cond"):
                ks = [block_in[s] for s in successors(term) if s in block_in]
                k = min(ks) if ks else None
            elif kind in ("leave", "end", "end-branch"):
                k = 0
            elif kind in ("call", "jump"):
                if term[2]:
                    k = 0
                elif term[1] is None:
                    k = 0
                else:
                    k = entry_live_in.get(term[1])
            else:
                k = None

            dead_set = set()
            count = 0
            for idx in reversed(body):
                p = r.pairs[idx]
                if is_clip_upper(p):
                    count += 1
                if is_lower_flag_writer(p):
                    count += 1
                if fmac_writes_flags(p):
                    if k is None:
                        dead_set.add(idx)
                    else:
                        count += 1
                        k = None if k >= 3 else k + 1
                else:
                    if is_fmac_upper(p) and k is None:
                        dead_set.add(idx)
                    if k is not None:
                        k = min(k + 1, 3)
                if is_mac_reader(p):
                    k = 0
            dead_map[start] = dead_set
            fw_map[start] = count
        routine_dead[id(r)] = dead_map
        routine_flag_writes[id(r)] = fw_map

    return routine_dead, routine_flag_writes


def emit_routine(routine, name, max_pairs, dead_flags_map=None, flag_writes_map=None, block_sync_kick=False):
    pairs = routine.pairs
    # The entry block comes first; every other block is reached by goto.
    blocks = sorted(routine.blocks, key=lambda start: start != routine.entry)
    chunks = [blocks]
    if sum(len(body) for body, _ in routine.blocks.values()) > max_pairs:
        chunks = partition(routine, max_pairs)
    chunk_of = {start: index for index, chunk in enumerate(chunks) for start in chunk}
    # Where each chunk can be entered: its first block, then blocks other chunks branch to.
    entries = [[chunk[0]] for chunk in chunks]
    for start, (_, terminator) in sorted(routine.blocks.items()):
        for target in successors(terminator):
            chunk = chunk_of[target]
            if chunk != chunk_of[start] and target not in entries[chunk]:
                entries[chunk].append(target)
    targets = {start for entry in entries for start in entry[1:]}
    for start, (_, terminator) in routine.blocks.items():
        targets.update(target for target in successors(terminator) if chunk_of[target] == chunk_of[start])
    assert len(chunks) < 256 and all(len(entry) < 256 for entry in entries)

    def jump(source, target):
        chunk = chunk_of[target]
        if chunk == chunk_of[source]:
            return f"goto b_{target:04x};"
        # The routine's own function continues with the chunk holding the target.
        return f"return p.exit(0x{0x10000 | chunk << 8 | entries[chunk].index(target):05X}u);"

    # Pairs are named by block and position, which lets each one see the pairs
    # issued before it in the block.
    tables = []
    lines = []

    def emit_block(start):
        body, terminator = routine.blocks[start]
        table = f"{name}_{start:04x}"
        if body:
            words = ", ".join(f"0x{pairs[i].word:016x}ull" for i in body)
            tables.append(f"constexpr Block<{len(body)}> {table}{{{pc(start)}, {{{words}}}}};")

        def emit_pair(index, next_pc, checked=True):
            skip_flags = dead_flags_map is not None and index in dead_flags_map[start]
            if dead_flags_map is not None or block_sync_kick:
                sf = "true" if skip_flags else "false"
                dk = "true" if block_sync_kick else "false"
                call = f"p.pair<{table}, {index - start}, {sf}, {dk}>({next_pc})"
            else:
                call = f"p.pair<{table}, {index - start}>({next_pc})"
            can_stale = checked and (not block_sync_kick or is_store_or_kick(pairs[index]))
            # A GIF callback that rewrote microcode sends the rest to the interpreter.
            return f"    if (!{call}) return p.leaveStale();" if can_stale else f"    {call};"

        def emit_block_sync(next_pc):
            if block_sync_kick and body:
                lines.append(f"    if (!p.syncBlockKick({next_pc})) return p.leaveStale();")

        margin = sum(pairs[i].stall_bound() for i in body) + 1
        if start in targets:
            lines.append(f"b_{start:04x}:")
        if flag_writes_map is not None:
            fw = flag_writes_map[start]
            lines.append(f"    if (!p.fits<{margin}u, {len(body)}u, {fw}u>()) return p.leave({pc(start)});")
        else:
            lines.append(f"    if (!p.fits<{margin}u, {len(body)}u>()) return p.leave({pc(start)});")
        kind = terminator[0]
        tail = [] if kind in ("fall", "leave") else body[-2:]
        for index in body[:len(body) - len(tail)]:
            lines.append(emit_pair(index, pc(index + 1)))
        if kind == "leave":
            emit_block_sync(pc(terminator[1]))
            lines.append(f"    return p.leave({pc(terminator[1])});")
            return
        if kind == "fall":
            emit_block_sync(pc(terminator[1]))
            lines.append(f"    {jump(start, terminator[1])}")
            return

        first, delay = tail
        if kind == "end":
            # Once the delay slot has issued the program is over either way.
            lines.append(emit_pair(first, pc(delay)))
            lines.append(emit_pair(delay, pc(terminator[1]), checked=False))
            lines.append(f"    return p.end({pc(terminator[1])});")
            return

        # A branch and its delay slot. The E bit on the branch ends the program
        # once the delay slot has issued.
        if kind in ("call", "jump"):
            target = pc(terminator[1]) if terminator[1] is not None else "p.jumpTarget()"
            ending = terminator[2]
        else:
            target = pc(terminator[1])
            ending = kind == "end-branch"
        conditional = kind == "cond" or (kind == "end-branch" and terminator[2])
        after = f"(p.taken() ? {target} : {pc(delay + 1)})" if conditional else target
        lines.append(emit_pair(first, pc(delay)))
        lines.append(emit_pair(delay, after, checked=not ending))
        if ending:
            lines.append(f"    return p.end({after});")
        elif kind in ("call", "jump"):
            emit_block_sync(after)
            lines.append(f"    return p.exit({after});")
        elif kind == "goto":
            emit_block_sync(after)
            lines.append(f"    {jump(start, terminator[1])}")
        else:
            emit_block_sync(after)
            lines.append(f"    if (p.taken()) {jump(start, terminator[1])}")
            lines.append(f"    {jump(start, terminator[2])}")

    if len(chunks) == 1:
        lines += [f"uint32_t {name}(Run &run, uint64_t budgetEnd)", "{", "    Frame p(run, budgetEnd);"]
        for start in blocks:
            emit_block(start)
        lines.append("}")
        return tables + lines

    # Optimizers take far longer than linear time on long functions, so a
    # long routine is compiled as chunks of at most max_pairs pairs. A chunk
    # hands over by returning 0x1CCEE, chunk CC entered at EE, which no PC is.
    for index, chunk in enumerate(chunks):
        lines += [f"static PS2_VU_CHUNK uint32_t {name}_c{index}(Run &run, uint64_t budgetEnd, uint32_t entry)",
                  "{", "    Frame p(run, budgetEnd);"]
        if len(entries[index]) > 1:
            lines += ["    switch (entry)", "    {"]
            lines += [f"    case {number}u: goto b_{start:04x};" for number, start in enumerate(entries[index]) if number]
            lines += ["    default: break;", "    }"]
        for start in chunk:
            emit_block(start)
        lines += ["}", ""]
    lines += [f"uint32_t {name}(Run &run, uint64_t budgetEnd)", "{",
              f"    uint32_t next = {name}_c0(run, budgetEnd, 0u);",
              "    while (next >= 0x10000u)", "    {",
              "        const uint32_t entry = next & 0xFFu;",
              "        switch ((next >> 8u) & 0xFFu)", "        {"]
    lines += [f"        case {index}u: next = {name}_c{index}(run, budgetEnd, entry); break;" for index in range(1, len(chunks))]
    lines += [f"        default: next = {name}_c0(run, budgetEnd, entry); break;", "        }", "    }", "    return next;", "}"]
    return tables + lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="registry include; declarations and shards are written beside it")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--max-routine-pairs", type=int, default=MAX_ROUTINE_PAIRS,
                        help="pairs compiled as one function; longer routines are cut into chunks")
    parser.add_argument("--dead-flags", action="store_true",
                        help="elide dead MAC/Status flag updates when no reachable instruction reads them")
    parser.add_argument("--block-sync-kick", action="store_true",
                        help="defer non-store/non-kick XGKICK syncs to block exits")
    parser.add_argument("profiles", type=Path, nargs="*")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")
    if args.max_routine_pairs < MAX_BLOCK_PAIRS:
        parser.error(f"--max-routine-pairs must be at least {MAX_BLOCK_PAIRS}")

    images, entries = load_images(args.profiles, parser)
    routines = {}
    for name, entry in entries:
        pairs = images[name]
        work, seen = [entry], set()
        while work:
            start = work.pop()
            if start in seen or start >= PAIRS:
                continue
            seen.add(start)
            routine = Routine(pairs, start)
            routines.setdefault(routine.key(), routine)
            work.extend(routine.calls)

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    header = "// Generated from local VU1 microcode; do not distribute game data.\n"
    ordered = sorted(routines.items(), key=lambda item: (item[0][0], fnv(w for _, w in item[0][1])))
    names = [f"r_{fnv(w for _, w in key[1]):016x}_{i}" for i, (key, _) in enumerate(ordered)]

    registry = [header]
    externs = [header, "namespace ps2_vu_program::generated\n{\n"]
    shards = [[header, '#include "ps2_vu1_program.h"\n\n', "namespace ps2_vu_program::generated\n{\n"]
              for _ in range(args.shards)]
    # Compile time follows pair count, so fill the lightest shard first,
    # biggest routines first.
    load = [0] * args.shards
    assigned = {}
    for (key, routine), name in sorted(zip(ordered, names), key=lambda item: (-len(item[0][1].footprint()), item[1])):
        lightest = load.index(min(load))
        assigned[name] = lightest
        load[lightest] += len(routine.footprint())
    routine_dead, routine_flag_writes = (
        compute_dead_flags(routines) if args.dead_flags else ({}, {})
    )
    for (key, routine), name in zip(ordered, names):
        footprint = routine.footprint()
        externs.append(f"extern const uint16_t {name}_pairs[];\n")
        externs.append(f"extern const uint64_t {name}_words[];\n")
        externs.append(f"uint32_t {name}(Run &, uint64_t);\n")
        registry.append(f"{{{pc(routine.entry)}, {len(footprint)}u, generated::{name}_pairs, "
                        f"generated::{name}_words, &generated::{name}}},\n")
        shard = shards[assigned[name]]
        shard.append(f"extern const uint16_t {name}_pairs[] = {{"
                     + ", ".join(str(i) for i in footprint) + "};\n")
        shard.append(f"extern const uint64_t {name}_words[] = {{"
                     + ", ".join(f"0x{routine.pairs[i].word:016x}ull" for i in footprint) + "};\n")
        df = routine_dead.get(id(routine)) if args.dead_flags else None
        fw = routine_flag_writes.get(id(routine)) if args.dead_flags else None
        shard.append("\n".join(emit_routine(routine, name, args.max_routine_pairs, df, fw, args.block_sync_kick)) + "\n\n")
    externs.append("}\n")
    for shard in shards:
        shard.append("}\n")
        if any("PS2_VU_CHUNK" in part for part in shard):
            # A chunk inlined into its routine would make the long function again.
            shard.insert(2, "#if defined(_MSC_VER)\n#define PS2_VU_CHUNK __declspec(noinline)\n#else\n"
                            "#define PS2_VU_CHUNK __attribute__((noinline))\n#endif\n\n")

    output.write_text("".join(registry))
    output.with_name(output.stem + "_extern.inc").write_text("".join(externs))
    for index, shard in enumerate(shards):
        output.with_name(f"{output.stem}_{index}.cpp").write_text("".join(shard))
    pair_total = sum(len(r.footprint()) for r in routines.values())
    print(f"compile_vu_programs: {len(routines)} routines, {pair_total} pairs from "
          f"{len(entries)} entries in {len(images)} images")


if __name__ == "__main__":
    main()
