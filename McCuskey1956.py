"""Quine-McCluskey (1956) circuit generator with configurable SOP composite scoring and terminal charts.

Fully self-contained: needs only the Python standard library (no genetic_algo.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

MIN_INPUTS, MAX_INPUTS = 1, 8
DEFAULT_TIME_LIMIT = 10.0
DEFAULT_OUT_DIR = Path("results") / "qm_circuits"
MAX_FILENAME_LENGTH = 100

SCORE_WEIGHTS: dict[str, float] = {
    "logic_depth": 0.10,
    "gate_count": 0.85,
    "switching_activity": 0.05,
}


def _order_gates(circuit):
    """Follow node names back from the output; return active gates in topological order."""
    driver = {}
    for kind in ("not", "and", "or"):
        for gate in circuit[kind]:
            node = gate["out"]
            if node in driver or node in circuit["inputs"]:
                raise RuntimeError(f"node {node} is driven more than once")
            driver[node] = (kind, gate)

    known = set(circuit["inputs"])
    order = []

    def visit(node, visiting=()):
        if node in known:
            return
        if node in visiting:
            raise RuntimeError(f"loop detected through node {node}")
        if node not in driver:
            raise RuntimeError(
                f"node {node} is not an input and no gate drives it")
        kind, gate = driver[node]
        for field_name in ("in", "in_1", "in_2"):
            if field_name in gate:
                visit(gate[field_name], visiting + (node,))
        known.add(node)
        order.append((kind, gate))

    visit(circuit["output"])
    return order


def check_circuit(circuit, target):
    """Check a circuit (dict form) against a target string of '0', '1', 'd'.

    Returns a list of (row, expected, got) for every wrong row (empty = correct).
    """
    order = _order_gates(circuit)
    names = circuit["inputs"]
    n = len(names)
    out_node = circuit["output"]

    wrong = []
    for row, ch in enumerate(target):
        if ch == "d":
            continue
        values = {name: (row >> (n - 1 - i)) & 1 for i,
                  name in enumerate(names)}
        for kind, gate in order:
            if kind == "not":
                values[gate["out"]] = 0 if values[gate["in"]] == 1 else 1
            elif kind == "and":
                values[gate["out"]] = values[gate["in_1"]
                                             ] & values[gate["in_2"]]
            else:
                values[gate["out"]] = values[gate["in_1"]
                                             ] | values[gate["in_2"]]
        got = values[out_node]
        expected = int(ch)
        if got != expected:
            wrong.append((row, expected, got))
    return wrong


@dataclass
class TruthTable:
    n: int
    minterms: list[int]
    zeros: list[int]
    dterms: list[int]
    notes: list[str] = field(default_factory=list)
    seed_rows: list[tuple[str, str]] = field(default_factory=list)


def input_names(n):
    return [chr(ord("a") + i) for i in range(n)]


def target_string(tt):
    ones, zeros = set(tt.minterms), set(tt.zeros)
    return "".join(
        "1" if r in ones else "0" if r in zeros else "d"
        for r in range(2 ** tt.n)
    )


def parse_seed(text):
    cleaned = text.replace("[", " ").replace("]", " ").replace(",", " ")
    return [int(piece) for piece in cleaned.split()]


def parse_mass_seeds(lines: list[str]) -> list[list[int]]:
    """Parse one [x, xxx] seed per non-empty line."""
    seeds: list[list[int]] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.upper() == "END":
            break
        seed = parse_seed(stripped)
        seed_to_truth_table(seed)
        seeds.append(seed)
    return seeds


def seed_to_truth_table(seed):
    if len(seed) != 2:
        raise ValueError(f"seed must have 2 numbers [a, c], got {len(seed)}")
    a, c_value = seed
    if not MIN_INPUTS <= a <= MAX_INPUTS:
        raise ValueError(f"a must be in {MIN_INPUTS}..{MAX_INPUTS}, got {a}")
    rows = 2 ** a
    biggest = 2 ** rows - 1
    if not 0 <= c_value <= biggest:
        raise ValueError(f"c={c_value} is outside 0..{biggest}")

    c_bin = format(c_value, f"0{rows}b")
    seed_rows = [(format(r, f"0{a}b"), c_bin[r]) for r in range(rows)]
    tt = TruthTable(
        n=a,
        minterms=[r for r in range(rows) if c_bin[r] == "1"],
        zeros=[r for r in range(rows) if c_bin[r] == "0"],
        dterms=[],
        seed_rows=seed_rows,
    )
    tt.notes.append(f"{rows} rows, every input combination specified once.")
    return tt


def literals(ch):
    return len(ch) - ch.count("-")


def combine(lo, hi):
    diff = [i for i in range(len(lo)) if lo[i] != hi[i]]
    if len(diff) != 1:
        return None
    idx = diff[0]
    if lo[idx] == "-" or hi[idx] == "-":
        return None
    return lo[:idx] + "-" + lo[idx + 1:]


def find_prime_implicants(n, terms):
    column = {format(t, f"0{n}b"): frozenset([t]) for t in terms}
    primes, log = {}, []
    while column:
        groups: dict[int, list[str]] = {}
        for ch in sorted(column):
            groups.setdefault(ch.count("1"), []).append(ch)
        checked, formed = set(), {}
        for ones in sorted(groups):
            for lo in groups[ones]:
                for hi in groups.get(ones + 1, []):
                    merged = combine(lo, hi)
                    if merged is None:
                        continue
                    label = column[lo] | column[hi]
                    if merged in formed and formed[merged] != label:
                        raise RuntimeError(
                            f"conflicting labels for implicant {merged}")
                    formed[merged] = label
                    checked.add(lo)
                    checked.add(hi)
        log.append([
            (ch, column[ch], ch in checked)
            for ch in sorted(column, key=lambda c: (c.count("1"), c))
        ])
        for ch, label in column.items():
            if ch not in checked:
                primes[ch] = label
        column = formed
    return primes, log


def prime_implicant_table(primes, minterms):
    columns = frozenset(minterms)
    rows = {}
    for ch, label in primes.items():
        crosses = label & columns
        if crosses:
            rows[ch] = crosses
    return rows


class _SearchLimit(Exception):
    pass


class _SearchState:
    def __init__(self, rows, cols, lit, deadline):
        self.rows = rows
        self.cols = cols
        self.lit = lit
        self.deadline = deadline
        self.nodes = 0
        self.best = None


def _restrict(rows, cols):
    restricted = {}
    for ch, crosses in rows.items():
        left = crosses & cols
        if left:
            restricted[ch] = left
    return restricted


def _column_owners(rows):
    owners: dict[int, list[str]] = {}
    for ch, crosses in rows.items():
        for col in crosses:
            owners.setdefault(col, []).append(ch)
    return owners


def _reduce(rows, cols, chosen, lit):
    while cols:
        rows = _restrict(rows, cols)
        owners = _column_owners(rows)
        forced = sorted({lst[0] for lst in owners.values() if len(lst) == 1})
        if forced:
            for ch in forced:
                chosen.append(ch)
                cols = cols - rows[ch]
            continue

        covered = set()
        items = sorted(rows.items())
        for ci, xi in items:
            for cj, xj in items:
                if (
                    ci != cj
                    and xi <= xj
                    and lit[cj] <= lit[ci]
                    and not (xi == xj and lit[cj] == lit[ci])
                ):
                    covered.add(ci)
                    break
        if covered:
            for ch in covered:
                del rows[ch]
            continue
        break
    return _restrict(rows, cols), cols


def _irredundant(cover, rows, lit):
    cover = list(cover)
    while True:
        removable = []
        for ch in cover:
            others = set()
            for other in cover:
                if other != ch:
                    others |= rows[other]
            if rows[ch] <= others:
                removable.append(ch)
        if not removable:
            return sorted(cover)
        cover.remove(max(removable, key=lambda c: (lit[c], c)))


def _record(state, chosen):
    cover = _irredundant(dict.fromkeys(chosen), state.rows, state.lit)
    covered = set()
    for ch in cover:
        covered |= state.rows[ch]
    if covered != set(state.cols):
        raise RuntimeError("cover does not cover all required columns")
    cost = (len(cover), sum(state.lit[c] for c in cover), tuple(cover))
    if state.best is None or cost < state.best:
        state.best = cost


def _section8_cover(rows, cols, lit):
    order = sorted(rows, key=lambda c: (lit[c], c))
    remaining, selected = set(cols), []
    while remaining:
        col = max(remaining)
        candidates = [c for c in order if col in rows[c]]
        best = max(candidates, key=lambda c: len(rows[c] & remaining))
        selected.append(best)
        remaining -= rows[best]
    return selected


def _search(rows, cols, chosen, lit, state):
    state.nodes += 1
    if time.monotonic() > state.deadline:
        raise _SearchLimit
    chosen = list(chosen)
    rows, cols = _reduce(rows, cols, chosen, lit)
    if not cols:
        _record(state, chosen)
        return
    most = max(len(x) for x in rows.values())
    bound = len(chosen) + -(-len(cols) // most)
    if state.best is not None and bound > state.best[0]:
        return
    owners = _column_owners(rows)
    col = min(owners, key=lambda x: (len(owners[x]), x))
    for ch in sorted(owners[col], key=lambda c: (lit[c], c)):
        _search(rows, cols - rows[ch], chosen + [ch], lit, state)


def select_basis_rows(rows, cols, lit, time_limit=DEFAULT_TIME_LIMIT):
    state = _SearchState(rows, set(cols), lit, time.monotonic() + time_limit)
    chosen0: list[str] = []
    rows0, cols0 = _reduce(rows, frozenset(cols), chosen0, lit)
    if not cols0:
        _record(state, chosen0)
        return list(state.best[2]), True, 0
    _record(state, chosen0 + _section8_cover(rows0, cols0, lit))
    exact = True
    try:
        _search(rows0, frozenset(cols0), chosen0, lit, state)
    except _SearchLimit:
        exact = False
    return list(state.best[2]), exact, state.nodes


@dataclass
class Result:
    terms: list[str]
    exact: bool
    primes: dict[str, frozenset[int]]
    rows: dict[str, set[int]]
    log: list
    essential: list[str]
    nodes: int


def minimum_sum(tt, time_limit=DEFAULT_TIME_LIMIT):
    if not tt.minterms:
        return Result([], True, {}, {}, [], [], 0)
    terms = sorted(set(tt.minterms) | set(tt.dterms))
    primes, log = find_prime_implicants(tt.n, terms)
    rows = prime_implicant_table(primes, tt.minterms)
    lit = {ch: literals(ch) for ch in rows}
    owners = _column_owners(rows)
    essential = sorted({lst[0] for lst in owners.values() if len(lst) == 1})
    cover, exact, nodes = select_basis_rows(rows, tt.minterms, lit, time_limit)
    return Result(cover, exact, primes, rows, log, essential, nodes)


def term_to_expression(ch):
    names = input_names(len(ch))
    parts = [
        names[i] if c == "1" else f"{names[i]}'"
        for i, c in enumerate(ch)
        if c != "-"
    ]
    return "".join(parts) or "1"


def expression(terms):
    return " + ".join(term_to_expression(t) for t in terms) or "0"


def _wire(text):
    gate_id, _, source = text.split("_")
    return gate_id, source


def build_circuit(n, terms):
    inputs = [f"In{i + 1}" for i in range(n)]
    nots, ands, ors = [], [], []
    not_of: dict[str, str] = {}

    def inv(name):
        if name not in not_of:
            gate_id = f"n{len(nots) + 1}"
            nots.append(f"{gate_id}_in1_{name}")
            not_of[name] = gate_id
        return not_of[name]

    def gate(kind, in1, in2):
        table, prefix = (ands, "a") if kind == "and" else (ors, "o")
        gate_id = f"{prefix}{len(table) + 1}"
        table.append([f"{gate_id}_in1_{in1}", f"{gate_id}_in2_{in2}"])
        return gate_id

    def tree(kind, items):
        items = list(items)
        while len(items) > 1:
            nxt = [gate(kind, items[i], items[i + 1])
                   for i in range(0, len(items) - 1, 2)]
            if len(items) % 2:
                nxt.append(items[-1])
            items = nxt
        return items[0]

    if not terms:
        final = gate("and", inputs[0], inv(inputs[0]))
    elif any(literals(t) == 0 for t in terms):
        final = gate("or", inputs[0], inv(inputs[0]))
    else:
        products = []
        for ch in terms:
            lits = [inputs[i] if c == "1" else inv(
                inputs[i]) for i, c in enumerate(ch) if c != "-"]
            products.append(tree("and", lits))
        final = tree("or", products)

    return [n, len(nots), len(ands), len(ors), nots, ands, ors, f"out_{final}"]


def format_circuit_spec(data) -> str:
    """Format circuit list as [I, nx, ax, ox, [n1_in1_yx, ...], [[a1_in1_yx, a1_in2_yx], ...], [[o1_in1_yx, o1_in2_yx], ...], out_yx]."""
    n, nx, ax, ox, nots, ands, ors, out = data
    nots_str = "[" + ", ".join(nots) + "]"
    ands_str = "[" + \
        ", ".join("[" + ", ".join(pair) + "]" for pair in ands) + "]"
    ors_str = "[" + \
        ", ".join("[" + ", ".join(pair) + "]" for pair in ors) + "]"
    return f"[{n}, {nx}, {ax}, {ox}, {nots_str}, {ands_str}, {ors_str}, {out}]"


def list_to_circuit(data):
    n, nx, ax, ox, nots, ands, ors, out = data
    if (len(nots), len(ands), len(ors)) != (nx, ax, ox):
        raise ValueError("gate counts do not match the gate lists")

    circuit = {
        "inputs": [f"In{i + 1}" for i in range(n)],
        "not": [],
        "and": [],
        "or": [],
        "output": out[len("out_"):],
    }

    for text in nots:
        gate_id, src = _wire(text)
        circuit["not"].append({"id": gate_id, "in": src, "out": gate_id})

    for kind, pairs in (("and", ands), ("or", ors)):
        for first, second in pairs:
            gate_id, src1 = _wire(first)
            _, src2 = _wire(second)
            circuit[kind].append({
                "id": gate_id,
                "in_1": src1,
                "in_2": src2,
                "out": gate_id,
            })

    return circuit


def gatecount(and_count, or_count, not_count):
    return and_count + or_count + not_count


def gate_table(circuit):
    gates = {}
    nots, ands, ors = circuit[4], circuit[5], circuit[6]

    for text in nots:
        parts = text.split("_")
        gates[parts[0]] = ("NOT", parts[2], "")

    for kind, pairs in (("AND", ands), ("OR", ors)):
        for first, second in pairs:
            p1 = first.split("_")
            p2 = second.split("_")
            gates[p1[0]] = (kind, p1[2], p2[2])

    return gates


def gate_value(node, gates, values):
    if node in values:
        return values[node]

    kind, in1, in2 = gates[node]
    if kind == "NOT":
        val = 1 - gate_value(in1, gates, values)
    elif kind == "AND":
        val = gate_value(in1, gates, values) * gate_value(in2, gates, values)
    else:
        v1 = gate_value(in1, gates, values)
        v2 = gate_value(in2, gates, values)
        val = 1 if (v1 + v2) >= 1 else 0

    values[node] = val
    return val


def node_depth(node, gates):
    if node.startswith("In"):
        return 0

    kind, in1, in2 = gates[node]
    if kind == "NOT":
        return 1 + node_depth(in1, gates)
    return 1 + max(node_depth(in1, gates), node_depth(in2, gates))


def logic_depth(circuit):
    gates = gate_table(circuit)
    output = circuit[7][4:]
    if not output or output.startswith("In"):
        return 0
    return node_depth(output, gates)


def switching_activity(circuit):
    n = circuit[0]
    gates = gate_table(circuit)
    if not gates:
        return {}, 0.0

    rows = 2 ** n
    ones = {gate_id: 0 for gate_id in gates}

    for row in range(rows):
        bits = format(row, f"0{n}b")
        values = {f"In{i + 1}": int(bits[i]) for i in range(n)}
        for gate_id in gates:
            ones[gate_id] += gate_value(gate_id, gates, values)

    alphas = {}
    for gate_id, count in ones.items():
        p1 = count / rows
        alphas[gate_id] = 2 * p1 * (1 - p1)

    average = sum(alphas.values()) / len(alphas)
    return alphas, average


def build_sop_circuit(n, ones):
    inputs = [f"In{i + 1}" for i in range(n)]
    nots, ands, ors = [], [], []

    def add_not(source):
        gate_id = f"n{len(nots) + 1}"
        nots.append(f"{gate_id}_in1_{source}")
        return gate_id

    def add_and(first, second):
        gate_id = f"a{len(ands) + 1}"
        ands.append([f"{gate_id}_in1_{first}", f"{gate_id}_in2_{second}"])
        return gate_id

    def add_or(first, second):
        gate_id = f"o{len(ors) + 1}"
        ors.append([f"{gate_id}_in1_{first}", f"{gate_id}_in2_{second}"])
        return gate_id

    if not ones:
        final = add_and(inputs[0], add_not(inputs[0]))
        return [n, len(nots), len(ands), len(ors), nots, ands, ors, f"out_{final}"]

    minterms = []
    for row in ones:
        bits = format(row, f"0{n}b")
        literals_list = [
            inputs[i] if bit == "1" else add_not(inputs[i])
            for i, bit in enumerate(bits)
        ]
        node = literals_list[0]
        for literal in literals_list[1:]:
            node = add_and(node, literal)
        minterms.append(node)

    items = minterms
    while len(items) > 1:
        nxt = [add_or(items[i], items[i + 1])
               for i in range(0, len(items) - 1, 2)]
        if len(items) % 2:
            nxt.append(items[-1])
        items = nxt

    return [n, len(nots), len(ands), len(ors), nots, ands, ors, f"out_{items[0]}"]


def summarize_metrics(circuit):
    gates_count = gatecount(circuit[2], circuit[3], circuit[1])
    depth = logic_depth(circuit)
    alphas, avg_switching = switching_activity(circuit)
    return gates_count, depth, alphas, avg_switching


def ratio_or_zero(numerator, denominator):
    return 0.0 if denominator == 0 else numerator / denominator


def resolve_scales(weights=SCORE_WEIGHTS):
    required = ("gate_count", "logic_depth", "switching_activity")
    cleaned = {}
    for key in required:
        val = float(weights.get(key, 0.0))
        if val < 0:
            raise ValueError(
                f"weight for '{key}' must be non-negative, got {val}")
        cleaned[key] = val

    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("at least one score weight must be greater than 0")

    return {key: val / total for key, val in cleaned.items()}


def score_circuit(circuit, tt, weights=SCORE_WEIGHTS):
    scales = resolve_scales(weights)

    n_in, d_in, _, avg_in = summarize_metrics(circuit)
    sop_circuit = build_sop_circuit(tt.n, tt.minterms)
    n_sop, d_sop, _, avg_sop = summarize_metrics(sop_circuit)

    ratios = {
        "gate_count": ratio_or_zero(n_in, n_sop),
        "logic_depth": ratio_or_zero(d_in, d_sop),
        "switching_activity": ratio_or_zero(avg_in, avg_sop),
    }

    score = sum(scales[key] * ratios[key] for key in scales)

    return {
        "gate_count": n_in,
        "logic_depth": d_in,
        "switching_activity": avg_in,
        "scales_used": scales,
        "composite_score": score,
    }


def circuit_filename(seed):
    joined = "_".join(str(x) for x in seed)
    name = f"QM_seed_{joined}.json"
    if len(name) <= MAX_FILENAME_LENGTH:
        return name
    digest = hashlib.sha1(joined.encode()).hexdigest()[:8]
    return f"QM_seed_{seed[0]}_{joined[-40:].lstrip('_')}_{digest}.json"


def generate_circuit_record(seed, out_dir=DEFAULT_OUT_DIR, time_limit=DEFAULT_TIME_LIMIT):
    tt = seed_to_truth_table(seed)
    res = minimum_sum(tt, time_limit)
    data = build_circuit(tt.n, res.terms)
    circuit_dict = list_to_circuit(data)
    wrong = check_circuit(circuit_dict, target_string(tt))
    if wrong:
        raise RuntimeError(f"circuit wrong on rows {wrong}; no file written")

    metrics = score_circuit(data, tt)

    path = Path(out_dir) / circuit_filename(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")) +
                    "\n", encoding="utf-8")

    return {
        "seed": seed,
        "path": path,
        "data": data,
        "circuit_spec": format_circuit_spec(data),
        **metrics,
    }


def _render_ascii_table(
    headers: list[str],
    rows: list[list[str]],
    max_widths: list[int | None] = None,
    alignments: list[str] = None
) -> str:
    """Render a compact terminal table with optional word wrapping for long columns."""
    if max_widths is None:
        max_widths = [None] * len(headers)
    if alignments is None:
        alignments = ["L"] * len(headers)

    # Wrap cells that exceed max_widths
    processed_rows = []
    for row in rows:
        row_lines = []
        max_lines = 1
        for col_idx, cell in enumerate(row):
            limit = max_widths[col_idx]
            if limit and len(cell) > limit:
                lines = textwrap.wrap(
                    cell, width=limit, break_long_words=True, break_on_hyphens=False)
                row_lines.append(lines)
                max_lines = max(max_lines, len(lines))
            else:
                row_lines.append([cell])

        # Balance lines across columns in the row
        for col_idx in range(len(row)):
            while len(row_lines[col_idx]) < max_lines:
                row_lines[col_idx].append("")
        processed_rows.append((max_lines, row_lines))

    # Calculate actual column widths
    widths = [len(h) for h in headers]
    for max_lines, row_lines in processed_rows:
        for col_idx, lines in enumerate(row_lines):
            for line in lines:
                widths[col_idx] = max(widths[col_idx], len(line))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            align = alignments[i]
            if align == "R":
                parts.append(cell.rjust(widths[i]))
            elif align == "C":
                parts.append(cell.center(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for max_lines, row_lines in processed_rows:
        for line_idx in range(max_lines):
            cells = [row_lines[col_idx][line_idx]
                     for col_idx in range(len(headers))]
            lines.append(fmt_row(cells))
    return "\n".join(lines)


def print_terminal_scores_chart(records: list[dict]) -> None:
    if not records:
        return
    headers = ["Seed", "Gates", "Depth", "Switching", "Score"]
    table_rows = [
        [
            f"[{r['seed'][0]}, {r['seed'][1]}]",
            str(r["gate_count"]),
            str(r["logic_depth"]),
            f"{r['switching_activity']:.4f}",
            f"{r['composite_score']:.6f}",
        ]
        for r in records
    ]
    print("\n" + _render_ascii_table(headers, table_rows,
          alignments=["L", "R", "R", "R", "R"]))


def print_terminal_seeds_output_chart(records: list[dict]) -> None:
    if not records:
        return
    headers = ["Seed", "Circuit Output"]
    table_rows = [
        [
            f"[{r['seed'][0]}, {r['seed'][1]}]",
            r["circuit_spec"],
        ]
        for r in records
    ]
    # Wrap circuit output at 65 characters to prevent huge width and line wrapping
    print("\n" + _render_ascii_table(headers, table_rows,
          max_widths=[None, 65], alignments=["L", "L"]))


def print_both_terminal_charts(records: list[dict]) -> None:
    print_terminal_scores_chart(records)
    print_terminal_seeds_output_chart(records)


def make_circuit(seed, out_dir=DEFAULT_OUT_DIR, time_limit=DEFAULT_TIME_LIMIT):
    record = generate_circuit_record(seed, out_dir, time_limit)
    print(f"Wrote {record['path']}")
    print(json.dumps(record["data"], separators=(",", ":")))
    print_both_terminal_charts([record])
    return record["path"]


def mass_add_menu(args) -> None:
    print(
        "\nPaste seeds one per line in [x, xxx] format."
        "\nPress Enter on a blank line (or type END) when done:"
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip() or line.strip().upper() == "END":
            break
        lines.append(line)

    try:
        seeds = parse_mass_seeds(lines)
    except ValueError as error:
        print("Problem parsing seeds:", error)
        return

    if not seeds:
        print("No seeds entered.")
        return

    records: list[dict] = []
    for seed in seeds:
        try:
            records.append(generate_circuit_record(
                seed, args.out, args.time_limit))
        except (ValueError, RuntimeError) as error:
            print(f"Problem with seed {seed}: {error}")

    print_both_terminal_charts(records)


def menu(args):
    while True:
        choice = input(
            "\n1 - Seed -> Truth Table -> Circuit"
            "\n2 - Mass Add Seeds ([x, xxx] per line)"
            "\n0 - Quit program\n>> "
        ).strip()
        if choice == "1":
            try:
                seed = parse_seed(input("seed, like [3, 245] >> "))
                make_circuit(seed, args.out, args.time_limit)
            except (ValueError, RuntimeError) as error:
                print("Problem:", error)
        elif choice == "2":
            mass_add_menu(args)
        elif choice == "0":
            return


def main():
    parser = argparse.ArgumentParser(
        description="McCluskey (1956) minimization: seed -> circuit list format JSON + terminal charts"
    )
    parser.add_argument(
        "--seed", help='run once without the menu, e.g. "[3, 245]"')
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR),
                        help="folder for JSON files")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=DEFAULT_TIME_LIMIT,
        help="seconds of exact search per table",
    )
    args = parser.parse_args()
    if args.seed:
        make_circuit(parse_seed(args.seed), args.out, args.time_limit)
    else:
        menu(args)


if __name__ == "__main__":
    main()
