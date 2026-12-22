from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import accumulate, compress
import os
import random
import textwrap

MIN_INPUTS, MAX_INPUTS = 1, 8

SCORE_WEIGHTS = {
    "logic_depth": 0.10,
    "gate_count": 0.85,
    "switching_activity": 0.05,
}

GEN_BUDGET_SCALE = 48.0
MIN_ROUNDS = 400
STAGNATION_LIMIT = 350
SHOW_PROGRESS_BAR = True
PROGRESS_BAR_WIDTH = 28

POPULATION = 400
KEEP_TOP = 0.25
KEEP_N = max(1, int(POPULATION * KEEP_TOP))
ELITE_N = max(4, int(POPULATION * 0.03))

RANDOM_FRACTION = 0.12      # Share of starting population that is random circuits
CROSSOVER_PROB = 0.20       # Chance of combining two parents via crossover
DRIFT_PROB = 0.50           # Chance a correct parent produces a drift child
DRIFT_MAX_STEPS = 4         # Rewires per drift child (1..this)
USE_RESUB1 = True           # Allow the 1-resub move during polish
RESUB0_TRIES = 6            # Candidate rewires scored per wire (non gate-only)
RESUB1_TRIES = 16           # Tentative rebuilds per wire
RESUB1_PAIR_SCAN_CAP = 128  # Cap failed pair checks per wire so dense nets stay fast
POLISH_SWEEPS = 80          # Max local-search steps per polish call
POLISH_EVERY = 2            # Also polish a near-best circuit every k rounds
POLISH_TOLERANCE = 1.06     # ...if its score is within 6% of the best
MAX_POLISH_CALLS = 1500     # Safety cap per seed
CACHE_LIMIT = 500000
SCORE_EPS = 1e-12           # A move must beat the current score by at least this much

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:  # Python < 3.10
    def _popcount(x):
        return bin(x).count("1")


def resolve_scales(weights=SCORE_WEIGHTS):
    required = ("logic_depth", "gate_count", "switching_activity")
    cleaned = {}
    for key in required:
        val = float(weights.get(key, 0.0))
        if val < 0:
            raise ValueError(
                f"Weight for '{key}' must be non-negative, got {val}."
            )
        cleaned[key] = val

    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("At least one score weight must be greater than 0.")

    return {key: val / total for key, val in cleaned.items()}


def _gate_only(scales):
    """Return True when gate count is the only metric the score cares about."""
    return scales["logic_depth"] == 0 and scales["switching_activity"] == 0


DEFAULT_MIX = (0.40, 0.70, 0.95)


def mutation_mix(scales):
    """Return cumulative thresholds (rewire, insert, bypass) for _mutate_once;
    the remainder is 'move the output'. A larger gate weight shifts probability
    from inserting gates to bypassing (removing) them."""
    g = scales["gate_count"]
    bypass = 0.15 + 0.20 * g
    insert = 0.55 - bypass
    t1 = 0.40
    return (t1, t1 + insert, t1 + insert + bypass)


class TruthTable:
    __slots__ = ("n", "rows", "full", "inputs", "target", "sw_table")

    def __init__(self, n, target):
        rows = 1 << n
        self.n = n
        self.rows = rows
        self.full = (1 << rows) - 1
        self.inputs = []
        for i in range(n):
            shift = n - 1 - i
            bits = 0
            for r in range(rows):
                if (r >> shift) & 1:
                    bits |= 1 << r
            self.inputs.append(bits)
        tgt = 0
        for r, ch in enumerate(target):
            if ch == "1":
                tgt |= 1 << r
        self.target = tgt
        inv_rows = 1.0 / rows
        self.sw_table = tuple(
            2.0 * (c * inv_rows) * (1.0 - c * inv_rows)
            for c in range(rows + 1)
        )


def _gv(k, x, y, full):
    if k == 1:
        return x & y
    if k == 2:
        return x | y
    return full ^ x


def simulate(gates, tt):
    vals = list(tt.inputs)
    full = tt.full
    ap = vals.append
    for k, a, b in gates:
        if k == 1:
            ap(vals[a] & vals[b])
        elif k == 2:
            ap(vals[a] | vals[b])
        else:
            ap(full ^ vals[a])
    return vals


def logic_depth(n, gates, out):
    d = [0] * n
    for k, a, b in gates:
        if k == 0:
            d.append(d[a] + 1)
        else:
            x = d[a]
            y = d[b]
            d.append((x if x > y else y) + 1)
    return d[out]


def average_switching(vals, n, sw_table):
    cnt = len(vals) - n
    if cnt <= 0:
        return 0.0
    total = 0.0
    for bits in vals[n:]:
        total += sw_table[_popcount(bits)]
    return total / cnt


def _composite(N, D, avg, sop_metrics, scales):
    n_sop, d_sop, avg_sop = sop_metrics
    N_hat = (N / n_sop) if n_sop else 1.0
    D_hat = (D / d_sop) if d_sop else 1.0
    alpha_hat = 0.0 if avg_sop == 0 else (avg / avg_sop)
    return (
        scales["gate_count"] * N_hat
        + scales["logic_depth"] * D_hat
        + scales["switching_activity"] * alpha_hat
    )


def baseline_metrics(n, genome, tt):
    gates, out = genome
    vals = simulate(gates, tt)
    return (
        len(gates),
        logic_depth(n, gates, out),
        average_switching(vals, n, tt.sw_table),
    )


def fitness(n, genome, tt, sop_metrics, scales):
    """Return (wrong_rows, C); lower is better on both."""
    gates, out = genome
    vals = simulate(gates, tt)
    diff = vals[out] ^ tt.target
    if diff:
        w = _popcount(diff)
        return w, 1.0 + w
    # Depth and switching activity in a single pass over the gates.
    sw = tt.sw_table
    pc = _popcount
    d = [0] * n
    ap = d.append
    total = 0.0
    j = n
    for k, a, b in gates:
        x = d[a]
        if k:
            y = d[b]
            if y > x:
                x = y
        ap(x + 1)
        total += sw[pc(vals[j])]
        j += 1
    cnt = len(gates)
    avg = total / cnt if cnt else 0.0
    return 0, _composite(cnt, d[out], avg, sop_metrics, scales)


def full_metrics(n, genome, tt, sop_metrics, scales):
    gates, out = genome
    vals = simulate(gates, tt)
    wrong = _popcount(vals[out] ^ tt.target)
    N = len(gates)
    D = logic_depth(n, gates, out)
    avg = average_switching(vals, n, tt.sw_table)
    C = _composite(N, D, avg, sop_metrics, scales) if wrong == 0 else None
    return wrong, C, N, D, avg


def prune(n, gates, out, check=True):
    """Drop gates that do not feed the output, preserve order, and remap IDs."""
    if type(gates) is not tuple:
        gates = tuple(gates)
    G = len(gates)
    max_node = n + G
    if max_node <= 0:
        return (), 0
    if out < 0 or out >= max_node:
        out = max_node - 1
    if out < n:
        return (), out

    # Fast validity scan; only rebuild the gate list if something is out of range.
    # Callers whose output is valid by construction pass check=False.
    lim = n
    for k, a, b in (gates if check else ()):
        if a < 0 or a >= lim or (b != -1 if k == 0 else (b < 0 or b >= lim)):
            clean = []
            for j, (k, a, b) in enumerate(gates):
                lim = n + j
                a_safe = a if 0 <= a < lim else (a % lim)
                if k == 0:
                    b_safe = -1
                else:
                    b_safe = b if 0 <= b < lim else (b % lim)
                clean.append((k, a_safe, b_safe))
            gates = tuple(clean)
            break
        lim += 1

    live = bytearray(G)
    live[out - n] = 1
    for j in range(G - 1, -1, -1):
        if live[j]:
            k, a, b = gates[j]
            if a >= n:
                live[a - n] = 1
            if k and b >= n:
                live[b - n] = 1
    if live.find(0) < 0:
        return gates, out
    idmap = list(range(n))
    idmap += [n + c - 1 for c in accumulate(live)]
    return (
        tuple([
            (k, idmap[a], idmap[b] if k else -1)
            for (k, a, b), lv in zip(gates, live) if lv
        ]),
        idmap[out],
    )


def from_list(circuit_list):
    """Convert list/string circuit format to internal genome."""
    n, _, _, _, nots, ands, ors, out = circuit_list
    ids = {f"In{i + 1}": i for i in range(n)}
    gates = []
    for text in nots:
        gid, _, src = text.split("_")
        ids[gid] = n + len(gates)
        gates.append((0, ids[src], -1))
    for first, second in ands:
        gid, _, s1 = first.split("_")
        s2 = second.split("_")[2]
        ids[gid] = n + len(gates)
        gates.append((1, ids[s1], ids[s2]))
    for first, second in ors:
        gid, _, s1 = first.split("_")
        s2 = second.split("_")[2]
        ids[gid] = n + len(gates)
        gates.append((2, ids[s1], ids[s2]))
    return prune(n, gates, ids[out[4:]])


def to_list(n, genome):
    """Convert internal genome to list/string circuit format for output."""
    gates, out = genome
    names = [f"In{i + 1}" for i in range(n)]
    cnt = [0, 0, 0]
    prefix = "nao"
    for k, _, _ in gates:
        cnt[k] += 1
        names.append(f"{prefix[k]}{cnt[k]}")
    nots, ands, ors = [], [], []
    for j, (k, a, b) in enumerate(gates):
        name = names[n + j]
        if k == 0:
            nots.append(f"{name}_in1_{names[a]}")
        elif k == 1:
            ands.append([f"{name}_in1_{names[a]}", f"{name}_in2_{names[b]}"])
        else:
            ors.append([f"{name}_in1_{names[a]}", f"{name}_in2_{names[b]}"])
    return [n, len(nots), len(ands), len(ors), nots, ands, ors, f"out_{names[out]}"]


def build_sop_circuit(n, ones):
    """Build SOP canonical form (the baseline every score is measured against)."""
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
        literals = [
            inputs[i] if bit == "1" else add_not(inputs[i])
            for i, bit in enumerate(bits)
        ]
        node = literals[0]
        for literal in literals[1:]:
            node = add_and(node, literal)
        minterms.append(node)

    items = minterms
    while len(items) > 1:
        nxt = [
            add_or(items[i], items[i + 1])
            for i in range(0, len(items) - 1, 2)
        ]
        if len(items) % 2:
            nxt.append(items[-1])
        items = nxt

    return [n, len(nots), len(ands), len(ors), nots, ands, ors, f"out_{items[0]}"]


def constant_genome(n, value):
    """Build constant 1 (In1 OR NOT In1) or constant 0 (In1 AND NOT In1)."""
    return ((0, 0, -1), (2 if value else 1, 0, n)), n + 1


def parse_seed(text):
    """Parse '[3, 245]' or '3 245' into [3, 245]."""
    cleaned = text.replace("[", " ").replace("]", " ").replace(",", " ")
    return [int(piece) for piece in cleaned.split()]


def parse_mass_seeds(lines):
    """Parse one [a, c] seed per non-empty line until EOF or 'END'."""
    seeds = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.upper() == "END":
            break
        seed = parse_seed(stripped)
        seed_to_minterms(seed)
        seeds.append(seed)
    return seeds


def seed_to_minterms(seed):
    """Convert [a, c] into (a, list of rows where the output is 1)."""
    if len(seed) != 2:
        raise ValueError(
            f"A seed must look like [a, c]; got {len(seed)} numbers.")
    a, c_value = seed
    if not MIN_INPUTS <= a <= MAX_INPUTS:
        raise ValueError(
            f"'a' must be between {MIN_INPUTS} and {MAX_INPUTS}; got {a}.")
    rows = 2 ** a
    biggest = 2 ** rows - 1
    if not 0 <= c_value <= biggest:
        raise ValueError(
            f"c = {c_value} is outside the valid range 0..{biggest}.")
    c_bin = format(c_value, f"0{rows}b")
    minterms = [r for r in range(rows) if c_bin[r] == "1"]
    return a, minterms


def target_from_seed(seed):
    """Convert [a, c] into a binary truth-table string such as '11010011'."""
    a, c = seed
    return format(c, f"0{2 ** a}b")


def rounds_for(a):
    """Compute generation budget from input count, GEN_BUDGET_SCALE, and MIN_ROUNDS."""
    scaled = int(round(16 * GEN_BUDGET_SCALE * (2 ** max(0, a - 2))))
    return max(MIN_ROUNDS, scaled)


def print_progress_bar(current, total, prefix=""):
    if not SHOW_PROGRESS_BAR or total <= 0:
        return
    clamped = max(0, min(current, total))
    ratio = clamped / total
    filled = int(round(PROGRESS_BAR_WIDTH * ratio))
    bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
    pct = int(ratio * 100)
    label = f"{prefix} " if prefix else ""
    print(f"\r{label}[{bar}] {pct:3d}% ({clamped}/{total})",
          end="", flush=True)


def finish_progress_bar(current, total, prefix=""):
    if not SHOW_PROGRESS_BAR or total <= 0:
        return
    print_progress_bar(
        total if current >= total else current, total, prefix=prefix
    )
    print()


def random_genome(n, rng, max_gates=None):
    if max_gates is None:
        max_gates = max(4, n * 3)
    num = rng.randint(1, max_gates)
    kinds = sorted(rng.choice((0, 1, 2)) for _ in range(num))
    gates = []
    for j, k in enumerate(kinds):
        lim = n + j
        gates.append((k, rng.randrange(lim), rng.randrange(lim) if k else -1))
    return prune(n, gates, rng.randrange(n + num), False)


def crossover(n, parent_a, parent_b, rng):
    """Combine prefix gates of parent_a with compatible suffix gates of parent_b
    while preserving strict NOT -> AND -> OR ordering and DAG invariants."""
    ga, oa = parent_a
    gb, ob = parent_b
    if not ga or not gb:
        return mutate(n, parent_a if ga else parent_b, rng)
    cut_kind = rng.choice((0, 1, 2))
    rand = rng.random
    prefix = [
        g for g in ga
        if g[0] < cut_kind or (g[0] == cut_kind and rand() < 0.5)
    ]
    suffix = [
        g for g in gb
        if g[0] > cut_kind or (g[0] == cut_kind and rand() < 0.5)
    ]
    combined = []
    j = n
    for k, a, b in prefix:
        if a >= j:
            a %= j
        if k == 0:
            b = -1
        elif b >= j:
            b %= j
        combined.append((k, a, b))
        j += 1
    for k, a, b in suffix:
        lim = n + len(combined)
        na = a if a < lim else rng.randrange(lim)
        nb = -1 if k == 0 else (b if b < lim else rng.randrange(lim))
        combined.append((k, na, nb))
    if not combined:
        return mutate(n, parent_a, rng)
    lim_out = n + len(combined)
    if rng.random() < 0.7 and ob < lim_out:
        out = ob
    elif oa < lim_out:
        out = oa
    else:
        out = lim_out - 1
    return prune(n, combined, out, False)


def _shift_insert(n, gates, out, pos, new_gate):
    thr = n + pos
    res = list(gates[:pos])
    res.append(new_gate)
    res += [
        (k, a + 1 if a >= thr else a, b + 1 if b >= thr else b)
        for k, a, b in gates[pos:]
    ]
    return res, (out + 1 if out >= thr else out)


def _mutate_once(n, gates, out, rng, mix=DEFAULT_MIX):
    G = len(gates)
    r = rng.random() if G else 0.5
    t_rewire, t_insert, t_bypass = mix

    if G and r < t_rewire:  # Rewire one fanin
        j = rng.randrange(G)
        k, a, b = gates[j]
        lim = n + j
        if k == 0 or rng.random() < 0.5:
            a = rng.randrange(lim)
        else:
            b = rng.randrange(lim)
        gates[j] = (k, a, b)

    elif r < t_insert:  # Insert a gate on an edge
        k = rng.choices((0, 1, 2), weights=(0.2, 0.4, 0.4))[0]
        kinds = [x[0] for x in gates]
        start = sum(kinds.count(i) for i in range(k))
        end = start + kinds.count(k)
        pos = rng.randint(start, end)
        thr = n + pos
        later = G - pos
        if later > 0 and rng.random() < 0.9:
            jo = pos + rng.randrange(later)
            ko, ao, bo = gates[jo]
            slot = 0 if ko == 0 else rng.randrange(2)
            old = ao if slot == 0 else bo
            a_new = old if (old < thr and rng.random() <
                            0.7) else rng.randrange(thr)
            b_new = rng.randrange(thr) if k else -1
            gates, out = _shift_insert(n, gates, out, pos, (k, a_new, b_new))
            ku, au, bu = gates[jo + 1]
            if slot == 0:
                au = thr
            else:
                bu = thr
            gates[jo + 1] = (ku, au, bu)
        else:
            a_new = rng.randrange(thr)
            b_new = rng.randrange(thr) if k else -1
            gates, out = _shift_insert(n, gates, out, pos, (k, a_new, b_new))
            out = thr

    elif G and r < t_bypass:  # Bypass a gate
        j = rng.randrange(G)
        t = n + j
        k, a, b = gates[j]
        if rng.random() < 0.6:
            s = a if (k == 0 or rng.random() < 0.5) else b
        else:
            s = rng.randrange(t)
        for m in range(j + 1, G):
            k2, a2, b2 = gates[m]
            if a2 == t or b2 == t:
                gates[m] = (k2, s if a2 == t else a2, s if b2 == t else b2)
        if out == t:
            out = s

    else:  # Move the output
        out = rng.randrange(n + G)

    return gates, out


def mutate(n, genome, rng, mix=DEFAULT_MIX):
    gates = list(genome[0])
    out = genome[1]
    for _ in range(1 + (rng.random() < 0.35) + (rng.random() < 0.12)):
        gates, out = _mutate_once(n, gates, out, rng, mix)
    return prune(n, gates, out, False)


def _liveness(n, K, A, B, out):
    G = len(K)
    live = [False] * G
    uses = [0] * (n + G)
    uses[out] += 1
    if out >= n:
        live[out - n] = True
    for j in range(G - 1, -1, -1):
        if live[j]:
            a = A[j]
            uses[a] += 1
            if a >= n:
                live[a - n] = True
            if K[j]:
                b = B[j]
                uses[b] += 1
                if b >= n:
                    live[b - n] = True
    return live, uses


def _node_depths(n, K, A, B):
    """Compute the logic depth of every node (including dead ones)."""
    d = [0] * n
    for j in range(len(K)):
        x = d[A[j]]
        if K[j]:
            y = d[B[j]]
            if y > x:
                x = y
        d.append(x + 1)
    return d


def _resim(n, K, A, B, vals, start, full):
    for j in range(start, len(K)):
        k = K[j]
        if k == 1:
            vals[n + j] = vals[A[j]] & vals[B[j]]
        elif k == 2:
            vals[n + j] = vals[A[j]] | vals[B[j]]
        else:
            vals[n + j] = full ^ vals[A[j]]


def _state_score(n, K, A, B, out, vals, sw_table, sop_metrics, scales):
    """Compute the composite score of the live subgraph held as arrays.
    Matches what fitness() returns for the pruned circuit."""
    if out < n:
        return _composite(0, 0, 0.0, sop_metrics, scales)
    G = len(K)
    live = [False] * G
    live[out - n] = True
    for j in range(G - 1, -1, -1):
        if live[j]:
            a = A[j]
            if a >= n:
                live[a - n] = True
            if K[j]:
                b = B[j]
                if b >= n:
                    live[b - n] = True
    d = [0] * (n + G)
    N = 0
    alpha_sum = 0.0
    for j in range(G):
        if live[j]:
            N += 1
            x = d[A[j]]
            if K[j]:
                y = d[B[j]]
                if y > x:
                    x = y
            d[n + j] = x + 1
            alpha_sum += sw_table[_popcount(vals[n + j])]
    return _composite(N, d[out], alpha_sum / N, sop_metrics, scales)


def _edge_care(n, K, A, B, vals, u, slot, out, full, G):
    """Return bitmask of rows where flipping one fanin of gate u changes the output."""
    k = K[u]
    va = vals[A[u]]
    vb = vals[B[u]] if k else 0
    if slot == 0:
        va ^= full
    else:
        vb ^= full
    nv = _gv(k, va, vb, full)
    if nv == vals[n + u]:
        return 0
    ch = {n + u: nv}
    for j in range(u + 1, G):
        aj = A[j]
        if K[j] == 0:
            if aj in ch:
                v = full ^ ch[aj]
                if v != vals[n + j]:
                    ch[n + j] = v
        else:
            bj = B[j]
            ia = aj in ch
            ib = bj in ch
            if ia or ib:
                x = ch[aj] if ia else vals[aj]
                y = ch[bj] if ib else vals[bj]
                v = (x & y) if K[j] == 1 else (x | y)
                if v != vals[n + j]:
                    ch[n + j] = v
    r = ch.get(out)
    return 0 if r is None else r ^ vals[out]


def _resub_sweep(n, gates, out, tt, ctx):
    """Perform 0-resubstitution: rewire a wire to an existing node that agrees
    wherever the wire is observable. Keep the rewire only if the score drops."""
    sop_metrics, scales = ctx
    gate_only = _gate_only(scales)
    w_d = scales["logic_depth"]
    w_a = scales["switching_activity"]
    G = len(gates)
    K = [x[0] for x in gates]
    A = [x[1] for x in gates]
    B = [x[2] for x in gates]
    full = tt.full
    sw_table = tt.sw_table
    vals = list(tt.inputs)
    for j in range(G):
        vals.append(_gv(K[j], vals[A[j]], vals[B[j]] if K[j] else 0, full))
    live, uses = _liveness(n, K, A, B, out)
    d = _node_depths(n, K, A, B)
    cur = None if gate_only else _state_score(
        n, K, A, B, out, vals, sw_table, sop_metrics, scales
    )
    improved = False

    for u in range(G - 1, -1, -1):
        for slot in ((0,) if K[u] == 0 else (0, 1)):
            if not live[u]:
                break
            src = A[u] if slot == 0 else B[u]
            sole = src >= n and uses[src] == 1
            if gate_only and not sole:
                continue
            c = _edge_care(n, K, A, B, vals, u, slot, out, full, G)
            t = vals[src] & c
            cands = [
                s for s in range(n + u)
                if s != src and (s < n or live[s - n])
                and (vals[s] & c) == t
            ]
            if not cands:
                continue
            if gate_only:
                pick = cands[0]
            else:
                if len(cands) > 1:
                    dn = max(1, d[out])
                    cands.sort(key=lambda s: (
                        w_d * d[s] / dn + w_a * sw_table[_popcount(vals[s])]
                    ))
                pick = None
                best_sc = cur - SCORE_EPS
                saved = vals[n + u:]
                for s in cands[:RESUB0_TRIES]:
                    if slot == 0:
                        A[u] = s
                    else:
                        B[u] = s
                    _resim(n, K, A, B, vals, u, full)
                    sc = _state_score(
                        n, K, A, B, out, vals, sw_table, sop_metrics, scales
                    )
                    if sc < best_sc:
                        best_sc, pick = sc, s
                if slot == 0:
                    A[u] = src
                else:
                    B[u] = src
                vals[n + u:] = saved
                if pick is None:
                    continue
            if slot == 0:
                A[u] = pick
            else:
                B[u] = pick
            _resim(n, K, A, B, vals, u, full)
            live, uses = _liveness(n, K, A, B, out)
            d = _node_depths(n, K, A, B)
            if not gate_only:
                cur = best_sc
            improved = True

    new_gates = tuple((K[j], A[j], B[j]) for j in range(G))
    return new_gates, out, improved


def polish(n, genome, tt, ctx, deep=True):
    """Exact, correctness-preserving local search. Every step must lower the
    composite score defined by ctx = (sop_metrics, scales)."""
    gates, out = prune(n, *genome)
    for _ in range(POLISH_SWEEPS):
        gates, out, improved = _resub_sweep(n, gates, out, tt, ctx)
        gates, out = prune(n, gates, out)
        if improved:
            continue
        if deep and USE_RESUB1:
            step = _resub1_step(n, gates, out, tt, ctx)
            if step is not None:
                gates, out = step
                continue
        break
    return gates, out


def _mffc(n, K, A, B, uses, root):
    """Count the number of gates that become dead if root loses its only use."""
    cnt = 1
    delta = {}
    stack = [root]
    while stack:
        j = stack.pop() - n
        for s in ((A[j],) if K[j] == 0 else (A[j], B[j])):
            if s >= n:
                d = delta.get(s, uses[s]) - 1
                delta[s] = d
                if d == 0:
                    cnt += 1
                    stack.append(s)
    return cnt


def _resub1_step(n, gates, out, tt, ctx):
    """Find one wire whose exclusive logic can be replaced by a single new
    AND/OR of two existing nodes, keeping the rebuild only if the composite
    score drops. Evaluates candidates in array space without pruning on every trial."""
    sop_metrics, scales = ctx
    gate_only = _gate_only(scales)
    G = len(gates)
    if G < 2:
        return None
    K = [x[0] for x in gates]
    A = [x[1] for x in gates]
    B = [x[2] for x in gates]
    full = tt.full
    sw_table = tt.sw_table
    vals = simulate(gates, tt)
    if vals[out] != tt.target:
        return None
    cur_c = _state_score(n, K, A, B, out, vals, sw_table, sop_metrics, scales)
    live, uses = _liveness(n, K, A, B, out)
    live_ids = [s for s in range(n + G) if s < n or live[s - n]]
    and_end = sum(1 for k in K if k <= 1)

    for u in range(G - 1, -1, -1):
        ku = K[u]
        if ku == 0 or not live[u]:
            continue
        for slot in (0, 1):
            src = A[u] if slot == 0 else B[u]
            if src < n or uses[src] != 1:
                continue
            if gate_only and _mffc(n, K, A, B, uses, src) < 2:
                continue
            c = _edge_care(n, K, A, B, vals, u, slot, out, full, G)
            t = vals[src] & c
            options = []
            pos = u if ku == 1 else min(u, and_end)
            options.append((1, pos))
            if ku == 2 and pos != u:
                options.append((2, u))
            tries = 0
            scans = 0
            for kind, pos in options:
                lim = n + pos
                if kind == 1:
                    cand = [
                        s for s in live_ids
                        if s < lim and s != src and (vals[s] & t) == t
                    ]
                else:
                    cand = [
                        s for s in live_ids
                        if s < lim and s != src and ((vals[s] & c) | t) == t
                    ]
                nc = len(cand)
                for i in range(nc):
                    vi = vals[cand[i]]
                    for j in range(i + 1, nc):
                        scans += 1
                        if scans > RESUB1_PAIR_SCAN_CAP:
                            break
                        vj = vals[cand[j]]
                        r = (vi & vj) if kind == 1 else (vi | vj)
                        if (r & c) != t:
                            continue
                        ng, no = _shift_insert(
                            n, list(gates), out, pos, (kind, cand[i], cand[j])
                        )
                        ku2, au, bu = ng[u + 1]
                        if slot == 0:
                            au = lim
                        else:
                            bu = lim
                        ng[u + 1] = (ku2, au, bu)
                        nK = [x[0] for x in ng]
                        nA = [x[1] for x in ng]
                        nB = [x[2] for x in ng]
                        nvals = vals[:lim]
                        for m in range(pos, len(ng)):
                            nvals.append(_gv(
                                nK[m],
                                nvals[nA[m]],
                                nvals[nB[m]] if nK[m] else 0,
                                full,
                            ))
                        if nvals[no] == tt.target:
                            sc = _state_score(
                                n, nK, nA, nB, no, nvals, sw_table,
                                sop_metrics, scales,
                            )
                            if sc < cur_c - SCORE_EPS:
                                return prune(n, ng, no)
                        tries += 1
                        if tries >= RESUB1_TRIES:
                            break
                    if tries >= RESUB1_TRIES or scans > RESUB1_PAIR_SCAN_CAP:
                        break
                if tries >= RESUB1_TRIES or scans > RESUB1_PAIR_SCAN_CAP:
                    break
    return None


def _live_only(n, K, A, B, out):
    G = len(K)
    live = bytearray(G)
    if out >= n:
        live[out - n] = 1
    for j in range(G - 1, -1, -1):
        if live[j]:
            a = A[j]
            if a >= n:
                live[a - n] = 1
            if K[j]:
                b = B[j]
                if b >= n:
                    live[b - n] = 1
    return live


def drift(n, genome, tt, rng, steps=1, dcache=None):
    """Correctness-preserving mutation: rewire random wires to random nodes
    that agree on every row where the wire is observable. dcache optionally
    shares the parent's simulation between children of one generation."""
    gates, out = genome
    G = len(gates)
    if G == 0:
        return genome
    full = tt.full
    K, A, B = (list(x) for x in zip(*gates))
    hit = dcache.get(id(gates)) if dcache is not None else None
    if hit is None:
        vals = simulate(gates, tt)
        live = _live_only(n, K, A, B, out)
        if dcache is not None:
            dcache[id(gates)] = (tuple(vals), bytes(live), gates)
    else:
        vals = list(hit[0])
        live = bytearray(hit[1])
    notn = K.count(0)          # kinds are sorted: NOT gates come first
    touched = set()
    dirty = False

    for _ in range(steps):
        if dirty:
            live = _live_only(n, K, A, B, out)
            dirty = False
        lv = list(compress(range(G), live))
        nl = bisect_left(lv, notn)       # live NOT gates (one wire each)
        m = 2 * len(lv) - nl             # total live wires
        if not m:
            break
        idx = rng.randrange(m)
        if idx < nl:
            u, slot = lv[idx], 0
        else:
            idx -= nl
            u, slot = lv[nl + (idx >> 1)], idx & 1
        src = A[u] if slot == 0 else B[u]
        c = _edge_care(n, K, A, B, vals, u, slot, out, full, G)
        t = vals[src] & c
        cands = [
            s for s in range(n + u)
            if s != src and (s < n or live[s - n]) and (vals[s] & c) == t
        ]
        if not cands:
            continue
        pick = rng.choice(cands)
        if slot == 0:
            A[u] = pick
        else:
            B[u] = pick
        touched.add(u)
        _resim(n, K, A, B, vals, u, full)
        dirty = True

    if not touched:
        return genome
    new = list(gates)
    for u in touched:
        new[u] = (K[u], A[u], B[u])
    return prune(n, new, out, False)


def _report(n, genome, tt, sop_metrics, scales):
    genome = prune(n, *genome)
    wrong, C, N, D, avg = full_metrics(n, genome, tt, sop_metrics, scales)
    return to_list(n, genome), wrong, C, N, D, avg


def run_ga(seed, rng_seed=None, progress_prefix="", show_bar=True):
    rng = random.Random(rng_seed)
    a, minterms = seed_to_minterms(seed)
    target = target_from_seed(seed)
    tt = TruthTable(a, target)
    scales = resolve_scales()
    sop = from_list(build_sop_circuit(a, minterms))
    sop_metrics = baseline_metrics(a, sop, tt)
    ctx = (sop_metrics, scales)
    mix = mutation_mix(scales)
    X = rounds_for(a)
    bar_step = max(1, X // 100)

    if len(minterms) in (0, tt.rows):
        best = constant_genome(a, len(minterms) != 0)
        if show_bar:
            finish_progress_bar(X, X, prefix=progress_prefix)
        return _report(a, best, tt, sop_metrics, scales)

    cache = {}

    idc = {}

    def fit(g):
        gt = g[0]
        e = idc.get(id(gt))
        if e is not None and e[0] is gt and e[1] == g[1]:
            return e[2]
        key = (hash(gt), g[1])
        f = cache.get(key)
        if f is None:
            if len(cache) > CACHE_LIMIT:
                cache.clear()
            f = cache[key] = fitness(a, g, tt, sop_metrics, scales)
        idc[id(gt)] = (gt, g[1], f)
        return f

    # ---- Starting population: SOP + polished forms + mutants + random ----
    polished = set()
    polish_calls = 0
    best_g = sop
    best_fit = fit(sop)
    stagnant = 0

    def consider(g):
        nonlocal best_g, best_fit, stagnant
        f = fit(g)
        if f < best_fit:
            best_g, best_fit, stagnant = g, f, 0
            return True
        return False

    def do_polish(g, deep=True):
        nonlocal polish_calls
        polished.add((hash(g[0]), g[1]))
        pg = polish(a, g, tt, ctx, deep)
        polish_calls += 1
        polished.add((hash(pg[0]), pg[1]))
        consider(pg)
        return pg

    injected_seeds = [sop]
    pg = do_polish(sop, deep=False)
    if pg != sop:
        injected_seeds.append(pg)
    pg2 = do_polish(pg)
    if pg2 != pg:
        injected_seeds.append(pg2)

    population = list(injected_seeds)
    seen = set(population)
    attempts = 0
    max_init_gates = max(6, len(sop[0]) + 4)

    while len(population) < POPULATION and attempts < POPULATION * 25:
        attempts += 1
        if rng.random() < RANDOM_FRACTION:
            cand = random_genome(a, rng, max_gates=max_init_gates)
        else:
            base = rng.choice(injected_seeds)
            if rng.random() < DRIFT_PROB:
                cand = drift(a, base, tt, rng,
                             steps=rng.randint(1, DRIFT_MAX_STEPS))
            else:
                cand = mutate(a, base, rng, mix)
        if cand not in seen:
            seen.add(cand)
            population.append(cand)
            consider(cand)

    while len(population) < POPULATION:
        base = rng.choice(injected_seeds)
        population.append(mutate(a, base, rng, mix))

    # ---- Main evolution loop ----
    final_round = X
    for rnd in range(1, X + 1):
        final_round = rnd
        idc.clear()
        population.sort(key=fit)
        top_g = population[0]
        top_fit = fit(top_g)

        if top_fit < best_fit:
            best_g, best_fit, stagnant = top_g, top_fit, 0
        else:
            stagnant += 1

        if top_fit[0] == 0 and (hash(top_g[0]), top_g[1]) not in polished and polish_calls < MAX_POLISH_CALLS:
            do_polish(top_g, deep=True)
        elif (
            rnd % POLISH_EVERY == 0
            and polish_calls < MAX_POLISH_CALLS
            and best_fit[0] == 0
        ):
            threshold = best_fit[1] * POLISH_TOLERANCE
            for cand in population[:KEEP_N]:
                cf = fit(cand)
                if cf[0] == 0 and cf[1] <= threshold and (hash(cand[0]), cand[1]) not in polished:
                    do_polish(cand, deep=True)
                    break

        if show_bar and (rnd % bar_step == 0 or rnd == X):
            print_progress_bar(rnd, X, prefix=progress_prefix)

        if stagnant >= STAGNATION_LIMIT:
            break

        # Periodic diversity injection during prolonged stagnation
        if stagnant > 0 and stagnant % 60 == 0:
            inject_count = max(4, POPULATION // 16)
            for idx in range(POPULATION - inject_count, POPULATION):
                if rng.random() < 0.5:
                    population[idx] = random_genome(
                        a, rng, max_gates=max_init_gates)
                else:
                    population[idx] = mutate(
                        a,
                        drift(a, best_g, tt, rng, steps=rng.randint(
                            1, DRIFT_MAX_STEPS)),
                        rng,
                        mix,
                    )

        parents = population[:KEEP_N]
        dcache = {}
        next_pop = list(population[:ELITE_N])
        if best_g not in next_pop:
            next_pop[-1] = best_g
        next_seen = set(next_pop)

        fill_attempts = 0
        while len(next_pop) < POPULATION and fill_attempts < POPULATION * 12:
            fill_attempts += 1
            if rng.random() < CROSSOVER_PROB and len(parents) >= 2:
                pa, pb = rng.sample(parents, 2)
                child = crossover(a, pa, pb, rng)
                if rng.random() < 0.5:
                    child = mutate(a, child, rng, mix)
            else:
                parent = rng.choice(parents)
                pf = fit(parent)
                if pf[0] == 0 and rng.random() < DRIFT_PROB:
                    child = drift(
                        a, parent, tt, rng, steps=rng.randint(
                            1, DRIFT_MAX_STEPS), dcache=dcache
                    )
                    if rng.random() < 0.25:
                        child = mutate(a, child, rng, mix)
                else:
                    child = mutate(a, parent, rng, mix)

            if child not in next_seen:
                next_seen.add(child)
                next_pop.append(child)
                consider(child)

        while len(next_pop) < POPULATION:
            parent = rng.choice(parents)
            next_pop.append(mutate(a, parent, rng, mix))

        population = next_pop

    if show_bar:
        finish_progress_bar(final_round, X, prefix=progress_prefix)

    return _report(a, best_g, tt, sop_metrics, scales)


def _eval_seed_worker(args):
    run_idx, seed_idx, seed, rng_seed = args
    result = run_ga(seed, rng_seed=rng_seed, show_bar=False)
    return run_idx, seed_idx, result


def evaluate_runs(seeds, runs, base_rng_seed=None):
    """Run every seed `runs` times (all in parallel). Returns a list with one
    entry per run; each entry is a list of (seed, result) in seed order.
    Every run gets its own random run seeds, so runs are independent."""
    total = len(seeds) * runs
    if total == 0:
        return []
    rng = random.Random(base_rng_seed)
    tasks = [
        (r, i, seed, rng.randrange(1 << 30))
        for r in range(runs)
        for i, seed in enumerate(seeds)
    ]
    results = [[None] * len(seeds) for _ in range(runs)]
    workers = min(total, os.cpu_count() or 1)

    if SHOW_PROGRESS_BAR:
        print_progress_bar(0, total, prefix="Working")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_eval_seed_worker, t) for t in tasks]
        completed = 0
        for future in as_completed(futures):
            r, i, res = future.result()
            results[r][i] = (seeds[i], res)
            completed += 1
            if SHOW_PROGRESS_BAR:
                print_progress_bar(completed, total, prefix="Working")

    if SHOW_PROGRESS_BAR:
        finish_progress_bar(total, total, prefix="Working")

    return results


def _seed_text(seed):
    return f"[{seed[0]}, {seed[1]}]"


def format_table(rows):
    """Part 1: the graph (table) of metrics, one row per seed."""
    headers = ("Seed", "Gate Count", "Logic Depth",
               "Switching Activity", "Combined Score")
    body = []
    for seed, res in rows:
        _, _, score, gates, depth, switching = res
        body.append((
            _seed_text(seed),
            str(gates),
            str(depth),
            f"{switching:.6f}",
            f"{score:.6f}" if score is not None else "N/A",
        ))

    widths = [
        max(len(headers[c]), *(len(row[c]) for row in body))
        for c in range(len(headers))
    ]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt(cells):
        parts = [cells[0].ljust(widths[0])]
        parts += [cells[c].rjust(widths[c]) for c in range(1, len(cells))]
        return "| " + " | ".join(parts) + " |"

    out = [line, fmt(headers), line]
    for row in body:
        out.append(fmt(row))
    out.append(line)
    return "\n".join(out)


def format_circuits(rows):
    """Part 2: the circuit output, one line per seed: [a, c] - [circuit]."""
    return "\n".join(f"{_seed_text(seed)} - {res[0]}" for seed, res in rows)


def run_and_report(seeds, runs, output_path="Data.txt"):
    all_runs = evaluate_runs(seeds, runs)
    sections = []
    for r, rows in enumerate(all_runs, start=1):
        sections.append("\n".join([
            "=" * 60,
            f"RUN #{r} of {runs}  (batch of {len(seeds)} seed(s))",
            "=" * 60,
            "",
            "Graph:",
            format_table(rows),
            "",
            "Circuits:",
            format_circuits(rows),
        ]))

    report = "\n\n".join(sections)
    print(f"\n{report}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {output_path}")


def ask_runs():
    """Always asks how many times to run; enter 1 to run once."""
    while True:
        raw = input("How many times to run? (enter 1 to run once): ").strip()
        try:
            runs = int(raw)
            if runs <= 0:
                raise ValueError
            return runs
        except ValueError:
            print("Please enter a whole number of 1 or more.")


def main():
    menu = textwrap.dedent("""
        === Logic Synthesis Genetic Algorithm (v7) ===
        1. Run an individual seed ([a, c])
        2. Run a batch of seeds (paste a list, end with 'END' or blank line)
        3. Run a batch of random seeds
        4. Quit
    """).strip()

    while True:
        print(f"\n{menu}")
        choice = input("Select an option (1-4): ").strip()

        if choice == "1":
            raw = input("Enter seed [a, c]: ").strip()
            try:
                seed = parse_seed(raw)
                seed_to_minterms(seed)
            except ValueError as exc:
                print(f"Invalid seed: {exc}")
                continue
            runs = ask_runs()
            run_and_report([seed], runs)

        elif choice == "2":
            print("Paste seeds one per line ([a, c]). "
                  "Enter 'END' or an empty line to finish:")
            lines = []
            while True:
                line = input()
                if not line.strip() or line.strip().upper() == "END":
                    break
                lines.append(line)
            try:
                seeds = parse_mass_seeds(lines)
            except ValueError as exc:
                print(f"Invalid seed list: {exc}")
                continue
            if not seeds:
                print("No seeds entered.")
                continue
            runs = ask_runs()
            run_and_report(seeds, runs)

        elif choice == "3":
            try:
                a = int(
                    input(f"Number of inputs ({MIN_INPUTS}..{MAX_INPUTS}): ").strip())
                if not MIN_INPUTS <= a <= MAX_INPUTS:
                    raise ValueError(
                        f"Inputs must be in {MIN_INPUTS}..{MAX_INPUTS}.")
                count = int(input("How many random seeds?: ").strip())
                if count <= 0:
                    raise ValueError("Count must be positive.")
            except ValueError as exc:
                print(f"Invalid input: {exc}")
                continue
            runs = ask_runs()
            max_c = (1 << (1 << a)) - 1
            seeds = [[a, random.randint(0, max_c)] for _ in range(count)]
            run_and_report(seeds, runs)

        elif choice == "4":
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
