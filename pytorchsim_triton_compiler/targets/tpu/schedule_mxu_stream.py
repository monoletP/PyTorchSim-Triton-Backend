"""schedule_mxu_stream: where each op of a block that drives the matrix unit is issued, its unit ops
(mxu.*) in lower_matmul's order so their lag bound holds. They take and give registers only: a bank
access moves past them, and past another it cannot alias."""
import functools
import heapq
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ...dialect.pytorchsim import LaneIdOp  # noqa: E402
from ...passes.utils.ir_utils import const_index, const_int, producer, trip_count, walk
from .pack import PACK_OP  # noqa: E402
from . import mxu  # noqa: E402
from .pytorchsim_tpu import MxuMatmulOp, MxuPopOp, MxuPrepOp, MxuPushOp, MxuPrepMxOp, MxuPushMxOp, MxuMatmulMxOp  # noqa: E402
from ...passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

MXU_OPS = frozenset((MxuPrepOp.OPERATION_NAME, MxuPushOp.OPERATION_NAME, MxuMatmulOp.OPERATION_NAME,
                     MxuPopOp.OPERATION_NAME, MxuPrepMxOp.OPERATION_NAME, MxuPushMxOp.OPERATION_NAME, MxuMatmulMxOp.OPERATION_NAME))


def run(module, **_):
    """In a module that drives the matrix unit: every block that holds a vcix op with its repeats merged and
    its accesses rebased, every loop that drives the unit with what it does not vary moved out, and every such
    block's ops placed."""
    if not any(o.name in MXU_OPS for o in walk(module.operation)):
        return module
    for block in _driving_blocks(module):
        _merge_repeats(block)
        _rebase(block)
    loops = [o for o in walk(module.operation) if o.name == "affine.for" and _drives(o)]
    for loop in reversed(loops):
        _hoist_invariants(loop)
    for block in _driving_blocks(module):
        _merge_repeats(block)
        _schedule(block)
    return module


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op convert-to-vcix writes as one."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from .to_vcix import TO_VCIX
    return frozenset(TO_VCIX)


def _drives(op):
    return any(_is_vcix(o) for o in walk(op))


def _driving_blocks(module):
    """Every block a vcix op sits in directly, each once, in program order."""
    seen, out = set(), []
    for o in walk(module.operation):
        if _is_vcix(o) and o.block not in seen:
            seen.add(o.block)
            out.append(o.block)
    return out


def _is_memref(t):
    return isinstance(t, ir.MemRefType) or isinstance(t, ir.UnrankedMemRefType)


def _is_value(op):
    """An op that takes no buffer and gives a value, outside the unit: it moves wherever its
    operands are defined."""
    return (not _is_vcix(op) and not op.regions and len(op.results) > 0
            and not any(_is_memref(v.type) for v in op.operands)
            and not any(_is_memref(r.type) for r in op.results))


def _defined_inside(op):
    inside = set()
    for o in walk(op):
        inside.update(o.results)
        for region in o.regions:
            for block in region.blocks:
                inside.update(block.arguments)
    for region in op.regions:
        for block in region.blocks:
            inside.update(block.arguments)
    return inside


def _hoist_invariants(loop):
    """Each value op of `loop`'s body whose operands come from outside it, moved before it; a loop
    that runs at least once, so nothing is computed that the program would not."""
    if not (trip_count(loop) or 0):
        return
    inside = _defined_inside(loop)
    body = loop.regions[0].blocks[0]
    for o in [x.operation for x in body.operations]:
        if _is_value(o) and not any(v in inside for v in o.operands):
            o.move_before(loop)
            inside.difference_update(o.results)


def _merge_repeats(block):
    """A value op of `block` that repeats an earlier one -- same op, operands, attributes and
    types -- replaced by it."""
    held = {}
    for o in [x.operation for x in block.operations]:
        # Each nest's lane number stays its own: merged, the one vector and all a mask makes of it
        # live from the first nest that reads them to the last, which llc then spills (a causal
        # prefill's query blocks, unrolled, each mask the same rows).
        if not _is_value(o) or o.name == LaneIdOp.OPERATION_NAME:
            continue
        attrs = tuple((a.name, a.attr) for a in (o.attributes[k] for k in range(len(o.attributes))))
        key = (o.name, tuple(o.operands), tuple(r.type for r in o.results))
        for prev_attrs, prev in held.get(key, ()):
            if prev_attrs == attrs:
                for new, old in zip(o.results, prev.results):
                    new.replace_all_uses_with(old)
                o.erase()
                break
        else:
            held.setdefault(key, []).append((attrs, o))


def _linear(v, memo):
    """`v` as ({leaf: coefficient}, constant) over arith's integer add, sub and multiply by a
    constant; any other value is a leaf of its own."""
    if v in memo:
        return memo[v]
    c = const_int(v)
    got = ({}, c) if c is not None else None
    owner = v.owner if not isinstance(v, ir.BlockArgument) else None
    name = owner.name if got is None and isinstance(owner, (ir.Operation, ir.OpView)) else None
    if name in ("arith.addi", "arith.subi"):
        (a, ca), (b, cb) = (_linear(x, memo) for x in owner.operands)
        s = 1 if name == "arith.addi" else -1
        terms = dict(a)
        for k, n in b.items():
            terms[k] = terms.get(k, 0) + s * n
        got = ({k: n for k, n in terms.items() if n}, ca + s * cb)
    elif name == "arith.muli":
        (a, ca), (b, cb) = (_linear(x, memo) for x in owner.operands)
        if not a or not b:
            (t, ct), k = ((a, ca), cb) if not b else ((b, cb), ca)
            got = ({x: n * k for x, n in t.items() if n * k}, ct * k)
    if got is None:
        got = ({v: 1}, 0)
    memo[v] = got
    return got


def _access(op):
    """(buffer, indices, length, writes) of a one-dimensional vector transfer, length None where
    the access is not one run of the buffer's last dimension; None for any other op."""
    from mlir.dialects import vector
    view = op.opview
    if isinstance(view, vector.TransferReadOp):
        base, vec, writes, at = op.operands[0], op.results[0].type, False, 1
    elif isinstance(view, vector.TransferWriteOp):
        base, vec, writes, at = op.operands[1], op.operands[0].type, True, 2
    else:
        return None
    rank = len(ir.MemRefType(base.type).shape)
    shape = ir.VectorType(vec).shape
    perm = ir.AffineMapAttr(op.attributes["permutation_map"]).value
    run = len(shape) == 1 and perm == ir.AffineMap.get_minor_identity(rank, 1)
    return base, list(op.operands[at:at + rank]), shape[0] if run else None, writes


def _root(v):
    """The buffer `v` names, as mxu reads it, through a packed view too."""
    while True:
        r = mxu.buffer_root(v)
        p = None if isinstance(r, tuple) else producer(r)
        if p is None or p.name != PACK_OP:
            return r
        v = p.operands[0]


def _apart(a, b, memo):
    """Do accesses `a` and `b` of one root touch no element in common? (Accesses of two roots are
    apart when both roots are fresh; _depends decides that from the roots alone.)"""
    if a[0] != b[0] or a[2] is None or b[2] is None:
        return False
    diffs = []
    for x, y in zip(a[1], b[1]):
        (tx, cx), (ty, cy) = _linear(x, memo), _linear(y, memo)
        if tx != ty:
            return False
        diffs.append(cx - cy)
    last = diffs.pop()
    return not any(diffs) and (last >= b[2] or -last >= a[2])


def _rebase(block):
    """Each access of `block` at a constant distance from an earlier one of the same buffer, row
    and terms reads its offset as that one's plus the distance: one base a set, kept in a register
    by llc and stepped by an immediate, where `x + c` each would be a constant of its own."""
    from mlir.dialects import arith
    sets, memo = {}, {}
    for o in [x.operation for x in block.operations]:
        acc = _access(o)
        if acc is None or acc[2] is None:
            continue
        at = (2 if acc[3] else 1) + len(acc[1]) - 1
        terms, c = _linear(o.operands[at], memo)
        if terms:
            key = (acc[0], tuple(acc[1][:-1]), frozenset(terms.items()))
            sets.setdefault(key, []).append((c, o, at))
    for (first_c, first, first_at), *rest in sets.values():
        base, made = first.operands[first_at], {}
        for c, o, at in rest:
            if c != first_c and c not in made:
                with ir.InsertionPoint(o):
                    made[c] = arith.AddIOp(base, const_index(c - first_c)).result
            o.operands[at] = base if c == first_c else made[c]
    _drop_unread(block)


def _drop_unread(block):
    """Every value op of `block` nothing reads, erased."""
    for o in reversed([x.operation for x in block.operations]):
        if _is_value(o) and not any(len(list(r.uses)) for r in o.results):
            o.erase()


def _uses_in(op, index):
    """The ops of the block (by position in `index`) whose values `op` reads, its regions' too."""
    out = set()
    for o in [op] + walk(op):
        for v in o.operands:
            owner = v.owner if not isinstance(v, ir.BlockArgument) else None
            if isinstance(owner, (ir.Operation, ir.OpView)) and owner.operation in index:
                out.add(index[owner.operation])
    return out


def _depends(ops):
    """For each op, the earlier ones it must stay after: what it reads, the unit's op before it,
    an access it could alias of which one writes, and every effect across an op of unknown effects."""
    index = {o: i for i, o in enumerate(ops)}
    kind = []
    for o in ops:
        acc = _access(o)
        kind.append("vcix" if _is_vcix(o) else acc if acc else "value" if _is_value(o)
                    else "barrier")
    reads = [_uses_in(o, index) - {i} for i, o in enumerate(ops)]
    preds = [set(r) for r in reads]
    memo, last_vcix, last_barrier, since = {}, None, None, []
    root_of, fresh_of = {}, {}

    def root(v):
        if v not in root_of:
            root_of[v] = _root(v)
        return root_of[v]

    def fresh(r):
        if r not in fresh_of:
            fresh_of[r] = mxu.is_fresh(r)
        return fresh_of[r]

    # The accesses since the last barrier, by root and by whether they write; `shared` holds those of
    # a root that is not fresh, which every access of another root depends on.
    by_root, shared, rooted = {}, ([], []), []
    for i, k in enumerate(kind):
        if k == "value":
            continue
        if last_barrier is not None:
            preds[i].add(last_barrier)
        if k == "barrier":
            preds[i].update(since)
            if last_vcix is not None:
                preds[i].add(last_vcix)
            last_barrier, since = i, []
            by_root, shared, rooted = {}, ([], []), []
            continue
        if k == "vcix":
            if last_vcix is not None:
                preds[i].add(last_vcix)
            last_vcix = i
            continue
        r, w = root(k[0]), k[3]
        same = by_root.setdefault(r, ([], []))
        for j in (same[0] + same[1] if w else same[1]):
            if not _apart(kind[j], k, memo):
                preds[i].add(j)
        if fresh(r):
            preds[i].update(shared[1])
            if w:
                preds[i].update(shared[0])
        else:
            preds[i].update(j for j, rj in rooted if rj != r and (w or kind[j][3]))
        same[w].append(i)
        if not fresh(r):
            shared[w].append(i)
        rooted.append((i, r))
        since.append(i)
    return kind, preds, reads


def _narrow(op):
    """Does `op` make or store a vector of 16-bit elements?"""
    vals = list(op.results) + ([op.operands[0]] if op.name == "vector.transfer_write" else [])
    for v in vals:
        if isinstance(v.type, ir.VectorType):
            if str(ir.VectorType(v.type).element_type) in ("bf16", "f16", "i16"):
                return True
    return False


def _scalar(op):
    return all(not isinstance(r.type, (ir.VectorType, ir.ShapedType)) for r in op.results)


def _schedule(block):
    """The block's ops by (slot, tier, level): a unit op at its place in the stream, what a pop run's
    results are combined with and the operand pushed after it read before the run, each pop's result
    used after the next pop, the rest before what waits on them; in a slot address arithmetic, then
    breadth-first."""
    ops = [o.operation for o in block.operations]
    term = ops.pop() if ops and ops[-1].has_trait(ir.IsTerminatorTrait) else None
    kind, preds, reads = _depends(ops)
    n = len(ops)
    succs, users = [[] for _ in range(n)], [[] for _ in range(n)]
    for i in range(n):
        for p in preds[i]:
            succs[p].append(i)
        for p in reads[i]:
            users[p].append(i)
    unit = [i for i in range(n) if kind[i] == "vcix"]
    order_of = {i: k for k, i in enumerate(unit)}
    slot = [None] * n
    for i in unit:
        slot[i] = order_of[i]
    for s, e in _pop_runs(ops, unit):
        reached = set()
        for k in range(s, e + 1):
            mine = set()
            _forward(unit[k], users, kind, mine)
            at = min(k + 2, e + 1)
            for i in mine:
                slot[i] = at if slot[i] is None else max(slot[i], at)
            reached |= mine
        ahead = (_backward(reached, reads, kind) - reached) | _backward(
            _first_operand(ops, unit, e + 1), reads, kind)
        for i in ahead:
            if slot[i] is None or slot[i] > s:
                slot[i] = s
    before = 0
    default = []
    for i in range(n):
        default.append(before)
        before += kind[i] == "vcix"
    for i in reversed(range(n)):
        if kind[i] == "vcix":
            continue
        wait = [slot[u] for u in users[i]] + ([slot[i]] if slot[i] is not None else [])
        slot[i] = min(wait) if wait else default[i]
    # In a slot: address arithmetic, then 32-bit vector work, then 16-bit (an epilogue's cast to bf16 and
    # its store): llc sets vtype once each way, where interleaved each pair of them costs a vsetvli, which
    # the in-order core waits out.
    tier = [0 if kind[i] == "value" and _scalar(ops[i]) else 2 if _narrow(ops[i]) else 1 for i in range(n)]
    level = [0] * n
    for i in range(n):
        same = [level[p] + 1 for p in preds[i]
                if slot[p] == slot[i] and tier[p] == tier[i] == 1 and kind[p] != "vcix"]
        level[i] = max(same) if same else 0
    key = [(slot[i], 1 if kind[i] == "vcix" else 0, tier[i], level[i], i) for i in range(n)]
    order = _topological(n, preds, succs, key, [k == "value" for k in kind])
    if [i for i in order if kind[i] == "vcix"] != unit:
        raise RuntimeError(f"{NAME} moved a vcix op past another")
    if term is not None:
        for i in order:
            ops[i].move_before(term)
    return order


def _pop_runs(ops, unit):
    """(first, last) positions in the stream of each run of unit ops that give a value -- pops."""
    runs, start = [], None
    for k, i in enumerate(unit + [None]):
        pop = i is not None and ops[i].name == MxuPopOp.OPERATION_NAME
        if pop and start is None:
            start = k
        elif not pop and start is not None:
            runs.append((start, k - 1))
            start = None
    return runs


def _first_operand(ops, unit, k):
    """The pushes from stream position `k` that carry one operand: a vmatprep and the push after
    it, or the one push; none where `k` is past the stream or a pop."""
    out = []
    while k < len(unit) and not len(ops[unit[k]].results):
        out.append(unit[k])
        if not _prepares(ops[unit[k]]):
            break
        k += 1
    return out


def _prepares(op):
    return op.name == MxuPrepOp.OPERATION_NAME


def _backward(starts, reads, kind):
    """Every op the ops `starts` read, transitively, short of the unit's ops and the barriers."""
    seen, stack = set(), list(starts)
    while stack:
        for p in reads[stack.pop()]:
            if p not in seen and kind[p] not in ("vcix", "barrier"):
                seen.add(p)
                stack.append(p)
    return seen


def _forward(i, users, kind, reached):
    """Every op that reads op `i`'s values, transitively, short of the unit's ops."""
    stack = [i]
    while stack:
        for u in users[stack.pop()]:
            if u not in reached and kind[u] != "vcix" and kind[u] != "barrier":
                reached.add(u)
                stack.append(u)


def _topological(n, preds, succs, key, value=None):
    """The ops in an order every pred precedes, the smallest key first among those ready. A value
    op (`value`) of a later key than an op still to come that is not one waits while such an op is
    ready: else, when that op waits on one of a later slot, the values of every slot up to it run
    first and live through all of it (a later nest's lane number and its mask, from the top)."""
    if value is None:
        value = [False] * n
    left = [len(p) for p in preds]
    ready = [key[i] for i in range(n) if not left[i] and not value[i]]
    vready = [key[i] for i in range(n) if not left[i] and value[i]]
    heapq.heapify(ready)
    heapq.heapify(vready)
    rest = [key[i] for i in range(n) if not value[i]]
    heapq.heapify(rest)
    done, out = [False] * n, []
    while ready or vready:
        while rest and done[rest[0][-1]]:
            heapq.heappop(rest)
        front = rest[0] if rest else None
        if vready and (not ready or vready[0] < ready[0]) and (
                not ready or front is None or vready[0] <= front):
            i = heapq.heappop(vready)[-1]
        elif ready:
            i = heapq.heappop(ready)[-1]
        else:
            i = heapq.heappop(vready)[-1]
        done[i] = True
        out.append(i)
        for u in succs[i]:
            left[u] -= 1
            if not left[u]:
                heapq.heappush(vready if value[u] else ready, key[u])
    if len(out) != n:
        raise RuntimeError(f"{NAME} found a cycle among a block's ops")
    return out
