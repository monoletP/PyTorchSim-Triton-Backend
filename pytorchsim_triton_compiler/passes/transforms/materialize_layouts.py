"""pytorchsim-materialize-layouts: the layouts TritonGPU decided made into shapes -- each tile laid
out as [lane, depth...] by its linear layout, a replica built where a broadcast widens it, a
pytorchsim.convert_layout only where a conversion stands, and the encodings gone."""

import math

from ...contract.stop import Reason, Refusal
from ...dialect import pytorchsim
from ..utils.bank_layout import is_one_bank
from ..utils.indexing_maps import get_kept_axes, maps_of
from ..utils.ir_utils import (
    FOR_ARGS, FOR_INITS, attrs_of, funcs, get_condition_forwarded, indexing_maps, int_array, is_reshape_shape,
    iterator_types, name_of, op_of, operand_segments, parallel_iterator, producer, set_indexing_maps,
    unread_destinations, walk, writes_through_this_operand)
from ..utils.linear_layout import (
    compose_reshape, digit_bounds, drop_dims, get_bases, lanes_on_one_dim, physical_perm, spell)

kHandled = ("tensor.empty", "tensor.splat", "bufferization.alloc_tensor", "linalg.generic",
            "linalg.fill", "linalg.transpose", "linalg.broadcast",
            "linalg.reduce", "pytorchsim.dot", "pytorchsim.dot_scaled", "tensor.collapse_shape",
            "tensor.expand_shape", "tensor.reshape", "scf.for", "scf.yield", "scf.while",
            "scf.condition", "scf.if", "tensor.extract_slice",
            "tensor.insert_slice", "tensor.extract", "tensor.insert",
            "ttg.convert_layout", pytorchsim.TransferOp.OPERATION_NAME, pytorchsim.GatherOp.OPERATION_NAME)
kPlainTransfer = pytorchsim.stated_attributes(pytorchsim.TransferOp.OPERATION_NAME)
kFresh = ("tensor.empty", "bufferization.alloc_tensor")
kReshape = ("tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape")
kSlice = ("tensor.extract_slice", "tensor.insert_slice")
kElement = ("tensor.extract", "tensor.insert")
def run(module, **_):
    """The layouts are DECIDED ABOVE, in the TritonGPU encodings the types carry: this pass reads
    them -- the lane axis leads -- prepares the IR, and permutes every tile into its order with the
    copies the encodings' conversions ask for."""
    _rewrite_replica_broadcasts(module)
    _rewrite_reshape_pairs(module)
    _rewrite_into_digits(module)
    _fold_reshape_round_trips(module)
    for func in funcs(module):
        _rewrite_implicit_broadcasts(func)
    for func in funcs(module):
        for op in list(walk(func.operation)):
            _rewrite_unread_destinations(op)
    # a destination nothing reads leaves what made it unused: gone before the plan turns a layout
    # change of it into a copy, which writes and so would stay
    _erase_unused(module)
    stuck = [w for w in (_get_unrewritable(f) for f in funcs(module)) if w]
    if stuck:
        raise NotImplementedError(
            "pytorchsim-materialize-layouts has no rewrite for %s" % stuck[0])
    plan = _read_plan_physical(module)
    if not isinstance(plan, str):
        plan = _rewrite_same_order_conversions(module, plan)
    if isinstance(plan, str):
        raise NotImplementedError(
            "pytorchsim-materialize-layouts found no plan: %s" % plan)
    _apply_plan(module, plan)
    _remove_encodings(module)
    return module


def _rewrite_implicit_broadcasts(func):
    from mlir.dialects import linalg, tensor
    from mlir.ir import (
        Operation, AffineMap, AffineMapAttr, ArrayAttr, DenseI64ArrayAttr, InsertionPoint, ShapedType)
    for op in list(walk(func.operation)):
        maps = maps_of(op)
        if maps is None or not maps or maps[-1] is None:
            continue
        walked = [d for d in maps[-1] if d is not None]
        if len(walked) != len(maps[-1]):
            continue
        extents = _get_iteration_extents(op, maps)
        values = list(op.operands) + list(op.results)
        if op.attributes.get("indexing_maps") is None:
            continue
        for k in range(len(maps) - 1):
            dims = maps[k]
            if dims is None or k >= len(values) or not _has_shape(
                    values[k]):
                continue
            if dims and any(d is None for d in dims):
                collapsed = _build_collapsed_units(op, values[k], dims)
                if collapsed is None:
                    continue
                values[k] = collapsed
                dims = [d for d in dims if d is not None]
            if len(dims) != len(ShapedType(values[k].type).shape):
                continue
            missing = [d for d in walked if d not in dims]
            if not missing or any(d not in extents for d in missing):
                continue
            if (len(ShapedType(values[k].type).shape) + len(missing)
                    != len(walked)):
                continue
            shape = [extents[d] for d in walked]
            elt = ShapedType(values[k].type).element_type
            with InsertionPoint(op):
                empty = Operation.create("tensor.empty", results=[
                    _get_type_like(op.results[0], shape, elt)]).result
                wide = linalg.BroadcastOp(
                    [empty.type], values[k], empty,
                    DenseI64ArrayAttr.get(
                        sorted(walked.index(d) for d in missing)))
            blk = wide.regions[0].blocks.append(elt, elt)
            with InsertionPoint(blk):
                linalg.YieldOp([blk.arguments[0]])
            op.operands[k] = wide.results[0]
            got = list(op.attributes["indexing_maps"])
            n_dims = AffineMapAttr(got[-1]).value.n_dims
            ident = AffineMap.get_identity(n_dims)
            got[k] = AffineMapAttr.get(
                AffineMap.get(n_dims, 0, [ident.results[d] for d in walked]))
            op.attributes["indexing_maps"] = ArrayAttr.get(got)


def _get_iteration_extents(op, maps):
    from mlir.ir import ShapedType
    out = {}
    values = list(op.operands) + list(op.results)
    for k, dims in enumerate(maps):
        if dims is None or k >= len(values):
            continue
        try:
            shape = list(ShapedType(values[k].type).shape)
        except (TypeError, ValueError):
            continue
        for a, d in enumerate(dims):
            if d is not None and a < len(shape):
                out.setdefault(d, shape[a])
    return out


def _has_shape(v):
    from mlir.ir import ShapedType
    try:
        ShapedType(v.type).shape
        return True
    except (TypeError, ValueError):
        return False


def _rewrite_unread_destinations(op):
    from mlir.ir import InsertionPoint, Operation, RankedTensorType
    for slot in sorted(unread_destinations(op)):
        v = op.operands[slot]
        if not isinstance(v.type, RankedTensorType):
            continue
        made = producer(v)
        if (made is not None and name_of(made) == "tensor.empty"
                and len(list(v.uses)) == 1):
            continue
        with InsertionPoint(op):
            fresh = Operation.create("tensor.empty", results=[v.type])
        op.operands[slot] = fresh.results[0]


def _get_unrewritable(func):
    for raw in walk(func.operation):
        op = op_of(raw)
        values = list(op.operands) + list(op.results)
        tensors = [v for v in values if _is_tensor(v) and not is_reshape_shape(v)]
        if not tensors:
            continue
        nm = name_of(op)
        if nm not in kHandled and not _is_a_lone_tile(op, tensors):
            return nm + _get_why_layouts_differ(op, tensors)
        if not all(_is_static(v) for v in tensors):
            return nm + " (a dynamic shape)"
        if nm in kFresh and not _is_fresh(op) and _get_copied(op) is None:
            return nm + " (not fresh)"
        if nm == pytorchsim.TransferOp.OPERATION_NAME:
            extra = [getattr(a, "name", a) for a in op.attributes
                     if getattr(a, "name", a) not in kPlainTransfer]
            if extra:
                return nm + " (" + ", ".join(sorted(map(str, extra))) + ")"
    return None


def _is_a_lone_tile(op, tensors):
    """An op with no region whose only values are tiles of one type: no axis of one is related to
    another axis of any, so a layout permutes them all alike and their types are all it changes."""
    values = list(op.operands) + list(op.results)
    return (len(tensors) == len(values) and len({str(v.type) for v in values}) == 1
            and not len(op.operation.regions))


def _get_why_layouts_differ(op, tensors):
    """Why an op of tiles alone is still refused: its tiles are in more than one layout, and one op
    moves no tile from one layout to another -- the change belongs between ops."""
    values = list(op.operands) + list(op.results)
    if (len(tensors) != len(values) or len(op.operation.regions)
            or all(v.type == values[0].type for v in values)):
        return ""
    return (" (its tiles are in different layouts, and one op does not move a tile from one "
            "layout to another: issue it in one layout and change layouts between ops -- for "
            "vcix, an `iv` in the operand's layout and a `v.i` in the result's)")


def _is_static(v):
    from mlir.ir import ShapedType
    return all(d != ShapedType.get_dynamic_size() for d in v.type.shape)


def _finish_plan(module, perms, copies, reshape_plan):
    wanted = {(op_of(o).operation, k): w for o, k, w in copies}
    if not all(_is_carried_in_one_order(op_of(raw), perms, wanted)
               for func in funcs(module) for raw in walk(func.operation)
               if name_of(op_of(raw)) == "scf.for"):
        return "an scf.for whose carried tile takes two orders"
    for raw in [r for func in funcs(module) for r in walk(func.operation)
                if name_of(op_of(r)) == "scf.while"]:
        got = _get_while_carried_orders(op_of(raw), perms, wanted)
        if got is None:
            return "an scf.while whose carried tile takes two orders"
        perms.update(got)
    if not all(_is_if_carried_in_one_order(op_of(raw), perms, wanted)
               for func in funcs(module) for raw in walk(func.operation)
               if name_of(op_of(raw)) == "scf.if"):
        return "an scf.if whose arms and result take two orders"
    fixes = []
    for func in funcs(module):
        for raw in walk(func.operation):
            op = op_of(raw)
            if _get_named_attrs(op, perms, wanted) is False:
                return "a named op whose attributes cannot follow its axes"
            if name_of(op) in kSlice and not _is_slice_a_view(op, perms, wanted):
                if not _is_window_static(op):
                    return "a slice that is no view and has a dynamic window"
                fixes.append((op, ("copy", None)))
            if name_of(op) in kReshape:
                got = reshape_plan(op, perms, wanted)
                if got is None:
                    return "a reshape with a tile no layout was assigned to"
                if isinstance(got, str):
                    return got
                fixes.append((op, got))
    return perms, copies, fixes


def _read_plan_physical(module):
    from mlir.ir import RankedTensorType
    perms, relaid = {}, _fold_conversions_of_unlaid_reshapes(module)
    for value in _collect_tensor_values(module):
        ty = RankedTensorType(value.type)
        if ty.encoding is None:
            if ty.rank == 0 or is_reshape_shape(value):
                perms[value] = list(range(ty.rank))
                continue
            return "a tile that reached this pass with no layout: %s" % ty
        bases = get_bases(ty.encoding)
        if bases is None:
            return "a layout that is no linear one: %s" % ty.encoding
        got = physical_perm(bases, list(ty.shape))
        if isinstance(got, str) and got == "lanes over several dims":
            got = physical_perm(lanes_on_one_dim(bases), list(ty.shape))
            relaid.add(value)
        if isinstance(got, str):
            made = name_of(producer(value)) or "a block argument"
            read = sorted({name_of(op_of(u.owner)) for u in value.uses})
            src = producer(value)
            frm = str(src.operands[0].type)[:160] if src is not None and len(src.operands) else ""
            to = [str(op_of(u.owner).results[0].type)[:160] for u in value.uses if len(op_of(u.owner).results)]
            return "%s: %s, made by %s, read by %s; from %s to %s" % (got, ty, made, ", ".join(read), frm, to[:1])
        perms[value] = got
    plan = _finish_plan(module, perms, [], reshape_plan=lambda op, p, w: (
        ("copy", None) if op.operands[0] in relaid or op.results[0] in relaid
        else _get_reshape_plan_physical(op, p, w)))
    if isinstance(plan, str):
        return plan
    perms, copies, fixes = plan
    fixes += [(op_of(raw), ("copy", None)) for func in funcs(module)
              for raw in walk(func.operation) if name_of(op_of(raw)) == "ttg.convert_layout"]
    return perms, copies, fixes


def _fold_conversions_of_unlaid_reshapes(module):
    from mlir.ir import RankedTensorType
    moved = set()
    for func in funcs(module):
        for conv in [op_of(r) for r in walk(func.operation)
                     if name_of(op_of(r)) == "ttg.convert_layout"]:
            x = conv.operands[0]
            src = producer(x)
            if name_of(src) not in ("tensor.expand_shape", "tensor.collapse_shape",
                                    "tensor.reshape") or len(list(x.uses)) != 1:
                continue
            bases = get_bases(RankedTensorType(x.type).encoding)
            if bases is None or physical_perm(bases, list(x.type.shape)) != "lanes over several dims":
                continue
            x.set_type(conv.results[0].type)
            conv.results[0].replace_all_uses_with(x)
            conv.operation.erase()
            moved.add(x)
    return moved


def _rewrite_replica_broadcasts(module):
    from mlir.ir import AffineMap, RankedTensorType
    for func in funcs(module):
        for op in [op_of(r) for r in walk(func.operation)]:
            if name_of(op) == "linalg.broadcast":
                _rewrite_replica_broadcast_op(op)
                continue
            if name_of(op) != "linalg.generic" or len(op.results) != 1:
                continue
            maps, n_in = indexing_maps(op), operand_segments(op)[0]
            out_ty = RankedTensorType(op.results[0].type)
            rank = out_ty.rank
            out_bases = get_bases(out_ty.encoding) if out_ty.encoding is not None else None
            lanes = {d for b in out_bases[1] for d, x in enumerate(b) if x} if out_bases else set()
            if not lanes or maps[-1] != AffineMap.get_identity(rank):
                continue
            changed = False
            for k in range(n_in):
                x = op.operands[k]
                if not _is_tensor(x) or not _is_linear_replica(x.type):
                    continue
                kept = _get_map_dims(maps[k])
                if kept is None:
                    continue
                elt = RankedTensorType(x.type).element_type
                if not lanes <= set(kept):
                    ty = RankedTensorType.get(list(out_ty.shape), elt, out_ty.encoding)
                    memo = {}
                    got = _build_replica_in_shape(x, ty, kept, op, memo)
                    if got is None:
                        # no producer makes its copies (a loop carries it, say): it is spread
                        got = _build_spread_fold(x, ty, kept, op)
                    if got is None:
                        raise DigitRefused("a replica read across the lanes whose producer, %s, "
                                           "cannot make its copies; innermost: %s" % (
                                               name_of(producer(x)), memo.get(_MISSES, ["?"])[0]))
                    maps[k] = AffineMap.get_identity(rank)
                else:
                    from mlir.ir import Attribute
                    proj = lambda b: [0 if d is None else b[d] for d in kept]
                    spread = (list(map(proj, out_bases[0])), list(map(proj, out_bases[1])))
                    ty = RankedTensorType.get(list(RankedTensorType(x.type).shape), elt,
                                              Attribute.parse(spell(spread)))
                    got = _build_replica_in_shape(x, ty, list(range(ty.rank)), op, {})
                    if got is None:
                        raise DigitRefused("a replica read along the lanes whose producer, %s, "
                                           "cannot lay it out so" % name_of(producer(x)))
                op.operands[k] = got
                changed = True
            if changed:
                set_indexing_maps(op, maps)
    _erase_unused(module)


class DigitRefused(NotImplementedError, Refusal):
    """A tile this pass cannot cut into digits, and why."""
    reason = Reason.DIGIT_REFUSED


class _Form:
    """A tile's digits; `lane_bits` how many lane bases its encoding has (None with no encoding),
    so a replica's lead dim takes the lanes of the tile it came from, which its encoding says."""

    def __init__(self, shape, groups, lead, lane_bits):
        self.shape, self.groups, self.lead = list(shape), [list(g) for g in groups], lead
        self.lane_bits = lane_bits

    @property
    def digits(self):
        return ([1] if self.lead else []) + [x for g in self.groups for x in g]

    def is_plain(self):
        return not self.lead and all(len(g) == 1 for g in self.groups)

    def reassociation(self):
        """Each dim's digits, the lead joined to the first dim's (the unit stands before it)."""
        out, at = [], 1 if self.lead else 0
        for g in self.groups:
            out.append(list(range(at, at + len(g))))
            at += len(g)
        if self.lead and out:
            out[0] = [0] + out[0]
        return out

    def dims_of(self, d):
        """The digit dims dim `d` became."""
        return self.reassociation()[d] if not (self.lead and d == 0) else self.reassociation()[0][1:]

    def __eq__(self, other):
        return self.groups == other.groups and self.lead == other.lead


def _get_form(ty, laps=False):
    """The digits `ty` is cut into: none when its layout lays out as it is; with `laps`, a lane axis
    longer than the lanes is cut at the lanes even then, its laps a digit of their own."""
    from mlir.ir import RankedTensorType
    ty = RankedTensorType(ty)
    shape = list(ty.shape)
    bases = get_bases(ty.encoding) if ty.encoding is not None else None
    if bases is None or not shape or (isinstance(physical_perm(bases, shape), list) and not laps):
        return _Form(shape, [[n] for n in shape], False, None if bases is None else len(bases[1]))
    bounds = digit_bounds(bases, shape)
    if bounds is None:
        raise DigitRefused("a basis that steps more than one bit: %s" % ty)
    groups = []
    for n, cuts in zip(shape, bounds):
        if cuts and n & (n - 1):
            raise DigitRefused("a dim no power of two that the layout cuts: %s" % ty)
        width = max(n - 1, 0).bit_length()
        edges = [0] + list(cuts) + [width]
        groups.append([1 << (edges[i + 1] - edges[i]) for i in reversed(range(len(edges) - 1))]
                      if width and cuts else [n])
    lead = not any(any(b) for b in bases[1]) and 1 not in shape
    return _Form(shape, groups, lead, len(bases[1]))


def _get_lane_bits(*forms):
    """The lane bases the forms' encodings say, refused by name when two say different ones."""
    said = sorted({f.lane_bits for f in forms if f.lane_bits is not None})
    if len(said) > 1:
        raise DigitRefused("tiles of %s lane bases meet in one op" % said)
    return said[0] if said else None


def _form_type(ty, form):
    from mlir.ir import Attribute, RankedTensorType
    ty = RankedTensorType(ty)
    bases = get_bases(ty.encoding) if ty.encoding is not None else None
    shape = list(ty.shape)
    enc = None
    if bases is None and form.lead and not shape:
        if form.lane_bits is None:
            raise DigitRefused("a rank-0 replica whose lanes no encoding says: %s" % ty)
        bases = ([], [[] for _ in range(form.lane_bits)])
    if bases is not None:
        b = compose_reshape(bases, shape, [x for g in form.groups for x in g]) if shape else bases
        if form.lead:
            b = ([[0] + x for x in b[0]], [[0] + x for x in b[1]])
        enc = Attribute.parse(spell(b))
    return RankedTensorType.get(form.digits, ty.element_type, enc)


def _build_cut(v, form):
    from mlir.dialects import tensor
    if form.is_plain():
        return v
    p = producer(v)
    if name_of(p) == "tensor.collapse_shape" and p.operands[0].type == _form_type(v.type, form):
        return p.operands[0]
    ty = _form_type(v.type, form)
    return tensor.ExpandShapeOp(ty, v, form.reassociation(), [], form.digits).result


def _rewrite_reshape_pairs(module):
    from mlir.ir import InsertionPoint, RankedTensorType
    for func in funcs(module):
        for op in [op_of(r) for r in walk(func.operation) if name_of(op_of(r)) in kReshape]:
            mid = op.operands[0]
            first = producer(mid)
            if name_of(first) not in kReshape or len(list(mid.uses)) != 1:
                continue
            t = RankedTensorType(mid.type)
            b = get_bases(t.encoding) if t.encoding is not None else None
            if b is None or not isinstance(physical_perm(b, list(t.shape)), str):
                continue
            with InsertionPoint(op):
                got = _build_regrouped(first.operands[0], op.results[0].type)
            op.results[0].replace_all_uses_with(got)
            op.operation.erase()
            first.operation.erase()


def _rewrite_into_digits(module):
    from mlir.ir import InsertionPoint, RankedTensorType
    for func in funcs(module):
        ops = [op_of(r) for r in walk(func.operation)
               if not (op_of(r).operation.parent.name or "").startswith("linalg.")]
        for op in ops:
            tiles = [v for v in list(op.operands) + list(op.results)
                     if isinstance(v.type, RankedTensorType)]
            laps = name_of(op) == "linalg.reduce" and _folds_lanes(op)
            if not tiles or all(_get_form(v.type, laps).is_plain() for v in tiles):
                continue
            nm = name_of(op)
            if nm == "scf.yield":
                continue        # its loop's rule cuts what it yields
            rule = _DIGIT_RULES.get(nm)
            if rule is None:
                raise DigitRefused("%s on a tile cut into digits" % nm)
            with InsertionPoint(op):
                got = rule(op)
            for old, new in zip(op.results, got):
                with InsertionPoint(op):
                    back = _build_regrouped(new, old.type) if (
                        isinstance(old.type, RankedTensorType) and new.type != old.type) else new
                old.replace_all_uses_with(back)
            op.operation.erase()
    _erase_unused(module)


def _is_one_reshape(a, b):
    """Is `b` one collapse or one expand of `a`, of the same element, both laid out?"""
    from mlir.ir import RankedTensorType
    a, b = RankedTensorType(a), RankedTensorType(b)
    if a.element_type != b.element_type or a.encoding is None or b.encoding is None:
        return False
    sa, sb = list(a.shape), list(b.shape)
    return sa != sb and _get_collapsed_shape(sa, sb) in (sa, sb)


def _only_units_differ(a, b):
    """Are `a` and `b` the same tile up to unit dims, the same element and layout bases on the rest?"""
    from mlir.ir import RankedTensorType
    a, b = RankedTensorType(a), RankedTensorType(b)
    if a.element_type != b.element_type:
        return False
    keep = lambda t: [d for d in range(t.rank) if t.shape[d] != 1]
    ka, kb = keep(a), keep(b)
    if [a.shape[d] for d in ka] != [b.shape[d] for d in kb]:
        return False
    ba = get_bases(a.encoding) if a.encoding is not None else None
    bb = get_bases(b.encoding) if b.encoding is not None else None
    if ba is None or bb is None:
        return ba is bb
    proj = lambda bases, k: [[[x[d] for d in k] for x in part] for part in bases]
    return proj(ba, ka) == proj(bb, kb)


def _fold_reshape_round_trips(module):
    """A reshape that undoes the one it reads -- the digits regrouped back, then cut again -- is the
    tile it started from, or one reshape from it when the pair only adds or drops unit dims."""
    from mlir.ir import InsertionPoint
    pair = {"tensor.expand_shape": "tensor.collapse_shape",
            "tensor.collapse_shape": "tensor.expand_shape"}
    for func in funcs(module):
        for op in [op_of(r) for r in walk(func.operation)]:
            inner = producer(op.operands[0]) if name_of(op) in pair else None
            if inner is None or name_of(inner) != pair[name_of(op)]:
                continue
            if inner.operands[0].type == op.results[0].type:
                op.results[0].replace_all_uses_with(inner.operands[0])
            elif _is_one_reshape(inner.operands[0].type, op.results[0].type):
                # the pair is one regrouping of where it started: one reshape from there
                with InsertionPoint(op):
                    op.results[0].replace_all_uses_with(
                        _build_regrouped(inner.operands[0], op.results[0].type))
            elif _only_units_differ(inner.operands[0].type, op.results[0].type):
                # the pair adds or drops unit dims only: one reshape from where it started
                with InsertionPoint(op):
                    op.results[0].replace_all_uses_with(
                        _build_regrouped(inner.operands[0], op.results[0].type))
    _erase_unused(module)


def _digit_index(new_dims, sizes):
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerAttr, Operation
    idx = IndexType.get()
    total = None
    for k, d in enumerate(new_dims):
        i = Operation.create("linalg.index", results=[idx],
                             attributes={"dim": IntegerAttr.get(IntegerType_i64(), d)}).results[0]
        scale = 1
        for x in sizes[k + 1:]:
            scale *= x
        if scale != 1:
            i = arith.MulIOp(i, arith.ConstantOp(idx, IntegerAttr.get(idx, scale)).result).result
        total = i if total is None else arith.AddIOp(total, i).result
    return total


def IntegerType_i64():
    from mlir.ir import IntegerType
    return IntegerType.get_signless(64)


def _clone_body_into_digits(src_op, dst_op, form):
    from mlir.ir import InsertionPoint, IntegerAttr, Operation
    body = src_op.regions[0].blocks[0]
    blk = dst_op.regions[0].blocks.append(*[a.type for a in body.arguments])
    env = dict(zip(body.arguments, blk.arguments))
    with InsertionPoint(blk):
        for old in body.operations:
            old = old.operation
            if old.name == "linalg.index":
                d = IntegerAttr(attrs_of(old)["dim"]).value
                env[old.results[0]] = _digit_index(form.dims_of(d), form.groups[d])
                continue
            new = Operation.create(old.name, results=[r.type for r in old.results],
                                   operands=[env.get(x, x) for x in old.operands],
                                   attributes=attrs_of(old))
            env.update(zip(old.results, new.results))


def _cut_generic(op):
    from mlir.ir import (
        AffineConstantExpr, AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Operation, RankedTensorType)
    maps, n_in = indexing_maps(op), operand_segments(op)[0]
    form = _get_form(op.results[0].type)
    rank = len(form.digits)
    if any(m != AffineMap.get_identity(m.n_dims) for m in maps[n_in:]) or any(
            _get_form(r.type) != form for r in op.results):
        raise DigitRefused("a generic whose outputs are not one tile of digits")
    iters = iterator_types(op)
    new_iters = ([parallel_iterator()] if form.lead else []) + [
        iters[i] for i in range(len(form.groups)) for _ in form.groups[i]]
    operands, new_maps = [], []
    for x, m in zip(op.operands, maps):
        if not isinstance(x.type, RankedTensorType):
            operands.append(x)
            new_maps.append(AffineMap.get(rank, 0, []))
            continue
        dims = _get_map_dims(m)
        if dims is None:
            raise DigitRefused("a generic map that is no projection")
        shape = list(RankedTensorType(x.type).shape)
        groups = [[1] if d is None else form.groups[d] for d in dims]
        if [__import__("math").prod(g) for g in groups] != shape:
            raise DigitRefused("an operand whose dims are not its op's")
        xf = _Form(shape, groups, form.lead, form.lane_bits)
        operands.append(_build_cut(x, xf))
        exprs = [AffineDimExpr.get(0)] if form.lead else []
        for d in dims:
            exprs += ([AffineConstantExpr.get(0)] if d is None
                      else [AffineDimExpr.get(k) for k in form.dims_of(d)])
        new_maps.append(AffineMap.get(rank, 0, exprs))
    attrs = attrs_of(op)
    attrs["indexing_maps"] = ArrayAttr.get([AffineMapAttr.get(m) for m in new_maps])
    attrs["iterator_types"] = ArrayAttr.get(new_iters)
    g = Operation.create("linalg.generic", results=[_form_type(r.type, form) for r in op.results],
                         operands=operands, attributes=attrs, regions=1)
    _clone_body_into_digits(op, g, form)
    return list(g.results)


def _cut_reduce(op):
    from mlir.ir import DenseI64ArrayAttr, Operation
    n = len(op.operands) // 2
    # a fold over a lane axis longer than the lanes reduces its laps in each lane first
    form = _get_form(op.operands[0].type, laps=_folds_lanes(op))
    # A reduce that folds the lanes away leaves a replica, which stands in one bank on a unit dim
    # before its own: the input takes that unit dim too, so the reduce keeps its dims.
    init_forms = [_get_form(i.type) for i in list(op.operands)[n:]]
    form = _Form(form.shape, form.groups, form.lead or any(f.lead for f in init_forms),
                 _get_lane_bits(form, *init_forms))
    dims = sorted(int_array(op.attributes["dimensions"]))
    kept = [d for d in range(len(form.groups)) if d not in dims]
    out_form = _Form([form.shape[d] for d in kept], [form.groups[d] for d in kept], form.lead,
                     form.lane_bits)
    xs = [_build_cut(x, _Form(form.shape, form.groups, form.lead, form.lane_bits))
          for x in list(op.operands)[:n]]
    inits = [_build_cut(i, out_form) for i in list(op.operands)[n:]]
    attrs = attrs_of(op)
    digits = sorted(k for d in dims for k in form.dims_of(d))
    xs, digits = _build_in_lane_first(op, xs, digits)
    attrs["dimensions"] = DenseI64ArrayAttr.get(digits)
    r = Operation.create("linalg.reduce", results=[i.type for i in inits], operands=xs + inits,
                         attributes=attrs, regions=1)
    _clone_body(op, r, list(range(len(form.digits))))
    return list(r.results)


# The identity of each combiner: the value a fold of none of its elements is.
_IDENTITY = {"arith.maximumf": float("-inf"), "arith.maxnumf": float("-inf"), "arith.addf": 0.0,
             "arith.minimumf": float("inf"), "arith.minnumf": float("inf")}


def _build_in_lane_first(op, xs, digits):
    """A fold over the lanes that also reduces digits each lane holds reduces those first, in each
    lane, into a tile that keeps the lanes: what folds across them is then one element a lane per
    kept position. (xs, digits) for the reduce that is left."""
    from mlir.dialects import arith, linalg, tensor
    from mlir.ir import Attribute, DenseI64ArrayAttr, FloatAttr, Operation, RankedTensorType
    if len(xs) != 1:
        return xs, digits
    xt = RankedTensorType(xs[0].type)
    bases = get_bases(xt.encoding) if xt.encoding is not None else None
    if bases is None:
        return xs, digits
    lanes = {d for b in bases[1] for d, x in enumerate(b) if x}
    inner = [d for d in digits if d not in lanes]
    comb = [o.operation.name for o in op.regions[0].blocks[0].operations][0]
    if not (lanes & set(digits)) or not inner or comb not in _IDENTITY:
        return xs, digits
    x, rest = xs[0], list(digits)
    # one digit a reduce, the last first, as a lane's walk reduces one axis at a time
    for d in sorted(inner, reverse=True):
        xt = RankedTensorType(x.type)
        regs, lns = drop_dims(get_bases(xt.encoding), {d})
        shape = [n for k, n in enumerate(xt.shape) if k != d]
        enc = Attribute.parse(spell(([b for b in regs if any(b)], lns)))
        empty = tensor.EmptyOp(shape, xt.element_type, encoding=enc).result
        ident = arith.ConstantOp(xt.element_type,
                                 FloatAttr.get(xt.element_type, _IDENTITY[comb])).result
        attrs = attrs_of(op)
        attrs["dimensions"] = DenseI64ArrayAttr.get([d])
        step = Operation.create("linalg.reduce", results=[empty.type],
                                operands=[x, linalg.fill(ident, outs=[empty])],
                                attributes=attrs, regions=1)
        _clone_body(op, step, list(range(xt.rank)))
        x = step.results[0]
        rest = [k - (k > d) for k in rest if k != d]
    return [x], rest


def _cut_transfer(op):
    """`op` onto its tile of digits; a constant bound no box on a cut dim's digits splits it into pieces
    (`_digit_pieces`), a load's fill pieces chained after; a gather whose other dims are all 1 has an index
    per element, so a cut gathered dim reads its index buffer per element."""
    from mlir.ir import ArrayAttr, DenseI32ArrayAttr, IntegerAttr, IntegerType, Operation
    tile = op.operands[2]
    form = _get_form(op.results[0].type if op.results else tile.type)
    gather = IntegerAttr(op.attributes["indirect_dim"]).value if "indirect_dim" in op.attributes else None
    elementwise = gather is not None and all(n == 1 for d, n in enumerate(form.shape) if d != gather)
    spread = None
    if gather is not None and len(form.groups[gather]) != 1 and not elementwise:
        spread = _build_index_over_tile(op, tile, gather)
    if spread is not None or (elementwise and len(form.groups[gather]) != 1):
        gather = None
    if "cut" in op.attributes:
        raise DigitRefused("a wrapping or stepping DMA onto a tile of digits")
    old = [IntegerAttr(a).value for a in ArrayAttr(op.attributes["dram_stride"])]
    strides = [0] if form.lead else []
    for st, g in zip(old, form.groups):
        for k in range(len(g)):
            below = 1
            for x in g[k + 1:]:
                below *= x
            strides.append(st * below)
    attrs = attrs_of(op)
    i64 = IntegerType.get_signless(64)
    attrs["dram_stride"] = ArrayAttr.get([IntegerAttr.get(i64, x) for x in strides])
    operands = list(op.operands)
    if "dyn_stride_axes" in attrs:
        axes = [IntegerAttr(a).value for a in ArrayAttr(attrs["dyn_stride_axes"])]
        if any(len(form.groups[a]) != 1 for a in axes):
            raise DigitRefused("a DMA dyn_stride_axes on a dim cut into digits")
        attrs["dyn_stride_axes"] = ArrayAttr.get([IntegerAttr.get(i64, form.dims_of(a)[0])
                                                  for a in axes])
    if gather is not None:
        attrs["indirect_dim"] = IntegerAttr.get(i64, form.dims_of(gather)[0])
    else:
        attrs.pop("indirect_dim", None)
    axes, clamp, pieces = [], [], [(True, {})]
    if "masked_axes" in attrs:
        axes, clamp, unboxed = _get_clamp_bounds_on_digits(op, form)
        if unboxed and (gather is not None or operand_segments(op)[5]):
            raise DigitRefused("an indexed DMA whose bound on a dim cut into digits is no box on them")
        pieces = _get_pieces(unboxed, pytorchsim.is_load(op))
    operands[2] = _build_cut(tile, form)
    if spread is not None:
        operands[5] = spread
    elif operand_segments(op)[5]:
        operands[5] = _build_cut(operands[5], _get_form(operands[5].type))
    seg = operand_segments(op)
    at = sum(seg[:6])
    rank = len(form.digits)
    results = []
    for data, box in pieces:
        p_axes, p_clamp, p_operands = list(axes), list(clamp), list(operands)
        if not data:
            p_axes, p_clamp = [min(box)], [_build_index(0), _build_index(0)]
        p_attrs, p_seg = dict(attrs), list(seg)
        if p_axes:
            p_attrs["masked_axes"] = ArrayAttr.get([IntegerAttr.get(i64, a) for a in p_axes])
        else:
            p_attrs.pop("masked_axes", None)
            p_attrs.pop("masked_fill", None)
            del p_operands[at + seg[6]:at + seg[6] + seg[7]]
            p_seg[7] = 0
        if box:
            p_attrs["piece_box"] = ArrayAttr.get([_dense_i64(box.get(d, ()))
                                                  for d in range(rank)])
            shift = sum(lo * strides[d] for d, (lo, _) in box.items())
            if shift:
                p_operands[1] = _build_index_sum(p_operands[1], shift)
        p_operands[at:at + seg[6]] = p_clamp
        p_seg[6] = len(p_clamp)
        p_attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(p_seg)
        if results:
            p_operands[2] = results[0]
        t = Operation.create("pytorchsim.transfer", results=[operands[2].type] if op.results else [],
                             operands=p_operands, attributes=p_attrs)
        results = list(t.results)
    return results


def _build_index_over_tile(op, tile, gather):
    """The rank-1 index of a gather along cut dim `gather`, broadcast to the data tile and cut like it:
    the DMA then reads one index per element, as for a gather whose other dims are all 1."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import DenseI64ArrayAttr, InsertionPoint, RankedTensorType
    index = op.operands[5]
    ity, dty = RankedTensorType(index.type), RankedTensorType(tile.type)
    if ity.rank != 1 or list(ity.shape) != [dty.shape[gather]]:
        raise DigitRefused("a gathering DMA whose gathered dim is cut into digits and whose index is "
                           "not one entry per position: %s" % ity)
    wide_ty = RankedTensorType.get(list(dty.shape), ity.element_type, dty.encoding)
    init = tensor.EmptyOp(list(dty.shape), ity.element_type, encoding=dty.encoding).result
    added = [d for d in range(dty.rank) if d != gather]
    wide = linalg.BroadcastOp([wide_ty], index, init, DenseI64ArrayAttr.get(added))
    blk = wide.regions[0].blocks.append(ity.element_type, ity.element_type)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return _cut_broadcast(wide.operation)[0]


def _dense_i64(vals):
    from mlir.ir import DenseI64ArrayAttr
    return DenseI64ArrayAttr.get(list(vals))


def _build_index(v):
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerAttr
    idx = IndexType.get()
    return arith.ConstantOp(idx, IntegerAttr.get(idx, v)).result


def _build_index_sum(v, c):
    from mlir.dialects import arith
    return arith.AddIOp(v, _build_index(c)).result


def _get_pieces(unboxed, load):
    """The pieces of a DMA whose bounds on `unboxed` [(dims, digits, lo, hi)] are no box: (moves
    data, {digit dim: (lo, hi)}) over every combination of each group's boxes, a store's fill ones
    dropped; a box whole on a digit leaves it out."""
    import itertools
    per_group = []
    for dims, digits, lo, hi in unboxed:
        per_group.append([(data, {dims[k]: r for k, r in enumerate(ranges) if r != (0, digits[k])})
                          for data, ranges in _digit_pieces(lo, hi, digits)])
    out = []
    for combo in itertools.product(*per_group):
        data = all(d for d, _ in combo)
        box = {k: v for _, b in combo for k, v in b.items()}
        if data or load:
            out.append((data, box))
    return out


def _digit_pieces(lo, hi, digits):
    """[lo, hi) of a dim cut into `digits` (outermost first) as boxes that partition the digits:
    (inside [lo, hi), per-digit (lo, hi)); a run of whole laps of the inner digits is one box, a
    partial lap at either end the boxes of its own inner range, every lap outside a fill box."""
    n = digits[0]
    whole = [(0, x) for x in digits[1:]]
    if lo >= hi:
        return [(False, [(0, n)] + whole)]
    if len(digits) == 1:
        return ([(False, [(0, lo)])] if lo else []) + [(True, [(lo, hi)])] + (
            [(False, [(hi, n)])] if hi < n else [])
    inner = 1
    for x in digits[1:]:
        inner *= x
    q_lo, q_hi = lo // inner, (hi - 1) // inner
    out = [(False, [(0, q_lo)] + whole)] if q_lo else []

    def lap(q, a, b):
        return [(data, [(q, q + 1)] + rest) for data, rest in _digit_pieces(a, b, digits[1:])]

    if q_lo == q_hi:
        out += lap(q_lo, lo - q_lo * inner, hi - q_lo * inner)
    else:
        start, end = q_lo, q_hi + 1
        if lo % inner:
            out += lap(q_lo, lo % inner, inner)
            start += 1
        if hi % inner:
            end -= 1
        if start < end:
            out.append((True, [(start, end)] + whole))
        if hi % inner:
            out += lap(q_hi, 0, hi % inner)
    if q_hi + 1 < n:
        out.append((False, [(q_hi + 1, n)] + whole))
    return out


def _get_clamp_bounds_on_digits(op, form):
    """The DMA's mask on the digits: (masked digit dims, their clamps, [(digit dims, digits, lo, hi)]
    of each cut dim whose constant bound is no box on them). A kept dim keeps its bounds, a cut dim's box
    is `_digit_box`'s, a runtime one the inner run divides its exact (signed) quotient, else refused."""
    from mlir.dialects import arith
    from mlir.ir import ArrayAttr, IndexType, IntegerAttr
    axes = [IntegerAttr(a).value for a in ArrayAttr(op.attributes["masked_axes"])]
    at = sum(operand_segments(op)[:6])
    clamp = list(op.operands)[at:at + 2 * len(axes)]
    idx = IndexType.get()
    out_axes, out, unboxed = [], [], []
    for k, a in enumerate(axes):
        lo, hi = clamp[2 * k], clamp[2 * k + 1]
        dims = form.dims_of(a)
        if len(dims) == 1:
            out_axes.append(dims[0])
            out += [lo, hi]
            continue
        c_lo, c_hi = _const_int(lo), _const_int(hi)
        inner = math.prod(form.groups[a][1:])
        if (c_lo is None or c_hi is None) and _divides(inner, lo) and _divides(inner, hi):
            out_axes.append(dims[0])
            out += [arith.DivSIOp(v, _build_index(inner)).result for v in (lo, hi)]
            continue
        if c_lo is None or c_hi is None:
            raise DigitRefused("a DMA masked_axes on a dim cut into digits %s whose bound is not "
                               "constant" % (form.groups[a],))
        box = _digit_box(c_lo, c_hi, form.groups[a])
        if box is None:
            unboxed.append((dims, form.groups[a], c_lo, c_hi))
            continue
        for d, b_lo, b_hi in box:
            out_axes.append(dims[d])
            out += [arith.ConstantOp(idx, IntegerAttr.get(idx, b_lo)).result,
                    arith.ConstantOp(idx, IntegerAttr.get(idx, b_hi)).result]
    return out_axes, out, unboxed


def _digit_box(lo, hi, digits):
    """[lo, hi) of a dim cut into `digits` (outermost first) as bounds on the digits, [(digit, lo,
    hi)], a digit left out unbounded: bounds the inner run divides bound the outer digit alone, ones
    inside one run bound it to that run and the rest on the inner digits; None when it is no box."""
    if len(digits) == 1:
        return [(0, lo, hi)]
    inner = 1
    for x in digits[1:]:
        inner *= x
    if lo % inner == 0 and hi % inner == 0:
        return [(0, lo // inner, hi // inner)]
    q = lo // inner
    if (hi - 1) // inner != q:
        return None
    rest = _digit_box(lo - q * inner, hi - q * inner, digits[1:])
    return [(0, q, q + 1)] + [(d + 1, b_lo, b_hi) for d, b_lo, b_hi in rest]


_DIVISOR_GCD = ("arith.addi", "arith.subi", "arith.minsi", "arith.maxsi", "arith.minui", "arith.maxui",
                "arith.select")
_DIVISOR_SAME = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui")
#: An exact division by a constant, as PtrAnalysis writes when it cuts a wrap walked in whole laps.
_DIVISOR_QUOTIENT = {"arith.divsi": None, "arith.divui": None, "arith.shrsi": 2, "arith.shrui": 2}


def _divides(n, v):
    """Whether every value `v` takes is a multiple of `n`, from its producers: a constant, a product,
    the sums, differences, min, max and selects of multiples, and an exact division of one; a bound a
    cut dim's inner run divides."""
    return _divisor(v) % n == 0


def _divisor(v, depth=0):
    """A number every value of `v` is a multiple of (0 for a constant 0, 1 when nothing is known)."""
    o = producer(v)
    nm = name_of(o) if o is not None else None
    if nm == "arith.constant":
        c = _const_int(v)
        return abs(c) if c is not None else 1
    if depth > 32:
        return 1
    if nm == "arith.muli":
        return _divisor(o.operands[0], depth + 1) * _divisor(o.operands[1], depth + 1)
    if nm in _DIVISOR_SAME:
        return _divisor(o.operands[0], depth + 1)
    if nm in _DIVISOR_GCD:
        arms = o.operands[1:] if nm == "arith.select" else o.operands
        return math.gcd(*(_divisor(x, depth + 1) for x in arms))
    if nm in _DIVISOR_QUOTIENT:
        base = _DIVISOR_QUOTIENT[nm]
        c = _const_int(o.operands[1])
        if c is None or c <= 0:
            return 1
        c = c if base is None else base ** c
        d = _divisor(o.operands[0], depth + 1)
        return d // c if d % c == 0 else 1
    return 1


def _const_int(v):
    """The integer a constant op makes `v`, or None."""
    from mlir.ir import IntegerAttr
    o = producer(v)
    if name_of(o) != "arith.constant":
        return None
    try:
        return IntegerAttr(o.attributes["value"]).value
    except (TypeError, ValueError):
        return None


def _cut_fill(op):
    from mlir.ir import Operation
    form = _get_form(op.results[0].type)
    out = _build_cut(op.operands[1], form)
    f = Operation.create("linalg.fill", results=[out.type], operands=[op.operands[0], out],
                         attributes=attrs_of(op), regions=1)
    _clone_body(op, f, [])
    return list(f.results)


def _cut_splat(op):
    """A scalar splat onto a tile of digits is a fill of the digits' shape (bufferization has no
    memory space for a splat)."""
    from mlir.dialects import linalg, tensor
    form = _get_form(op.results[0].type)
    ty = _form_type(op.results[0].type, form)
    empty = tensor.EmptyOp(list(ty.shape), ty.element_type, encoding=ty.encoding).result
    return [linalg.fill(op.operands[0], outs=[empty])]


def _cut_fresh(op):
    from mlir.ir import Operation
    if len(op.operands):
        raise DigitRefused("%s with operands on a tile cut into digits" % name_of(op))
    form = _get_form(op.results[0].type)
    return list(Operation.create(name_of(op), results=[_form_type(op.results[0].type, form)],
                                 attributes=attrs_of(op)).results)


def _cut_reshape(op):
    src_form, dst_form = _get_form(op.operands[0].type), _get_form(op.results[0].type)
    src = _build_cut(op.operands[0], src_form)
    return [_build_regrouped(src, _form_type(op.results[0].type, dst_form))]


def _cut_transpose(op):
    from mlir.ir import DenseI64ArrayAttr, Operation
    form = _get_form(op.operands[0].type)
    perm = list(int_array(op.attributes["permutation"]))
    out_form = _Form([form.shape[p] for p in perm], [form.groups[p] for p in perm], form.lead,
                     form.lane_bits)
    src = _build_cut(op.operands[0], form)
    init = _build_cut(op.operands[1], out_form)
    new = ([0] if form.lead else []) + [k for p in perm for k in form.dims_of(p)]
    attrs = attrs_of(op)
    attrs["permutation"] = DenseI64ArrayAttr.get(new)
    t = Operation.create("linalg.transpose", results=[init.type], operands=[src, init],
                         attributes=attrs, regions=1)
    _clone_body(op, t, [])
    return list(t.results)


def _cut_convert(op):
    from mlir.ir import Operation
    a, b = _get_form(op.operands[0].type), _get_form(op.results[0].type)
    both = _get_common_form(a, b)
    if not (_lays_out(op.operands[0].type, both) and _lays_out(op.results[0].type, both)):
        # a side that lays out whole may not once the other's cuts split one of its runs (lanes
        # 0..6 of a dim whose bit 7 is a register): cut at its own runs too
        a, b = _get_form(op.operands[0].type, True), _get_form(op.results[0].type, True)
        both = _get_common_form(a, b)
    src = _build_cut(op.operands[0], a)
    if both != a:
        src = _build_regrouped(src, _form_type(op.operands[0].type, both))
    moved = Operation.create("ttg.convert_layout", results=[_form_type(op.results[0].type, both)],
                             operands=[src]).results[0]
    if both != b:
        moved = _build_regrouped(moved, _form_type(op.results[0].type, b))
    return [moved]


def _lays_out(ty, form):
    """Does `ty` cut into `form` lay out as its digits are, no dim split between lanes and registers?"""
    from mlir.ir import RankedTensorType
    t = RankedTensorType(_form_type(ty, form))
    bases = get_bases(t.encoding) if t.encoding is not None else None
    return bases is None or isinstance(physical_perm(bases, list(t.shape)), list)


def _get_common_form(a, b):
    groups = []
    for ga, gb in zip(a.groups, b.groups):
        def cuts(g):
            out, at = set(), 0
            for x in reversed(g):
                at += x.bit_length() - 1
                out.add(at)
            return out
        width = sum(x.bit_length() - 1 for x in ga)
        edges = sorted(cuts(ga) | cuts(gb) | {0})
        groups.append([1 << (edges[i + 1] - edges[i]) for i in reversed(range(len(edges) - 1))]
                      if width else list(ga))
    return _Form(a.shape, groups, a.lead or b.lead, _get_lane_bits(a, b))


def _build_regrouped(v, ty):
    from mlir.dialects import arith, tensor
    from mlir.ir import Attribute, DenseElementsAttr, IntegerType, RankedTensorType
    import numpy as np
    a, b = list(RankedTensorType(v.type).shape), list(RankedTensorType(ty).shape)
    if a == b and v.type == ty:
        return v
    mid = _get_collapsed_shape(a, b)
    sb = get_bases(RankedTensorType(v.type).encoding)
    mid_bases = compose_reshape(sb, a, mid) if sb is not None and mid else None
    whole = (mid not in (a, b) and (mid_bases is None or isinstance(
        physical_perm(mid_bases, mid), str)))
    if whole:
        i64 = IntegerType.get_signless(64)
        shape = arith.ConstantOp(RankedTensorType.get([len(b)], i64),
                                 DenseElementsAttr.get(np.array(b, dtype=np.int64),
                                                       type=RankedTensorType.get([len(b)], i64))).result
        return tensor.ReshapeOp(ty, v, shape).result
    got = v
    if mid != a:
        enc = Attribute.parse(spell(mid_bases)) if mid_bases is not None else None
        got = tensor.CollapseShapeOp(RankedTensorType.get(mid, RankedTensorType(ty).element_type, enc),
                                     got, _get_collapse_groups(a, mid)).result
    if mid != b:
        got = tensor.ExpandShapeOp(ty, got, _get_collapse_groups(b, mid), [], b).result
    return got


def _cut_alloc(op):
    from mlir.ir import Operation
    seg = operand_segments(op)
    if seg[0] or seg[2]:
        raise DigitRefused("an alloc with dynamic sizes on a tile cut into digits")
    if not seg[1]:
        return _cut_fresh(op)
    form = _get_form(op.results[0].type)
    src = _build_cut(op.operands[0], form)
    return list(Operation.create("bufferization.alloc_tensor",
                                 results=[_form_type(op.results[0].type, form)], operands=[src],
                                 attributes=attrs_of(op)).results)


def _cut_broadcast(op):
    from mlir.ir import DenseI64ArrayAttr, Operation, RankedTensorType
    form = _get_form(op.results[0].type)
    # a replica spread across the lanes stands on the unit dim it has in one bank: the result
    # takes that unit dim too, so the broadcast keeps its dims
    src_form = _get_form(op.operands[0].type)
    form = _Form(form.shape, form.groups, form.lead or src_form.lead, _get_lane_bits(form, src_form))
    added = sorted(int_array(op.attributes["dimensions"]))
    kept = [d for d in range(len(form.groups)) if d not in added]
    shape = list(RankedTensorType(op.operands[0].type).shape)
    src = _build_cut(op.operands[0], _Form(shape, [form.groups[d] for d in kept], form.lead,
                                           form.lane_bits))
    init = _build_cut(op.operands[1], form)
    attrs = attrs_of(op)
    attrs["dimensions"] = DenseI64ArrayAttr.get(sorted(k for d in added for k in form.dims_of(d)))
    b = Operation.create("linalg.broadcast", results=[init.type], operands=[src, init],
                         attributes=attrs, regions=1)
    _clone_body(op, b, [])
    return list(b.results)


def _get_cut_window(form, offs, sizes, strides):
    o2, s2, t2 = ([0], [1], [1]) if form.lead else ([], [], [])
    for d, g in enumerate(form.groups):
        if len(g) == 1:
            o2.append(offs[d]); s2.append(sizes[d]); t2.append(strides[d])
            continue
        if strides[d] != 1:
            return None
        if offs[d] == 0 and sizes[d] == form.shape[d]:
            o2 += [0] * len(g); s2 += list(g); t2 += [1] * len(g)
        elif offs[d] % g[-1] + sizes[d] <= g[-1]:
            below = g[-1]
            rest = offs[d] // below
            digits = []
            for x in reversed(g[:-1]):
                digits.append(rest % x)
                rest //= x
            o2 += list(reversed(digits)) + [offs[d] % below]
            s2 += [1] * (len(g) - 1) + [sizes[d]]
            t2 += [1] * len(g)
        else:
            return None
    return o2, s2, t2


def _cut_slice(op):
    from mlir.dialects import tensor
    from mlir.ir import RankedTensorType
    nm = name_of(op)
    if any(operand_segments(op)[-3:]):
        raise DigitRefused("a window with dynamic bounds on a tile cut into digits")
    big = op.results[0] if nm == "tensor.insert_slice" else op.operands[0]
    small = op.operands[0] if nm == "tensor.insert_slice" else op.results[0]
    form = _get_form(big.type)
    offs, sizes, strides = (list(int_array(op.attributes[k]))
                            for k in ("static_offsets", "static_sizes", "static_strides"))
    got = _get_cut_window(form, offs, sizes, strides)
    if got is None:
        raise DigitRefused("a window across a dim cut into digits")
    o2, s2, t2 = got
    small_shape = list(RankedTensorType(small.type).shape)
    kept_dims = [d for d in range(len(sizes)) if sizes[d] != 1 or len(small_shape) == len(sizes)]
    groups = []
    for d in kept_dims:
        g = form.groups[d]
        groups.append(list(g) if len(g) > 1 and sizes[d] == form.shape[d] else [sizes[d]])
    small_form = _Form(small_shape, groups, form.lead and len(small_shape) == len(sizes),
                       form.lane_bits)
    small_ty = _form_type(small.type, small_form)
    if nm == "tensor.insert_slice":
        dst = _build_cut(op.operands[1], form)
        src = _build_cut(op.operands[0], small_form)
        return [tensor.InsertSliceOp(src, dst, [], [], [], o2, s2, t2).result]
    src = _build_cut(op.operands[0], form)
    return [tensor.ExtractSliceOp(small_ty, src, [], [], [], o2, s2, t2).result]


def _cut_for(op):
    """A loop that carries a tile cut into digits carries the cut: the inits are cut, the body
    sees each carried tile regrouped back, and what it yields is cut again."""
    from mlir.dialects import scf
    from mlir.ir import InsertionPoint, RankedTensorType
    lb, ub, step = op.operands[0], op.operands[1], op.operands[2]
    inits = list(op.operands)[3:]
    forms = [_get_form(v.type) if isinstance(v.type, RankedTensorType) else None for v in inits]
    new_inits = [v if f is None else _build_cut(v, f) for v, f in zip(inits, forms)]
    loop = scf.ForOp(lb, ub, step, new_inits)
    old = op.regions[0].blocks[0]
    ops = list(old.operations)
    with InsertionPoint(loop.body):
        old.arguments[0].replace_all_uses_with(loop.induction_variable)
        for a, b in zip(list(old.arguments)[1:], loop.inner_iter_args):
            a.replace_all_uses_with(b if a.type == b.type else _build_regrouped(b, a.type))
    for o in ops:
        loop.body.append(o.operation)
    yld = ops[-1].operation
    with InsertionPoint(yld):
        for k, f in enumerate(forms):
            if f is not None:
                yld.operands[k] = _build_cut(yld.operands[k], f)
    return list(loop.results)


_DIGIT_RULES = {
    "linalg.generic": _cut_generic, "linalg.reduce": _cut_reduce,
    "pytorchsim.transfer": _cut_transfer, "linalg.fill": _cut_fill,
    "tensor.empty": _cut_fresh, "tensor.splat": _cut_splat, "bufferization.alloc_tensor": _cut_alloc,
    "linalg.broadcast": _cut_broadcast, "tensor.insert_slice": _cut_slice,
    "tensor.extract_slice": _cut_slice, "tensor.collapse_shape": _cut_reshape,
    "tensor.expand_shape": _cut_reshape, "tensor.reshape": _cut_reshape,
    "linalg.transpose": _cut_transpose,
    "ttg.convert_layout": _cut_convert, "scf.for": _cut_for,
}


def _rewrite_replica_broadcast_op(op):
    from mlir.ir import RankedTensorType
    x, res = op.operands[0], op.results[0]
    out_ty = RankedTensorType(res.type)
    out_bases = get_bases(out_ty.encoding) if out_ty.encoding is not None else None
    if out_bases is None or not _is_linear_replica(x.type):
        return
    lanes = {d for b in out_bases[1] for d, v in enumerate(b) if v}
    added = set(int_array(op.attributes["dimensions"]))
    kept = [d for d in range(out_ty.rank) if d not in added]
    if not lanes or lanes <= set(kept):
        return
    ty = RankedTensorType.get(list(out_ty.shape), RankedTensorType(x.type).element_type,
                              out_ty.encoding)
    got = _build_replica_in_shape(x, ty, kept, op, {})
    if got is None:
        return              # left a broadcast, which the plan carries across the lanes
    res.replace_all_uses_with(got)
    op.operation.erase()


def _build_converted_wide(conv, ty, kept, at):
    from mlir.dialects import linalg, tensor
    from mlir.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, RankedTensorType
    x = conv.operands[0]
    xt = RankedTensorType(x.type)
    real = [d for d in kept if d is not None]
    if real != sorted(real):
        return None
    units = [k for k, d in enumerate(kept) if d is None]
    with InsertionPoint(at):
        if units:
            groups, cur = [], []
            for k in range(xt.rank):
                cur.append(k)
                if kept[k] is not None:
                    groups.append(cur)
                    cur = []
            if cur:
                if not groups:
                    return None
                groups[-1] += cur
            bases = drop_dims(get_bases(xt.encoding), units)
            narrow = RankedTensorType.get([xt.shape[k] for k in range(xt.rank) if k not in units],
                                          xt.element_type, Attribute.parse(spell(bases)))
            x = tensor.CollapseShapeOp(narrow, x, groups).result
        init = tensor.EmptyOp(list(ty.shape), ty.element_type, encoding=ty.encoding).result
        wide = linalg.BroadcastOp([ty], x, init, DenseI64ArrayAttr.get(
            [d for d in range(ty.rank) if d not in real]))
    blk = wide.regions[0].blocks.append(xt.element_type, ty.element_type)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return wide.results[0]


def _build_reduced_wide(red, ty, kept, at, memo):
    from mlir.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, Operation, RankedTensorType
    if len(red.operands) != 2:
        return None
    x, init = red.operands[0], red.operands[1]
    xt = RankedTensorType(x.type)
    dims = sorted(int_array(red.attributes["dimensions"]))
    x_kept_dims = [d for d in range(xt.rank) if d not in dims]
    shape = list(ty.shape)
    wide_shape = shape + [xt.shape[d] for d in dims]
    x_kept = [None] * xt.rank
    for j, d in enumerate(x_kept_dims):
        x_kept[d] = kept[j]
    for j, d in enumerate(dims):
        x_kept[d] = len(shape) + j
    regs, lanes = get_bases(ty.encoding)
    pad = lambda b: list(b) + [0] * len(dims)
    new_regs = [pad(b) for b in regs]
    for j, d in enumerate(dims):
        bit = 1
        while bit < xt.shape[d]:
            new_regs.append([0] * len(shape) + [bit if k == j else 0 for k in range(len(dims))])
            bit *= 2
    wide_ty = RankedTensorType.get(wide_shape, xt.element_type,
                                   Attribute.parse(spell((new_regs, [pad(b) for b in lanes]))))
    wide_x = _build_replica_in_shape(x, wide_ty, x_kept, at, memo)
    wide_init = _build_replica_in_shape(init, RankedTensorType.get(
        shape, RankedTensorType(init.type).element_type, ty.encoding), kept, at, memo)
    if wide_x is None or wide_init is None:
        return None
    attrs = attrs_of(red)
    attrs["dimensions"] = DenseI64ArrayAttr.get(list(range(len(shape), len(wide_shape))))
    with InsertionPoint(at):
        r = Operation.create("linalg.reduce", results=[wide_init.type], operands=[wide_x, wide_init],
                             attributes=attrs, regions=1)
    _clone_body(red, r, list(range(len(wide_shape))))
    return r.results[0]

def _is_linear_replica(ty):
    from mlir.ir import RankedTensorType
    ty = RankedTensorType(ty)
    bases = get_bases(ty.encoding) if ty.encoding is not None else None
    return bases is not None and not any(any(b) for b in bases[1]) and ty.rank > 0


def _get_map_dims(m):
    from mlir.ir import AffineConstantExpr, AffineDimExpr
    out = []
    for e in m.results:
        e = e.maybe_downcast()
        if isinstance(e, AffineDimExpr):
            out.append(e.position)
        elif isinstance(e, AffineConstantExpr) and e.value == 0:
            out.append(None)
        else:
            return None
    return out


_MISSES = "misses"


def _build_replica_in_shape(v, ty, kept, at, memo):
    """`v` copied into `ty`; None when no producer makes the copies. `memo` is one build's: what it
    made, and under _MISSES what it missed, innermost first, for that build's refusal to name."""
    key = (v, tuple(kept))
    if key not in memo:
        memo[key] = _build_replica_by_producer(v, ty, kept, at, memo)
        if memo[key] is None:
            o = producer(v)
            memo.setdefault(_MISSES, []).append(str(o).split("\n")[0][:300] if o is not None
                                                else "a block argument")
    return memo[key]


def _build_replica_by_producer(v, ty, kept, at, memo):
    from mlir.dialects import tensor
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr, InsertionPoint, Operation, RankedTensorType
    o = producer(v)
    shape, enc = list(ty.shape), ty.encoding
    like = lambda x: RankedTensorType.get(shape, RankedTensorType(x.type).element_type, enc)
    nm = name_of(o)
    if nm == "bufferization.alloc_tensor" and operand_segments(o)[1]:
        from mlir.dialects import bufferization
        seg = operand_segments(o)
        if seg[0]:
            return None
        src = _build_replica_in_shape(o.operands[seg[0]], ty, kept, at, memo)
        if src is None:
            return None
        with InsertionPoint(at):
            return bufferization.AllocTensorOp(ty, [], copy=src).result
    if nm in ("tensor.empty", "bufferization.alloc_tensor"):
        with InsertionPoint(at):
            return tensor.EmptyOp(shape, ty.element_type, encoding=enc).result
    if nm == "linalg.fill":
        init = _build_replica_in_shape(o.operands[1], ty, kept, at, memo)
        if init is None:
            return None
        with InsertionPoint(at):
            got = Operation.create("linalg.fill", results=[ty], operands=[o.operands[0], init],
                                   attributes=attrs_of(o), regions=1)
        _clone_body(o, got, kept)
        return got.results[0]
    if nm == "tensor.collapse_shape":
        inner = _get_unit_expand_dims(o, through=o.operands[0])
        if inner is None:
            return _build_replica_through_collapse(o, ty, kept, at, memo)
        return _build_replica_in_shape(
            o.operands[0], ty, [kept[inner.index(d)] if d in inner else None
                                for d in range(len(o.operands[0].type.shape))], at, memo)
    if nm == "tensor.expand_shape":
        wide = _get_unit_expand_dims(o)
        if wide is None:
            return None
        return _build_replica_in_shape(o.operands[0], ty, [kept[d] for d in wide], at, memo)
    if nm == "linalg.transpose":
        perm = int_array(o.attributes["permutation"])
        return _build_replica_in_shape(o.operands[0], ty, [kept[perm.index(j)]
                                                           for j in range(len(perm))], at, memo)
    if nm == "linalg.generic":
        maps = indexing_maps(o)
        if len(o.results) != 1 or maps[-1] != AffineMap.get_identity(maps[-1].n_dims) or any(
                _get_map_dims(m) is None for m in maps) or not all(
                t == parallel_iterator() for t in iterator_types(o)):
            return None
        operands = []
        for x, m in zip(o.operands, maps):
            md = _get_map_dims(m)
            y = _build_replica_in_shape(x, like(x), [None if d is None else kept[d] for d in md],
                                        at, memo) if _is_tensor(x) else x
            if y is None:
                return None
            operands.append(y)
        attrs = attrs_of(o)
        attrs["indexing_maps"] = ArrayAttr.get(
            [AffineMapAttr.get(AffineMap.get_identity(len(shape)))] * len(o.operands))
        attrs["iterator_types"] = ArrayAttr.get([parallel_iterator()] * len(shape))
        with InsertionPoint(at):
            g = Operation.create("linalg.generic", results=[ty], operands=operands,
                                 attributes=attrs, regions=1)
        _clone_body(o, g, kept)
        return g.results[0]
    if nm == "pytorchsim.transfer":
        return _build_replicated_load(o, ty, kept, at, memo)
    if nm == "ttg.convert_layout" and _is_linear_replica(o.operands[0].type):
        return _build_replica_in_shape(o.operands[0], ty, kept, at, memo)
    if nm == "ttg.convert_layout" and len(kept) == len(o.operands[0].type.shape):
        return _build_converted_wide(o, ty, kept, at)
    if nm == "linalg.reduce":
        # a reduce that folds the lanes is no per-lane work: rebuilt in each lane, every lane would
        # redo the whole input; its result is spread from the fold instead
        if _folds_lanes(o):
            return _build_spread_fold(v, ty, kept, at)
        return _build_reduced_wide(o, ty, kept, at, memo)
    return None


def _folds_lanes(red):
    """Does this linalg.reduce fold an axis its input's encoding lays on the machine lanes (a lane
    basis), rather than one only its register bits step?"""
    from mlir.ir import RankedTensorType
    x = RankedTensorType(red.operands[0].type)
    bases = get_bases(x.encoding) if x.encoding is not None else None
    if bases is None:
        return False
    dims = set(int_array(red.attributes["dimensions"]))
    return any(b[d] for b in bases[1] for d in dims)


def _build_spread_fold(x, ty, kept, at):
    """A replica in `ty`'s shape: one linalg.broadcast, which the plan carries as a broadcast across
    the lanes, after a collapse of the unit dims `ty` does not walk (None in `kept`); None when
    `x`'s other dims do not stand in `ty`'s order."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, RankedTensorType
    elt = ty.element_type
    if None in kept:
        xt = RankedTensorType(x.type)
        keep = [i for i, k in enumerate(kept) if k is not None]
        if any(xt.shape[i] != 1 for i, k in enumerate(kept) if k is None):
            return None
        groups, run = [], []
        for i, k in enumerate(kept):
            run.append(i)
            if k is not None:
                groups.append(run)
                run = []
        if run and groups:
            groups[-1] += run
        enc = None
        if keep:
            regs, lanes = get_bases(xt.encoding)
            proj = lambda b: [b[i] for i in keep]
            enc = Attribute.parse(spell((list(map(proj, regs)), list(map(proj, lanes)))))
        with InsertionPoint(at):
            x = tensor.CollapseShapeOp(RankedTensorType.get([xt.shape[i] for i in keep], elt, enc),
                                       x, groups).result
        kept = [kept[i] for i in keep]
    if kept != sorted(kept):
        return None
    with InsertionPoint(at):
        empty = tensor.EmptyOp(list(ty.shape), elt, encoding=ty.encoding).result
        wide = linalg.BroadcastOp([ty], x, empty, DenseI64ArrayAttr.get(
            [d for d in range(len(ty.shape)) if d not in kept]))
    blk = wide.regions[0].blocks.append(elt, elt)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return wide.results[0]


def _build_replica_through_collapse(o, ty, kept, at, memo):
    """A replica of a collapse that merges dims: the source's replica in the wide shape with
    each kept dim split as the collapse splits it, collapsed back."""
    import math
    from mlir.ir import (
        Attribute, ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation, RankedTensorType)
    src = o.operands[0]
    s_shape, shape = list(src.type.shape), list(ty.shape)
    groups = [[IntegerAttr(d).value for d in ArrayAttr(g)] for g in o.attributes["reassociation"]]
    bases = get_bases(ty.encoding)
    if bases is None:
        return None
    split = {}
    for j, g in enumerate(groups):
        if kept[j] is None:
            if any(s_shape[d] != 1 for d in g):
                return None
            continue
        if math.prod(s_shape[d] for d in g) != shape[kept[j]]:
            return None
        split[kept[j]] = g
    wide, where, regroup = [], {}, []
    for e, n in enumerate(shape):
        start = len(wide)
        for d in split.get(e, [None]):
            if d is not None:
                where[d] = len(wide)
            wide.append(n if d is None else s_shape[d])
        regroup.append(list(range(start, len(wide))))
    wide_ty = RankedTensorType.get(wide, ty.element_type,
                                   Attribute.parse(spell(compose_reshape(bases, shape, wide))))
    got = _build_replica_in_shape(src, wide_ty, [where.get(d) for d in range(len(s_shape))],
                                  at, memo)
    if got is None:
        return None
    i64 = IntegerType.get_signless(64)
    attrs = {"reassociation": ArrayAttr.get([ArrayAttr.get([IntegerAttr.get(i64, d) for d in g])
                                             for g in regroup])}
    with InsertionPoint(at):
        return Operation.create("tensor.collapse_shape", results=[ty], operands=[got],
                                attributes=attrs).results[0]


def _build_replicated_load(o, ty, kept, at, memo):
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation
    seg = operand_segments(o)
    if len(o.results) != 1 or any(seg[7:]) or any(
            a in o.attributes for a in ("dyn_stride_axes", "indirect_dim", "subtile_size")):
        return None
    masked = [IntegerAttr(a).value for a in ArrayAttr(o.attributes["masked_axes"])] \
        if "masked_axes" in o.attributes else []
    if any(kept[a] is None for a in masked):
        return None
    cut = [list(int_array(c)) for c in ArrayAttr(o.attributes["cut"])] if "cut" in o.attributes else []
    if any(c and kept[k] is None for k, c in enumerate(cut)):
        return None
    init = _build_replica_in_shape(o.operands[2], ty, kept, at, memo)
    if init is None:
        return None
    i64 = IntegerType.get_signless(64)
    old = [IntegerAttr(a).value for a in ArrayAttr(o.attributes["dram_stride"])]
    strides = [0] * len(ty.shape)
    for k, d in enumerate(kept):
        if d is not None:
            strides[d] = old[k]
    attrs = attrs_of(o)
    attrs["dram_stride"] = ArrayAttr.get([IntegerAttr.get(i64, x) for x in strides])
    if masked:
        attrs["masked_axes"] = ArrayAttr.get([IntegerAttr.get(i64, kept[a]) for a in masked])
    if cut:
        moved = [[] for _ in ty.shape]
        for k, c in enumerate(cut):
            if c:
                moved[kept[k]] = c
        attrs["cut"] = ArrayAttr.get([DenseI64ArrayAttr.get(c) for c in moved])
    operands = list(o.operands)
    operands[2] = init
    if seg[5]:
        from mlir.ir import RankedTensorType
        index = o.operands[sum(seg[:5])]
        elt = RankedTensorType(index.type).element_type
        index = _build_replica_in_shape(
            index, RankedTensorType.get(list(ty.shape), elt, ty.encoding), kept, at, memo)
        if index is None:
            return None
        operands[sum(seg[:5])] = index
    with InsertionPoint(at):
        return Operation.create("pytorchsim.transfer", results=[ty], operands=operands,
                                attributes=attrs).results[0]


def _clone_body(src_op, dst_op, kept):
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr, Operation
    body = src_op.regions[0].blocks[0]
    blk = dst_op.regions[0].blocks.append(*[a.type for a in body.arguments])
    env = dict(zip(body.arguments, blk.arguments))
    with InsertionPoint(blk):
        for old in body.operations:
            old = old.operation
            attrs = attrs_of(old)
            if old.name == "linalg.index":
                d = kept[IntegerAttr(attrs["dim"]).value]
                if d is None:
                    new = Operation.create("arith.constant", results=[IndexType.get()],
                                           attributes={"value": IntegerAttr.get(IndexType.get(), 0)})
                    env.update(zip(old.results, new.results))
                    continue
                attrs["dim"] = IntegerAttr.get(IntegerAttr(attrs["dim"]).type, d)
            new = Operation.create(old.name, results=[r.type for r in old.results],
                                   operands=[env.get(x, x) for x in old.operands], attributes=attrs)
            env.update(zip(old.results, new.results))


kPure = ("tensor.empty", "bufferization.alloc_tensor", "linalg.fill", "linalg.generic",
         "tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape", "tensor.cast",
         "arith.constant", "ttg.convert_layout", "linalg.broadcast", "linalg.transpose",
         "linalg.reduce")


def _erase_unused(module):
    while True:
        dead = [op_of(r) for func in funcs(module) for r in walk(func.operation)
                if op_of(r).results and not any(list(x.uses) for x in op_of(r).results)
                and (name_of(op_of(r)) in kPure or (name_of(op_of(r)) == "pytorchsim.transfer"
                     and len(op_of(r).results) == 1))]
        if not dead:
            return
        for op in reversed(dead):
            op.operation.erase()


def _get_reshape_plan_physical(op, perms, wanted):
    from mlir.ir import RankedTensorType
    src, res = op.operands[0], op.results[0]
    ps, pr = _get_effective(op, 0, perms, wanted), perms.get(res)
    if ps is None or pr is None:
        return None
    s_ty, d_ty = RankedTensorType(src.type), RankedTensorType(res.type)
    if (s_ty.rank == 0 or d_ty.rank == 0) and all(x == 1 for x in list(s_ty.shape) + list(d_ty.shape)):
        return None, None
    have, want = get_bases(s_ty.encoding), get_bases(d_ty.encoding)
    if have is None or want is None:
        return "a reshape with an end that is no linear layout"
    if compose_reshape(have, list(s_ty.shape), list(d_ty.shape)) != want:
        return "a reshape whose result is not laid out as its source composed through it: %s" % (
            str(op).split("\n")[0][:600])
    return None, None


def _get_unit_expand_dims(op, through=None):
    from mlir.ir import ArrayAttr, IntegerAttr
    shape = list((op.results[0] if through is None else through).type.shape)
    kept = []
    for group in op.attributes["reassociation"]:
        dims = [IntegerAttr(d).value for d in ArrayAttr(group)]
        big = [d for d in dims if shape[d] != 1]
        if len(big) > 1:
            return None
        kept.append(big[0] if big else dims[-1])
    return kept


def _collect_tensor_values(module):
    from mlir.ir import RankedTensorType
    out = []
    for func in funcs(module):
        for raw in walk(func.operation):
            op = op_of(raw)
            for r in op.results:
                if isinstance(r.type, RankedTensorType):
                    out.append(r)
            for region in op.regions:
                for block in region.blocks:
                    for a in block.arguments:
                        if isinstance(a.type, RankedTensorType):
                            out.append(a)
    return out


def _is_carried_in_one_order(op, perms, wanted):
    body = op.regions[0].blocks[0]
    yielded = op_of(list(body.operations)[-1])
    for j, res in enumerate(op.results):
        if not _is_tensor(res):
            continue
        orders = [_get_effective(op, FOR_INITS + j, perms, wanted),
                  perms.get(body.arguments[FOR_ARGS + j]),
                  _get_effective(yielded, j, perms, wanted), perms.get(res)]
        if any(o is None or o != orders[0] for o in orders):
            return False
    return True


def _get_while_carried_orders(op, perms, wanted):
    before, after = op.regions[0].blocks[0], op.regions[1].blocks[0]
    yielded = op_of(list(after.operations)[-1])
    got = {}
    for j, init in enumerate(op.operands):
        if not _is_tensor(init):
            continue
        order = _get_effective(op, j, perms, wanted)
        if order is None or _get_effective(yielded, j, perms, wanted) != order:
            return None
        got[before.arguments[j]] = order
    for k, fwd in enumerate(get_condition_forwarded(op)):
        if not _is_tensor(fwd):
            continue
        order = got[fwd] if fwd in got else perms.get(fwd)
        if order is None or perms.get(op.results[k], order) != order:
            return None
        got[after.arguments[k]] = order
        got[op.results[k]] = order
    return got


def _is_if_carried_in_one_order(op, perms, wanted):
    arms = [op_of(list(r.blocks[0].operations)[-1]) for r in op.regions
            if r.blocks and len(r.blocks[0].operations)]
    for j, res in enumerate(op.results):
        if not _is_tensor(res):
            continue
        orders = [_get_effective(y, j, perms, wanted) for y in arms]
        orders.append(perms.get(res))
        if any(o is None or o != orders[0] for o in orders):
            return False
    return True


def _is_slice_a_view(op, perms, wanted):
    extracting = name_of(op) == "tensor.extract_slice"
    big, small = _get_slice_ends(op)
    pb = _get_effective(op, 0, perms, wanted) if extracting else perms.get(big)
    ps = perms.get(small) if extracting else _get_effective(op, 0, perms, wanted)
    offs, sizes, strides = (list(int_array(op.attributes[n])) for n in (
        "static_offsets", "static_sizes", "static_strides"))
    kept = get_kept_axes(sizes, list(small.type.shape))
    if pb is None or ps is None or kept is None:
        return False
    shape = list(big.type.shape)
    lane = pb[0] if pb else None
    if lane is not None and shape[lane] != 1 and (
            offs[lane] != 0 or sizes[lane] != shape[lane] or strides[lane] != 1):
        return False
    return [kept.index(a) for a in pb if a in kept] == ps


def _is_window_static(op):
    from mlir.ir import ShapedType
    return all(v != ShapedType.get_dynamic_size() for n in (
        "static_offsets", "static_sizes", "static_strides") for v in int_array(op.attributes[n]))


def _apply_plan(module, plan):
    perms, copies, fixes = plan
    shapes = [op.operands[1] for op, _ in fixes if name_of(op) == "tensor.reshape"]
    _rewrite_copies(module, perms, copies, fixes)
    named = _find_named_attrs(module, perms)
    _rewrite_types(module, perms, named)
    _rewrite_reshapes(perms, fixes, shapes)
    _rewrite_axes(module, perms, named)


def _rewrite_copies(module, perms, copies, fixes):
    for op, slot, want in copies:
        _rewrite_operand_order(op_of(op), slot, perms, want)
    for op, (side, order) in fixes:
        if side == "copy":
            _rewrite_as_copy(op, perms)
    held = [op_of(raw) for func in funcs(module) for raw in walk(func.operation)
            if _get_copied(op_of(raw)) is not None]
    for op in held:
        _rewrite_copied(op, perms)
    for func in funcs(module):
        for raw in walk(func.operation):
            if len(op_of(raw).results):
                _rewrite_destination(op_of(raw), perms)


def _rewrite_operand_order(op, slot, perms, want):
    from mlir.dialects import linalg, tensor
    from mlir.ir import InsertionPoint
    src = op.operands[slot]
    have = perms[src]
    if have == want:
        return
    with InsertionPoint(op):
        init = tensor.EmptyOp(list(src.type.shape), src.type.element_type)
        moved = linalg.transpose(src, outs=[init.result],
                                 permutation=list(range(len(have))))
    perms[init.result] = want
    perms[moved.results[0]] = want
    op.operands[slot] = moved.results[0]


def _rewrite_as_copy(op, perms):
    from mlir.dialects import bufferization
    from mlir.ir import InsertionPoint
    src, res = op.operands[0], op.results[0]
    inserting = name_of(op) == "tensor.insert_slice"
    with InsertionPoint(op):
        dst = (op.operands[1] if inserting
               else bufferization.AllocTensorOp(res.type, []).result)
    window = {}
    if name_of(op) in kSlice:
        window = {n: op.attributes[n] for n in (
            "static_offsets", "static_sizes", "static_strides")}
    got = _build_copy_op(op, src, dst, perms[src], perms[res], into_window=inserting,
                         **window)
    perms[got] = perms.pop(res)
    perms.setdefault(dst, perms[got])
    res.replace_all_uses_with(got)
    op.operation.erase()


def _build_copy_op(op, src, dst, src_perm, dst_perm, **window):
    from mlir.ir import InsertionPoint
    with InsertionPoint(op):
        return pytorchsim.ConvertLayoutOp(dst.type, src, dst, src_perm, dst_perm, **window).results[0]


def _rewrite_copied(op, perms):
    from mlir.dialects import bufferization, linalg
    from mlir.ir import InsertionPoint
    src, res = op.operands[0], op.results[0]
    want = perms.get(res)
    if want is None or perms.get(src) == want:
        return
    maker = op_of(src.owner) if hasattr(src, "result_number") else None
    if maker is not None and _has_no_tile_input(maker) and len(maker.results) == 1:
        with InsertionPoint(op):
            again = maker.clone().results[0]
        perms[again] = want
        del perms[res]
        res.replace_all_uses_with(again)
        op.operation.erase()
        return
    with InsertionPoint(op):
        init = bufferization.AllocTensorOp(res.type, [])
        moved = linalg.transpose(src, outs=[init.result],
                                 permutation=list(range(len(want))))
    perms[init.result] = want
    perms[moved.results[0]] = want
    del perms[res]
    res.replace_all_uses_with(moved.results[0])
    op.operation.erase()


def _has_no_tile_input(op):
    from mlir.ir import RankedTensorType
    if name_of(op) == "linalg.fill":
        return True
    if name_of(op) != "linalg.generic":
        return False
    return not any(isinstance(v.type, RankedTensorType)
                   for v in list(op.operands)[:operand_segments(op)[0]])


def _rewrite_destination(op, perms):
    from mlir.ir import InsertionPoint
    for r, res in enumerate(op.results):
        slot = _get_tied_init(op, r)
        want = perms.get(res)
        if slot is None or want is None:
            continue
        init = op.operands[slot]
        if perms.get(init) == want:
            continue
        maker = op_of(init.owner) if hasattr(init, "owner") else None
        if maker is not None and _is_fresh(maker):
            with InsertionPoint(op):
                fresh = maker.clone()
            perms[fresh.results[0]] = want
            op.operands[slot] = fresh.results[0]
        else:
            _rewrite_operand_order(op, slot, perms, want)


def _find_named_attrs(module, perms):
    named = []
    for func in funcs(module):
        for raw in walk(func.operation):
            got = _get_named_attrs(op_of(raw), perms, {})
            if got:
                named.append((op_of(raw), got))
    return named


def _rewrite_types(module, perms, named):
    for func in funcs(module):
        for raw in walk(func.operation):
            if name_of(op_of(raw)) == pytorchsim.TransferOp.OPERATION_NAME:
                _rewrite_transfer(op_of(raw), perms)
    for op, got in named:
        _rewrite_named_attrs(op, got)
    for value, p in perms.items():
        if p and p != list(range(len(p))):
            value.set_type(_get_permuted(value.type, p))
    for func in funcs(module):
        for raw in walk(func.operation):
            if name_of(op_of(raw)) in ("linalg.generic", "pytorchsim.dot", "pytorchsim.dot_scaled"):
                _rewrite_maps(op_of(raw), perms)


def _rewrite_transfer(op, perms):
    from mlir.ir import ShapedType
    tx = op.operation.opview
    tile = op.results[0] if len(op.results) else tx.sram
    p = perms.get(tile)
    if not p:
        return
    pytorchsim.renumber_per_axis(op.operation, [[a] for a in p], list(ShapedType(tile.type).shape))


def _rewrite_named_attrs(op, got):
    from mlir.ir import DenseI64ArrayAttr, IntegerAttr, IntegerType
    for name, vals in got.items():
        op.attributes[name] = (IntegerAttr.get(IntegerType.get_signless(64), vals) if isinstance(vals, int)
                               else DenseI64ArrayAttr.get(list(vals)))


def _get_permuted(ty, perm):
    from mlir.ir import RankedTensorType
    shape = list(ty.shape)
    return RankedTensorType.get([shape[a] for a in perm], ty.element_type)


def _rewrite_maps(op, perms):
    from mlir.ir import AffineMap
    maps = indexing_maps(op)
    if maps is None and name_of(op) == "pytorchsim.dot":
        maps = _get_matmul_maps()
    elif maps is None and name_of(op) == "pytorchsim.dot_scaled":
        maps = _get_dot_scaled_maps()
    out = []
    for k, m in enumerate(maps):
        v = op.operands[k]
        p = perms.get(v) if _is_tensor(v) else None
        if not p or len(p) != len(m.results):
            out.append(m)
            continue
        res = list(m.results)
        out.append(AffineMap.get(m.n_dims, m.n_symbols, [res[a] for a in p]))
    set_indexing_maps(op, out)


def _get_matmul_maps():
    from mlir.ir import AffineDimExpr, AffineMap
    m, n, k = (AffineDimExpr.get(i) for i in range(3))
    return [AffineMap.get(3, 0, [m, k]), AffineMap.get(3, 0, [k, n]),
            AffineMap.get(3, 0, [m, n])]


def _get_dot_scaled_maps():
    from mlir.ir import AffineDimExpr, AffineMap
    m, n, k = (AffineDimExpr.get(i) for i in range(3))
    return [AffineMap.get(3, 0, [m, k]), AffineMap.get(3, 0, [m, k]),
            AffineMap.get(3, 0, [k, n]), AffineMap.get(3, 0, [n, k]),
            AffineMap.get(3, 0, [m, n])]


def _rewrite_reshapes(perms, fixes, shapes):
    for op, (side, _order) in fixes:
        if side == "copy" or name_of(op) not in kReshape:
            continue
        if name_of(op) == "tensor.reshape":
            _rewrite_reshape_shape(op)
        else:
            _rewrite_reassociation(op, perms)
    seen = []
    for v in shapes:
        if any(v == w for w in seen):
            continue
        seen.append(v)
        if not list(v.uses) and name_of(op_of(v.owner)) == "arith.constant":
            op_of(v.owner).erase()


def _rewrite_reshape_shape(op):
    from mlir.dialects import arith
    from mlir.ir import Attribute, InsertionPoint
    dst = list(op.results[0].type.shape)
    ty = op.operands[1].type
    with InsertionPoint(op):
        op.operands[1] = arith.ConstantOp(ty, Attribute.parse(
            "dense<%s> : %s" % (dst, ty))).result


def _rewrite_reassociation(op, perms):
    from mlir.dialects import tensor
    from mlir.ir import InsertionPoint, RankedTensorType
    src, res = op.operands[0], op.results[0]
    s_shape, d_shape = list(src.type.shape), list(res.type.shape)
    mid = _get_collapsed_shape(s_shape, d_shape)
    got = src
    with InsertionPoint(op):
        if mid != s_shape:
            got = tensor.CollapseShapeOp(RankedTensorType.get(mid, res.type.element_type), got,
                                         _get_collapse_groups(s_shape, mid)).result
        if mid != d_shape:
            got = tensor.ExpandShapeOp(res.type, got, _get_collapse_groups(d_shape, mid), [],
                                       d_shape).result
    want = perms.pop(res, None)
    if want is not None and (mid != s_shape or mid != d_shape):
        perms[got] = want
    res.replace_all_uses_with(got)
    op.operation.erase()


def _get_collapsed_shape(a, b):
    if not a or not b:
        return []
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        while x != y and i < len(a) and j < len(b):
            if x < y:
                i += 1
                x *= a[i] if i < len(a) else 1
            else:
                j += 1
                y *= b[j] if j < len(b) else 1
        if x == y:
            out.append(x)
        i, j = i + 1, j + 1
    return out


def _get_collapse_groups(big, small):
    if not big or not small:
        return []
    groups, i = [[] for _ in small], 0
    for j, want in enumerate(small):
        if i == len(big):
            break
        n = big[i]
        while n < want:
            groups[j].append(i)
            i += 1
            n *= big[i]
        if n == want:
            groups[j].append(i)
            i += 1
            if j == len(small) - 1 or small[j + 1] != 1:
                while i < len(big) and big[i] == 1:
                    groups[j].append(i)
                    i += 1
    return groups


def _rewrite_axes(module, perms, named):
    for func in funcs(module):
        for raw in walk(func.operation):
            if name_of(op_of(raw)) in kSlice + kElement:
                _rewrite_window(op_of(raw), perms)
    for op, got in named:
        _absorb_identity_transpose(op, got)
    held = [op_of(raw) for func in funcs(module) for raw in walk(func.operation)
            if name_of(op_of(raw)) in ("linalg.transpose", "linalg.broadcast")]
    for op in held:
        if name_of(op) == "linalg.transpose":
            _rewrite_transpose(op)
        else:
            _rewrite_broadcast_across_lanes(op)


def _rewrite_window(op, perms):
    from mlir.ir import DenseI64ArrayAttr, ShapedType
    nm = name_of(op)
    if nm in kElement:
        tile = op.operands[0] if nm == "tensor.extract" else op.results[0]
        p, base = perms.get(tile), (1 if nm == "tensor.extract" else 2)
        if p:
            old = list(op.operands)[base:]
            for i, a in enumerate(p):
                op.operands[base + i] = old[a]
        return
    p = perms.get(_get_slice_ends(op)[0])
    if not p:
        return
    dyn = ShapedType.get_dynamic_size()
    cursor = 1 if nm == "tensor.extract_slice" else 2
    for name in ("static_offsets", "static_sizes", "static_strides"):
        vals = list(int_array(op.attributes[name]))
        n_dyn = sum(1 for v in vals if v == dyn)
        ops = list(op.operands)[cursor:cursor + n_dyn]
        entries, k = [], 0
        for v in vals:
            if v == dyn:
                entries.append((v, ops[k]))
                k += 1
            else:
                entries.append((v, None))
        entries = [entries[a] for a in p]
        op.attributes[name] = DenseI64ArrayAttr.get([v for v, _o in entries])
        for j, got in enumerate(o for _v, o in entries if o is not None):
            op.operands[cursor + j] = got
        cursor += n_dyn


def _absorb_identity_transpose(op, got):
    perm = got.get("permutation")
    if name_of(op) != "linalg.transpose" or perm != list(range(len(perm))):
        return
    op.results[0].replace_all_uses_with(op.operands[0])
    op.operation.erase()


def _rewrite_transpose(op):
    perm = list(int_array(op.attributes["permutation"]))
    src, init, res = op.operands[0], op.operands[1], op.results[0]
    s_shape, d_shape = list(src.type.shape), list(res.type.shape)
    if perm[0] == 0 or (is_one_bank(s_shape) and is_one_bank(d_shape)):
        got = _build_in_bank_copy(op, perm, src, init)
    else:
        got = _build_copy_op(op, src, init, list(range(len(perm))), perm)
    res.replace_all_uses_with(got)
    op.operation.erase()


def _build_in_bank_copy(op, perm, src, init):
    from mlir.dialects import linalg
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, Operation
    inverse = [0] * len(perm)
    for d, a in enumerate(perm):
        inverse[a] = d
    maps = ArrayAttr.get([
        AffineMapAttr.get(AffineMap.get_permutation(inverse)),
        AffineMapAttr.get(AffineMap.get_identity(len(perm)))])
    with InsertionPoint(op):
        gen = Operation.create(
            "linalg.generic", results=[init.type], operands=[src, init],
            attributes={"indexing_maps": maps,
                        "iterator_types": ArrayAttr.get(
                            [parallel_iterator()] * len(perm)),
                        "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])},
            regions=1)
    blk = gen.regions[0].blocks.append(src.type.element_type,
                                       init.type.element_type)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return gen.results[0]


def _rewrite_broadcast_across_lanes(op):
    added = set(int_array(op.attributes["dimensions"]))
    src, res = op.operands[0], op.results[0]
    d_shape, s_shape = list(res.type.shape), list(src.type.shape)
    if not d_shape or 0 not in added:
        return
    if is_one_bank(d_shape) and is_one_bank(s_shape):
        return
    got = _build_again_in_shape(
        src, res.type, [d for d in range(len(d_shape)) if d not in added], op)
    if got is None and is_one_bank(s_shape):
        got = _build_spread_across_lanes(op, src, op.operands[1], added)
    if got is not None:
        res.replace_all_uses_with(got)
    else:
        _read_through_maps(op, res, _build_gathered_row(op, src, res.type, added))
    op.operation.erase()


def _read_through_maps(op, res, row):
    """Each reader of `res`, a broadcast along the lanes, whose LinalgOp maps read it and still bound
    every loop reads `row`, its UNIFORM row, at axis 0 = 0 (a named op as its generic); a reshape
    keeping axis 0 apart passes `row` on. Any other reader takes `row` copied in every lane."""
    from mlir.dialects import tensor
    from mlir.ir import AffineConstantExpr, AffineMap, InsertionPoint, RankedTensorType
    spread = None
    for use in list(res.uses):
        user, k = op_of(use.owner), use.operand_number
        if _reads_bounded_without_axis_0(user, k):
            if "indexing_maps" not in user.attributes:
                user = _as_generic(user)
            maps = indexing_maps(user)
            m = maps[k]
            maps[k] = AffineMap.get(m.n_dims, m.n_symbols,
                                    [AffineConstantExpr.get(0)] + list(m.results)[1:])
            set_indexing_maps(user, maps)
            user.operation.operands[k] = row
            continue
        if "reassociation" in user.attributes:
            out, narrow = user.results[0], _build_narrow_reshape(user, res, row)
            if narrow is not None:
                _read_through_maps(user, out, narrow)
                if not list(out.uses):
                    user.operation.erase()
                    continue
        if spread is None:
            shape = list(row.type.shape)
            with InsertionPoint(op):
                flat = tensor.CollapseShapeOp(
                    RankedTensorType.get(shape[1:], row.type.element_type), row,
                    [[0, 1]] + [[d] for d in range(2, len(shape))] if len(shape) > 1 else []).result
                init = tensor.EmptyOp(list(res.type.shape), res.type.element_type).result
            spread = _build_copy_op(op, flat, init, list(range(len(shape) - 1)),
                                    list(range(len(shape))), added_dims=[0])
        user.operation.operands[k] = spread


def _reads_bounded_without_axis_0(op, k):
    """Whether `op` reads operand `k` through a LinalgOp map, and its other maps alone bound every
    loop that map's axis 0 runs over, so that axis may read 0."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMapAttr, ArrayAttr
    got = linalg.get_indexing_maps(op)
    if got is None or k >= len(op.operands) - len(op.results):
        return False
    maps = [AffineMapAttr(m).value for m in ArrayAttr(got)]
    seen = {AffineDimExpr(e).position for j, m in enumerate(maps)
            for e in (list(m.results)[1:] if j == k else m.results) if isinstance(e, AffineDimExpr)}
    return seen == set(range(maps[k].n_dims))


def _as_generic(op):
    """`op`, a named linalg op on tensors, replaced by the linalg.generic of its LinalgOp maps and its
    body; a dim no output map reads is a reduction."""
    from mlir.dialects import linalg
    from mlir.ir import (
        AffineDimExpr, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint, Operation)
    maps = list(ArrayAttr(linalg.get_indexing_maps(op)))
    n_out = len(op.results)
    n_in = len(op.operands) - n_out
    kept = {AffineDimExpr(e).position for m in maps[n_in:] for e in AffineMapAttr(m).value.results
            if isinstance(e, AffineDimExpr)}
    n_dims = AffineMapAttr(maps[0]).value.n_dims
    iters = [Attribute.parse(f"#linalg.iterator_type<{'parallel' if d in kept else 'reduction'}>")
             for d in range(n_dims)]
    with InsertionPoint(op):
        g = Operation.create("linalg.generic", results=[r.type for r in op.results],
                             operands=list(op.operands),
                             attributes={"indexing_maps": ArrayAttr.get(maps),
                                         "iterator_types": ArrayAttr.get(iters),
                                         "operandSegmentSizes": DenseI32ArrayAttr.get([n_in, n_out])},
                             regions=1)
    _clone_body(op, g, list(range(n_dims)))
    for old, new in zip(op.results, g.results):
        old.replace_all_uses_with(new)
    op.operation.erase()
    return g


def _build_narrow_reshape(user, res, row):
    """`user`, a reshape of `res` read off its `reassociation`, rebuilt on `row` when axis 0's group on
    its wider side holds only unit dims besides axis 0; else None."""
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr, InsertionPoint, Operation, RankedTensorType
    out = user.results[0]
    groups = [list(int_array(g)) for g in ArrayAttr(user.attributes["reassociation"])]
    wide = list(res.type.shape) if len(res.type.shape) > len(out.type.shape) else list(out.type.shape)
    if (len(user.operands) != 1 or not groups or groups[0][0] != 0
            or any(wide[d] != 1 for d in groups[0][1:])):
        return None
    shape = [1] + list(out.type.shape)[1:]
    attrs = attrs_of(user)
    if "static_output_shape" in attrs:
        attrs["static_output_shape"] = DenseI64ArrayAttr.get(shape)
    with InsertionPoint(user):
        return Operation.create(user.name, results=[RankedTensorType.get(shape, out.type.element_type)],
                                operands=[row], attributes=attrs).results[0]


def _build_again_in_shape(v, ty, kept, at):
    from mlir.dialects import linalg, tensor
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, IntegerAttr, Operation,
        RankedTensorType)
    o = producer(v)
    shape = list(ty.shape)
    if name_of(o) == "tensor.collapse_shape":
        inner = _get_unit_expand_dims(o, through=o.operands[0])
        if inner is None:
            return None
        return _build_again_in_shape(
            o.operands[0], ty, [kept[inner.index(d)] if d in inner else None
                                for d in range(len(o.operands[0].type.shape))], at)
    if name_of(o) == "linalg.fill":
        with InsertionPoint(at):
            init = tensor.EmptyOp(shape, ty.element_type).result
            return linalg.fill(o.operands[0], outs=[init])
    if name_of(o) != "linalg.generic" or len(o.results) != 1 or not _is_cheap(o):
        return None
    rank, n_in = len(v.type.shape), operand_segments(o)[0]
    if (any(m != AffineMap.get_identity(rank) for m in indexing_maps(o))
            or any(t != parallel_iterator() for t in iterator_types(o))):
        return None
    ins = []
    for x in list(o.operands)[:n_in]:
        got = None if not _is_tensor(x) else _build_again_in_shape(
            x, RankedTensorType.get(shape, x.type.element_type), kept, at)
        if got is None:
            return None
        ins.append(got)
    with InsertionPoint(at):
        init = tensor.EmptyOp(shape, ty.element_type).result
        gen = Operation.create(
            "linalg.generic", results=[init.type], operands=ins + [init],
            attributes={
                "indexing_maps": ArrayAttr.get(
                    [AffineMapAttr.get(AffineMap.get_identity(len(shape)))]
                    * (n_in + 1)),
                "iterator_types": ArrayAttr.get(
                    [parallel_iterator()] * len(shape)),
                "operandSegmentSizes": DenseI32ArrayAttr.get([n_in, 1])},
            regions=1)
    body = o.regions[0].blocks[0]
    blk = gen.regions[0].blocks.append(*[a.type for a in body.arguments])
    env = dict(zip(body.arguments, blk.arguments))
    with InsertionPoint(blk):
        for old in body.operations:
            old = old.operation
            attrs = attrs_of(old)
            if old.name == "linalg.index":
                dim = IntegerAttr(attrs["dim"])
                if kept[dim.value] is None:
                    attrs = {"value": IntegerAttr.get(old.results[0].type, 0)}
                    new = Operation.create("arith.constant",
                                           results=[old.results[0].type], attributes=attrs)
                    env.update(zip(old.results, new.results))
                    continue
                attrs["dim"] = IntegerAttr.get(dim.type, kept[dim.value])
            new = Operation.create(
                old.name, results=[r.type for r in old.results],
                operands=[env.get(x, x) for x in old.operands],
                attributes=attrs)
            env.update(zip(old.results, new.results))
    return gen.results[0]


def _is_cheap(op):
    """A body of arith, math and its own indices: rebuilt per lane, it reads nothing across lanes."""
    for o in op.regions[0].blocks[0].operations:
        nm = o.operation.name
        if not (nm.startswith(("arith.", "math."))
                or nm in ("linalg.index", "linalg.yield")):
            return False
    return True


def _build_spread_across_lanes(op, src, init, added):
    """`src`, in one bank already, copied into every lane (an in-bank copy, the tpu target's lower_in_bank),
    then broadcast over the other added dims."""
    from mlir.dialects import tensor
    from mlir.ir import InsertionPoint
    s_shape, elt = list(src.type.shape), init.type.element_type
    lane = init
    if added != {0}:
        with InsertionPoint(op):
            lane = tensor.EmptyOp([init.type.shape[0]] + s_shape, elt).result
    got = _build_copy_op(op, src, lane, list(range(len(s_shape))),
                         list(range(len(s_shape) + 1)), added_dims=[0])
    if added == {0}:
        return got
    return _build_broadcast_in_bank(op, got, init, added)


def _build_gathered_row(op, src, ty, added):
    """`src`, spread over the lanes, gathered into ONE row, [1] + its shape, which every lane holds
    (UNIFORM), then broadcast in that bank over the other added dims."""
    from mlir.dialects import tensor
    from mlir.ir import InsertionPoint
    s_shape, elt = list(src.type.shape), ty.element_type
    with InsertionPoint(op):
        row = tensor.EmptyOp([1] + s_shape, elt).result
    got = _build_copy_op(op, src, row, list(range(len(s_shape))),
                         list(range(len(s_shape) + 1)), added_dims=[0])
    if added == {0}:
        return got
    with InsertionPoint(op):
        init = tensor.EmptyOp([1] + list(ty.shape)[1:], elt).result
    return _build_broadcast_in_bank(op, got, init, added)


def _build_broadcast_in_bank(op, got, init, added):
    from mlir.dialects import linalg
    from mlir.ir import DenseI64ArrayAttr, InsertionPoint
    elt = init.type.element_type
    with InsertionPoint(op):
        wide = linalg.BroadcastOp([init.type], got, init,
                                  DenseI64ArrayAttr.get(sorted(added - {0})))
    blk = wide.regions[0].blocks.append(elt, elt)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return wide.results[0]


def _writes(op, k):
    if k >= len(op.operands):
        return True
    if name_of(op) in ("linalg.broadcast", "linalg.transpose", "linalg.copy"):
        return k == 1
    if name_of(op) in kSlice + kReshape:
        return False
    for use in op.operands[k].uses:
        if use.owner == op.operation and use.operand_number == k:
            return writes_through_this_operand(op, use)
    return False


def _get_tied_init(op, r):
    from mlir.ir import RankedTensorType
    nm = name_of(op)
    if nm in ("tensor.insert_slice", "tensor.insert", pytorchsim.ConvertLayoutOp.OPERATION_NAME):
        return 1 if r == 0 else None
    if nm == pytorchsim.TransferOp.OPERATION_NAME:
        return pytorchsim.operand_number(op, "sram") if r == 0 else None
    if nm == pytorchsim.DotOp.OPERATION_NAME:
        return pytorchsim.operand_number(op, "init") if r == 0 else None
    if nm == pytorchsim.DotScaledOp.OPERATION_NAME:
        return pytorchsim.operand_number(op, "init") if r == 0 else None
    if nm == pytorchsim.GatherOp.OPERATION_NAME:
        return 2 if r == 0 else None
    if nm.startswith("linalg."):
        outs = [k for k in range(len(op.operands))
                if isinstance(op.operands[k].type, RankedTensorType)
                and _writes(op, k)]
        return outs[r] if r < len(outs) else None
    return None


def _is_tensor(v):
    from mlir.ir import RankedTensorType
    return isinstance(v.type, RankedTensorType)


def _is_fresh(op):
    return name_of(op) in kFresh and not len(op.operands)


def _get_copied(op):
    if name_of(op) != "bufferization.alloc_tensor" or len(op.operands) != 1:
        return None
    return op.operands[0] if _is_tensor(op.operands[0]) else None


def _get_named_attrs(op, perms, wanted):
    """A named op's attributes renamed into its layout: False when its sides take no one layout,
    None for an op with no such attributes. A gather takes its source, index, destination and result
    in one order, its axis renamed into it."""
    nm = name_of(op)
    if nm == pytorchsim.GatherOp.OPERATION_NAME:
        ps = [_get_effective(op, k, perms, wanted) for k in range(3)] + [perms.get(r) for r in op.results]
        if any(p is None for p in ps) or len({tuple(p) for p in ps}) > 1:
            return False
        from mlir.ir import IntegerAttr
        return {"axis": ps[0].index(IntegerAttr(op.attributes["axis"]).value)}
    if nm not in ("linalg.transpose", "linalg.broadcast", "linalg.reduce"):
        return None
    sides = _get_named_sides(op, perms, wanted)
    if sides is None:
        return False
    pa, pb = sides
    if nm == "linalg.transpose":
        perm = int_array(op.attributes["permutation"])
        return {"permutation": [pa.index(perm[pb[i]]) for i in range(len(pb))]}
    dims = set(int_array(op.attributes["dimensions"]))
    if _get_kept_need(nm, pa, pb, dims) != (pa if nm == "linalg.broadcast"
                                            else pb):
        return False
    wide = pb if nm == "linalg.broadcast" else pa
    return {"dimensions": [i for i in range(len(wide)) if wide[i] in dims]}


def _get_named_sides(op, perms, wanted):
    half = len(op.operands) // 2 if name_of(op) == "linalg.reduce" else 1
    pas = [_get_effective(op, k, perms, wanted) for k in range(half)]
    pbs = [perms.get(r) for r in op.results] or [
        _get_effective(op, k, perms, wanted)
        for k in range(half, len(op.operands))]
    if any(p is None for p in pas + pbs) or len({tuple(p) for p in pas}) > 1 \
            or len({tuple(p) for p in pbs}) > 1:
        return None
    return pas[0], pbs[0]


def _get_effective(op, slot, perms, wanted):
    got = wanted.get((op.operation, slot))
    return got if got is not None else perms.get(op.operands[slot])


def _get_kept_need(nm, pa, pb, dims):
    wide = pb if nm == "linalg.broadcast" else pa
    kept = [a for a in range(len(wide)) if a not in dims]
    return [kept.index(wide[i]) for i in range(len(wide)) if wide[i] not in dims]


def _get_slice_ends(op):
    if name_of(op) == "tensor.extract_slice":
        return op.operands[0], op.results[0]
    return op.results[0], op.operands[0]


def _get_type_like(value, shape, elem):
    from mlir.ir import RankedTensorType
    ty = RankedTensorType(value.type)
    enc = ty.encoding if list(ty.shape) == list(shape) else None
    return RankedTensorType.get(list(shape), elem, enc)


def _remove_encodings(module):
    from mlir.ir import DenseElementsAttr, RankedTensorType
    for v in _collect_tensor_values(module):
        ty = RankedTensorType(v.type)
        if ty.encoding is not None:
            v.set_type(RankedTensorType.get(list(ty.shape), ty.element_type))
    for func in funcs(module):
        for raw in walk(func.operation):
            op = op_of(raw)
            if (name_of(op) != "arith.constant"
                    or not isinstance(op.results[0].type, RankedTensorType)):
                continue
            attr = DenseElementsAttr(op.attributes["value"])
            ty = RankedTensorType(attr.type)
            if ty.encoding is None:
                continue
            if not attr.is_splat:
                raise NotImplementedError(
                    "pytorchsim-materialize-layouts: a non-splat constant carrying a layout")
            op.attributes["value"] = DenseElementsAttr.get_splat(
                RankedTensorType.get(list(ty.shape), ty.element_type),
                attr.get_splat_value())


def _build_collapsed_units(op, v, dims):
    from mlir.dialects import tensor
    from mlir.ir import Attribute, InsertionPoint, RankedTensorType
    ty = RankedTensorType(v.type)
    shape = list(ty.shape)
    units = [i for i, d in enumerate(dims) if d is None]
    if not units or any(shape[u] != 1 for u in units):
        return None
    kept = [i for i in range(len(shape)) if i not in units]
    groups = [[i] for i in kept]
    for u in units:
        if groups:
            groups[0 if u < kept[0] else max(j for j, i in enumerate(kept) if i < u)].append(u)
    groups = [sorted(g) for g in groups]
    bases = get_bases(ty.encoding) if ty.encoding is not None else None
    enc = Attribute.parse(spell(drop_dims(bases, units))) if bases is not None and kept else None
    with InsertionPoint(op):
        return tensor.CollapseShapeOp(
            RankedTensorType.get([shape[i] for i in kept], ty.element_type, enc), v, groups).result


def _rewrite_same_order_conversions(module, plan):
    perms, copies, fixes = plan
    kept = []
    for op, how in fixes:
        if name_of(op) == "ttg.convert_layout" and perms.get(op.operands[0]) == perms.get(op.results[0]):
            perms.pop(op.results[0], None)
            op.results[0].replace_all_uses_with(op.operands[0])
            op.operation.erase()
            continue
        kept.append((op, how))
    return perms, copies, kept
