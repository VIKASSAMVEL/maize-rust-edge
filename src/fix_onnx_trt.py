"""Fix ONNX for TensorRT 8.2 parser: Conv biases must be initializers.

torch.onnx.export sometimes leaves bias tensors behind Identity chains (or raw
Constant nodes). ORT tolerates this; TRT's importConv asserts is_weights().
Surgery: resolve Identity chains -> Constant/Initializer, convert Constant to
initializer, rewire references, drop dead nodes. Verify with ORT before/after.
"""

import onnx, glob, os, sys
import numpy as np
from onnx import TensorProto, numpy_helper, helper


def collect_init_arrays(g):
    return {i.name: i for i in g.initializer}


def fix_model(path_in, path_out):
    m = onnx.load(path_in)
    g = m.graph

    # producers: value name -> node
    prod = {}
    for n in g.node:
        for o in n.output:
            prod[o] = n

    init_names = {i.name for i in g.initializer}

    def resolve(name, depth=0):
        """Follow Identity chains; return ('init'|'const'|'other', name)."""
        while depth < 100:
            if name in init_names:
                return ("init", name)
            n = prod.get(name)
            if n is None:
                return ("graphinput", name)
            if n.op_type == "Identity" and len(n.input) == 1:
                name = n.input[0]
                depth += 1
                continue
            if n.op_type == "Constant" and len(n.output) == 1:
                return ("const", name)
            return ("other", name)
        return ("other", name)

    new_inits = list(g.initializer)
    added = 0
    # 1) Convert every Constant node that terminates a bias chain into an initializer
    const_to_init = {}
    for n in g.node:
        if n.op_type == "Constant" and len(n.output) == 1:
            kind, _ = resolve(n.output[0])
            # only convert if it feeds a Conv bias or is itself chain-resolvable to conv bias
            feeds = []
            for m2 in g.node:
                for i, inp in enumerate(m2.input):
                    if inp == n.output[0]:
                        feeds.append((m2, i))
            needs_init = any(fn.op_type == "Conv" and idx == 2 for fn, idx in feeds)
            if needs_init and n.output[0] not in init_names:
                t = numpy_helper.to_array(
                    helper.get_attribute_node(n, "value")
                    if hasattr(helper, "get_attribute_node")
                    else [a for a in n.attribute if a.name == "value"][0]
                )
                init = numpy_helper.from_array(
                    np.ascontiguousarray(t), name=n.output[0]
                )
                new_inits.append(init)
                init_names.add(n.output[0])
                const_to_init[n.output[0]] = init.name
                added += 1

    # 2) Rewire: any input reference that resolves through Identity/Constant chains to an
    #    initializer name gets replaced by the initializer name (only for Conv bias slot + generally safe Identity bypass)
    def final_name(v):
        if v in const_to_init:
            return const_to_init[v]
        # follow identity chain manually
        seen = set()
        cur = v
        while (
            cur in prod
            and prod[cur].op_type == "Identity"
            and len(prod[cur].input) == 1
            and cur not in seen
        ):
            seen.add(cur)
            cur = prod[cur].input[0]
        return cur

    rewired = 0
    for n in g.node:
        new_inputs = []
        for i, inp in enumerate(n.input):
            if not inp:
                new_inputs.append(inp)
                continue
            f = final_name(inp)
            if f != inp:
                rewired += 1
            new_inputs.append(f)
        # replace node inputs
        del n.input[:]
        n.input.extend(new_inputs)

    # 3) Remove nodes whose outputs are now unused (dead Identity/Constant chains)
    graph_outputs = {o.name for o in g.output}

    def used_values():
        used = set(graph_outputs)
        for n in g.node:
            for inp in n.input:
                if inp:
                    used.add(inp)
            # keep node if any output feeds something used OR node has side effects (none here)
        return used

    changed = True
    removed = 0
    while changed:
        used = used_values()
        keep = []
        for n in g.node:
            if n.output and all(o not in used for o in n.output):
                removed += 1
                continue
            keep.append(n)
        if len(keep) != len(g.node):
            del g.node[:]
            g.node.extend(keep)
            changed = True
        else:
            changed = False

    # 4) Also drop Constant nodes that were converted (now unreferenced) - handled by dead removal
    del g.initializer[:]
    g.initializer.extend(new_inits)

    onnx.checker.check_model(m)
    onnx.save(m, path_out)
    print(
        f"[OK] {os.path.basename(path_in)} -> {os.path.basename(path_out)}: +{added} consts->init, {rewired} refs rewired, {removed} dead nodes removed, {len(g.node)} nodes remain"
    )
    return path_out


def ort_check(path, shape=(1, 9, 224, 224), seed=0):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    rng = np.random.RandomState(seed)
    x = rng.rand(*shape).astype(np.float32)
    name = sess.get_inputs()[0].name
    y = sess.run(None, {name: x})[0]
    return y


if __name__ == "__main__":
    src_dir = r"C:\Users\vikas\AppData\Local\Temp\opencode\stage\jetson_bundle\onnx"
    out_dir = r"C:\Users\vikas\AppData\Local\Temp\opencode\stage\jetson_bundle\onnx_trt"
    os.makedirs(out_dir, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src_dir, "*.onnx"))):
        fixed = fix_model(p, os.path.join(out_dir, os.path.basename(p)))
        # verify ORT outputs identical before/after
        try:
            y0 = ort_check(p)
            y1 = ort_check(fixed)
            d = float(np.max(np.abs(y0 - y1)))
            print(f"    ORT max|diff| = {d:.3e} {'OK' if d < 1e-5 else 'MISMATCH!'}")
        except Exception as e:
            print(f"    ORT check failed: {e}")
