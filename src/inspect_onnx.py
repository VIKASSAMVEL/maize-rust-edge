import onnx, sys, glob, os
from onnx import helper, numpy_helper

for path in sorted(
    glob.glob(
        r"C:\Users\vikas\AppData\Local\Temp\opencode\stage\jetson_bundle\onnx\*.onnx"
    )
):
    m = onnx.load(path)
    g = m.graph
    init_names = {i.name for i in g.initializer}
    input_names = {i.name for i in g.input}
    # map value_info producers
    producer = {}
    for node in g.node:
        for out in node.output:
            producer[out] = node
    conv_nodes = [n for n in g.node if n.op_type == "Conv"]
    bad = []
    for idx, n in enumerate(conv_nodes):
        if len(n.input) >= 3 and n.input[2]:
            b = n.input[2]
            if b not in init_names:
                # what produces it?
                p = producer.get(b)
                bad.append((n.name, b, p.op_type if p else "GRAPH_INPUT/???"))
        elif len(n.input) < 3 or not n.input[2]:
            pass  # no bias, fine
    print(
        f"== {os.path.basename(path)}: {len(g.node)} nodes, {len(conv_nodes)} Conv, {len(bad)} Conv-with-non-initializer-bias"
    )
    for name, b, src in bad[:6]:
        print(f"   conv '{name}' bias '{b}' produced by {src}")
    if len(bad) > 6:
        print(f"   ... and {len(bad) - 6} more")
    # also count graph inputs
    print(f"   graph inputs: {[i.name for i in g.input][:5]}")
