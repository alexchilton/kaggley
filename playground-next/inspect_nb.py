"""Print an executed notebook's text outputs, errors and figure count: `python tools_inspect_nb.py <nb.ipynb> [max_chars_per_cell]`"""
import sys
import nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 600
figs = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.output_type == "stream":
            print(f"[{i}] {o.text[:lim]}")
        elif o.output_type == "error":
            print(f"[{i}] ERROR {o.ename}: {o.evalue}")
        elif "image/png" in o.get("data", {}):
            figs += 1
        elif "text/plain" in o.get("data", {}) and "text/html" not in o.get("data", {}):
            print(f"[{i}] {o['data']['text/plain'][:lim]}")
print(f"figures: {figs}; code cells: {sum(c.cell_type == 'code' for c in nb.cells)}")
