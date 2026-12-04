"""Execute the cells in cells.py and write occupancy_analysis.ipynb with outputs.

Used because Jupyter was not available in the build environment; the resulting
notebook is a standard nbformat-4 file that runs normally in Jupyter/VS Code.


"""
CMP6202 - Notebook Generation Utility

Executes the cells defined in cells.py and generates
occupancy_analysis.ipynb with embedded outputs.

Generative AI Attribution:
Claude (Anthropic) assisted with the development of
the Python implementation. The resulting code and
outputs were reviewed and checked by the author.

See Section 1.3 of the accompanying report for
the full AI declaration.
"""

"""
import ast, base64, io, json, sys, contextlib, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from cells import CELLS

ns, nb_cells, count = {}, [], 0
plt.show = None  # patched below
_figs = []

def _show(*a, **k):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", dpi=90)
        _figs.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")

plt.show = _show

def src_lines(s):
    lines = s.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

for kind, src in CELLS:
    if kind == "md":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src_lines(src)})
        continue
    count += 1
    outputs, buf = [], io.StringIO()
    tree = ast.parse(src)
    last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    body = ast.Module(body=tree.body[:-1] if last else tree.body, type_ignores=[])
    _figs.clear()
    with contextlib.redirect_stdout(buf):
        exec(compile(body, f"<cell {count}>", "exec"), ns)
        if "plt" in ns:
            ns["plt"].show = _show
        val = eval(compile(ast.Expression(last.value), f"<cell {count}>", "eval"), ns) if last else None
    if "plt" in ns:
        ns["plt"].show = _show
    text = buf.getvalue()
    if text:
        outputs.append({"output_type": "stream", "name": "stdout", "text": src_lines(text)})
    for f in _figs:
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": f, "text/plain": ["<Figure>"]}})
    if val is not None:
        data = {"text/plain": src_lines(repr(val))}
        if hasattr(val, "to_html"):
            data["text/html"] = src_lines(val.to_html())
        outputs.append({"output_type": "execute_result", "execution_count": count,
                        "metadata": {}, "data": data})
    nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                     "outputs": outputs, "source": src_lines(src)})
    print(f"cell {count} ok", file=sys.stderr)
    if text:
        print(text, file=sys.stderr)
    if val is not None:
        print(repr(val), file=sys.stderr)

nb = {"cells": nb_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]}},
      "nbformat": 4, "nbformat_minor": 5}
with open("occupancy_analysis.ipynb", "w") as fh:
    json.dump(nb, fh, indent=1)
print("written occupancy_analysis.ipynb", file=sys.stderr)
