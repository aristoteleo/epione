"""Read tutorial cells or Python definitions without running Epione or Jupyter."""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "epione_guide" / "tutorials"


def notebooks():
    return {
        f"{path.parent.name}/{path.stem[2:]}": path
        for path in sorted(TUTORIALS.glob("*/t_*.ipynb"))
    }


def show_cells(path, selection):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    if selection:
        start, _, end = selection.partition("-")
        if not start.isdecimal() or not (end or start).isdecimal():
            raise SystemExit("Expected a cell number or range, e.g. 3-6")
        first, last = int(start), int(end or start)
        if not 1 <= first <= last <= len(cells):
            raise SystemExit(f"Choose cells between 1 and {len(cells)}")
    for i, cell in enumerate(cells, 1):
        source = "".join(cell["source"]).strip()
        if selection:
            if first <= i <= last:
                print(f"\n# Cell {i} ({cell['cell_type']})\n{source}")
        else:
            lines = source.splitlines()
            preview = next((line for line in lines if line.strip() and
                            (cell["cell_type"] != "code" or not line.lstrip().startswith("#"))),
                           lines[0] if lines else "")
            print(f"{i:3} {cell['cell_type']:8} {preview[:110]}")


def show_api(name):
    # Search definitions, including lazy exports, without importing optional backends.
    found = False
    for path in sorted((ROOT / "epione").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if name not in source:
            continue
        for node in ast.parse(source).body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.name != name:
                continue
            found = True
            signature = node.name
            if not isinstance(node, ast.ClassDef):
                signature += f"({ast.unparse(node.args)})"
                if node.returns:
                    signature += f" -> {ast.unparse(node.returns)}"
            print(f"{path.relative_to(ROOT)}:{node.lineno}\n{signature}")
            print((ast.get_docstring(node) or "").split("\n\n")[0], "\n")
    if not found:
        raise SystemExit("No top-level definition found. Check aliases in the module's __init__.py.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    api = commands.add_parser("api", help="find a function or class by bare definition name")
    api.add_argument("name")
    tutorial = commands.add_parser("tutorial", help="list, outline or read notebook source")
    tutorial.add_argument("topic", nargs="?", choices=notebooks())
    tutorial.add_argument("cells", nargs="?", help="one-based number or inclusive range")
    args = parser.parse_args()
    if args.command == "api":
        show_api(args.name)
    elif args.topic:
        show_cells(notebooks()[args.topic], args.cells)
    else:
        print(*notebooks(), sep="\n")


if __name__ == "__main__":
    main()
