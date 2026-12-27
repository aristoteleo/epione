"""Exercise the guide without loading Epione or executing notebook code."""
import json
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = runpy.run_path(str(ROOT / "scripts/epione_guide.py"))


def test_tutorial_routes_and_client_links():
    routed = set()
    for skill in (ROOT / ".agents/skills").glob("epione-*/SKILL.md"):
        alias = ROOT / ".claude/skills" / skill.parent.name / "SKILL.md"
        assert alias.read_bytes() == skill.read_bytes()
        routed.update(re.findall(r"`((?:single|bulk)/\w+)`", skill.read_text()))
    assert routed == set(GUIDE["notebooks"]())


def test_read_source_only(tmp_path, capsys):
    notebook = tmp_path / "demo.ipynb"
    notebook.write_text(json.dumps({"cells": [
        {"cell_type": "markdown", "source": "# Introduction"},
        {"cell_type": "code", "source": ["raise ", "RuntimeError()"],
         "outputs": [{"text": "saved output"}]},
    ]}))
    GUIDE["show_cells"](notebook, "2")
    output = capsys.readouterr().out
    assert "raise RuntimeError()" in output
    assert "saved output" not in output and "Introduction" not in output
    with pytest.raises(SystemExit):
        GUIDE["show_cells"](notebook, "0-2")


def test_find_lazy_api(capsys):
    GUIDE["show_api"]("impute_cells")
    output = capsys.readouterr().out
    assert "epione/single/hic/_impute.py" in output
    assert "out_dir" in output
