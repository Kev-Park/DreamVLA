"""Reject machine-specific checkpoint strings in public runtime source.

Historical study controllers in cluster/ retain experiment provenance and are
outside the public runtime entry points checked here. Docstrings and tests are
examples rather than executable model defaults.
"""
import ast
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOTS = ("src/", "contrib/drawer_button/dreamvla_drawer_button/",
                "Training/scripts/", "Training/source/", "tools/")
PRIVATE_ROOT = re.compile(r"(?:/(?:home|root|scratch|workspace|bluesclues-data)/|~[/\\]kevin[/\\]|[A-Za-z]:[/\\])")
MODEL_FILE = re.compile(r"(?:\.(?:pt|pth|onnx|safetensors|ckpt|engine|jit)\b|checkpoint-\d+)", re.I)


def main():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    hits = []
    failures = []
    for name in paths:
        path = ROOT / name
        if not name.startswith(PUBLIC_ROOTS) or path.suffix not in {".py", ".yaml", ".yml", ".sh", ".toml"}:
            continue
        if path.name.startswith("test_") or not path.is_file():
            continue
        source = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".py":
            try:
                tree = ast.parse(source, filename=name)
            except SyntaxError as error:
                failures.append({"path": name, "error": str(error)})
                continue
            docstrings = {id(node.value) for node in ast.walk(tree)
                          if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                          and isinstance(node.value.value, str)}
            values = [(node.lineno, node.value) for node in ast.walk(tree)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str)
                      and id(node) not in docstrings]
        else:
            values = [(i, line.split("#", 1)[0]) for i, line in enumerate(source.splitlines(), 1)]
        for line, value in values:
            if PRIVATE_ROOT.search(value) and MODEL_FILE.search(value):
                hits.append({"path": name, "line": line, "value": value})
    print(json.dumps({"private_model_paths": hits, "parse_failures": failures,
                     "scope": "Public runtime source; no historical-controller or data-payload certification"}, indent=2))
    return int(bool(hits or failures))


if __name__ == "__main__":
    raise SystemExit(main())
