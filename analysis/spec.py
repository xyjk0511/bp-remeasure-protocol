"""规格文件加载：代码内的一切字段名、阈值、门槛只从 spec.json 取
（合同第四节：规格唯一权威；真实模式下不得覆盖）。"""
from __future__ import annotations

import json
from pathlib import Path

SPEC_PATH = Path(__file__).resolve().parent / "spec.json"


def load_spec(path=None):
    p = Path(path) if path else SPEC_PATH
    spec = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not spec:
        raise ValueError("spec must be a non-empty JSON object")
    return spec
