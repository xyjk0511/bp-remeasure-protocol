"""冒烟测试与入口清单静态检查（合同一.1 配套）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.spec import load_spec


def test_required_list_placeholder():
    """占位用例：保证必需测试清单至少有一个永远存在的 nodeid。"""
    assert load_spec()["spec_id"] == "p08-bp-remeasure"


def test_entry_registry_is_closed_and_single_gate():
    ep = json.loads((ROOT / "analysis" / "entry_points.json")
                    .read_text(encoding="utf-8"))
    assert ep["gate_function"] == "analysis/gate.py::request_grant"
    src = (ROOT / "analysis" / "gate.py").read_text(encoding="utf-8")
    # 不得存在 _for_test / _if_needed 之类放行变体（合同一.1）
    assert "_for_test" not in src and "_if_needed" not in src


def test_no_direct_io_outside_registered_entries():
    """静态检查：闸门模块与登记过的读/写入口之外，不得出现直接读数据或
    写正式路径的调用（合同一.1）。扫描源码中的敏感调用。"""
    spec = load_spec()
    allowed_readers = {"loader.py", "gate.py", "acceptance.py", "cli.py",
                       "spec.py", "synth.py", "reporting.py"}
    import re
    pattern = re.compile(
        r"(read_xport|read_csv|read_parquet|ZipFile|\.open\(|open\()")
    bad = []
    for rel in spec["required_code_files"]:
        # 只扫生产代码：测试与测试辅助文件读合成/结果 CSV 是合法的，
        # 不属于"绕过闸门直接读数据"（合同一.1 针对正式读写路径）。
        if rel.startswith("analysis/tests/"):
            continue
        p = ROOT / rel
        if not p.name.endswith(".py"):
            continue
        if p.name in allowed_readers:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and "pathlib" not in line:
                bad.append(f"{rel}:{i}: {line.strip()}")
    assert not bad, "unregistered direct I/O: " + "; ".join(bad)


def test_no_spec_duplication_in_code():
    """阈值只来自 spec.json：代码里不得硬编码 140/90/130/80/2pp/40 作为
    判定常数（合同四.1；允许出现在注释/字符串里说明出处）。"""
    import re
    suspects = []
    for rel in ["analysis/estimate.py", "analysis/classify.py",
                "analysis/design.py"]:
        for i, line in enumerate(
                (ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r">=\s*(140|130|90|80|40)\b", code) or \
                    re.search(r"\b2\.0\s*[*/]", code):
                suspects.append(f"{rel}:{i}: {line.strip()}")
    assert not suspects, "hardcoded spec values: " + "; ".join(suspects)


def test_spec_values_match_prereg(spec):
    """规格关键值逐一断言（数值抄自 PREREG；本测试是规格与代码间
    唯一允许写死数字的地方——即 spec 本身的测试）。"""
    assert spec["rule"]["trigger"] == {"sbp_ge": 130.0, "dbp_ge": 80.0}
    assert spec["rule"]["classify"] == {"sbp_ge": 140.0, "dbp_ge": 90.0}
    assert spec["rule"]["reference"]["mean_sbp_ge"] == 140.0
    assert spec["rule"]["reference"]["mean_dbp_ge"] == 90.0
    assert spec["gates"]["decision_margin_pp"] == 2.0
    assert spec["gates"]["admin_min_disagreements"] == 40
    assert spec["inclusion"]["min_age_years"] == 18
    assert spec["inclusion"]["reading_bounds"] == {
        "lower_exclusive": 0.0, "upper_inclusive": 300.0}
    assert spec["inclusion"]["timewindow_domain"]["abs_max_minutes"] == 1440
    assert spec["design"]["interval"]["confidence"] == 0.95
    assert spec["prereg_sha256_prefix"] == "d07b52d37ed6de90"


def test_prereg_hash_prefix_matches():
    """规格登记的预注册哈希前缀与 docs/PREREG.md 实测前缀一致。"""
    from analysis.gate import sha256_file
    spec = load_spec()
    body = ROOT / "docs" / "PREREG.md"
    assert sha256_file(body).startswith(spec["prereg_sha256_prefix"])
