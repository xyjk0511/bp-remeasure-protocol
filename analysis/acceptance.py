"""验收记录签发器（合同第二节"验收记录的签发要求"）。

对照独立冻结的必需测试清单（在修复目录之外、不由当次收集临时生成）
核对实际收集并执行的 nodeid 集合；只有精确相等且全部通过才签发。
测试目录为空、0 个测试、通过数小于收集数、出现未预先批准的
skip/xfail/deselect，都以非零码退出、不写记录。

本脚本自身也登记在入口清单，受闸门代码集合核对保护；它只负责签发
验收记录，不持有放行权。

nodeid 约定：必需测试清单保存 pytest --collect-only 的原始 nodeid
（如 analysis/tests/test_x.py::name，含参数化与类方法）；JUnit 报告里
classname 是点路径模块名（analysis.tests.test_x）。签发器把清单原始
nodeid 唯一映射成 JUnit 标识后比较；拒绝对象仍以清单原始 nodeid 报告。

用法（在仓库根；-I 下需显式给出仓库根，见 ENVIRONMENT.md）：
  python -I -X utf8 -c "import sys,runpy;\
      sys.path.insert(0,r'<仓库根>');runpy.run_module('analysis.acceptance',\
      run_name='__main__')" \
      --required-tests <修复目录外的必需测试清单.json> \
      --junitxml <pytest 产出的 junit.xml> \
      --out <acceptance.json>
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _required_to_junit_id(nodeid):
    """把清单原始 nodeid 映射为 JUnit 标识（classname::name）。

    pytest nodeid 形如 <path>::<parts>；其中 <parts> 可能是
    - 顶层函数：name 或 name[param]
    - 类方法：  ClassName::name 或 ClassName::name[param]

    JUnit 报告里 classname 是点路径模块名加（若有）类名，
    name 是不含类名的测试名（含参数化部分）：
      path/to/test_x.py::test_f[p]   -> pkg.test_x::test_f[p]
      path/to/test_x.py::Cls::m[p]   -> pkg.test_x.Cls::m[p]

    因此把文件路径段转点路径后：
    - rest 只有一段（name）时 classname 不带类名；
    - rest 有顶层 '::' 段（Cls::name 或更深）时，除最后一段外都并进
      classname，最后一段作为 name。参数标识里含 '::' 或 ']' 的用例
      （如 test_f[1::2]、test_f[]::Abs]）只在第一个 '[' 之前切分类链。
    无法解析的 nodeid 原样返回（仍参与集合比较，会被判不符）。
    """
    if "::" not in nodeid:
        return nodeid
    path, rest = nodeid.split("::", 1)
    p = path.replace("\\", "/")
    if p.endswith(".py"):
        p = p[:-3]
    p = p.replace("/", ".")
    # 类名和函数名里不会出现 '['，所以第一个 '[' 之后全是参数标识，
    # 参数里的 '::'、']' 都不参与切分；只在 '[' 之前按 '::' 切出类链。
    head, bracket, params = rest.partition("[")
    parts = head.split("::")
    name = parts[-1] + bracket + params
    if len(parts) == 1:
        return f"{p}::{name}"
    return f"{p}.{'.'.join(parts[:-1])}::{name}"


def _nodeids_from_junit(path):
    tree = ET.parse(path)
    ids = []
    for tc in tree.getroot().iter("testcase"):
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        if not name:
            continue
        node = f"{cls}::{name}" if cls else name
        skipped = tc.find("skipped")
        failed = tc.find("failure") is not None or \
            tc.find("error") is not None
        ids.append({"nodeid": node,
                    "outcome": "skipped" if skipped is not None
                    else ("failed" if failed else "passed")})
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--required-tests", required=True)
    ap.add_argument("--junitxml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-files", default="",
                    help="分号分隔的 relpath=sha256 对；写入验收记录。"
                         "缺省时按 spec.json required_code_files + --repo-root "
                         "实测生成，与正式入口用同一份获准文件清单（单一来源）。")
    ap.add_argument("--repo-root", default=str(ROOT),
                    help="仓库根（默认脚本所在目录的上一级）")
    a = ap.parse_args(argv)

    req_path = Path(a.required_tests)
    if not req_path.is_file():
        print("E_REQUIRED_LIST: missing required-test list", file=sys.stderr)
        return 3
    required = json.loads(req_path.read_text(encoding="utf-8"))
    req_ids = required.get("nodeids")
    if not isinstance(req_ids, list) or not req_ids:
        print("E_REQUIRED_LIST: empty nodeids", file=sys.stderr)
        return 3
    if len(set(req_ids)) != len(req_ids):
        print("E_REQUIRED_LIST: duplicate nodeids", file=sys.stderr)
        return 3

    ran = _nodeids_from_junit(a.junitxml)
    ran_ids = [r["nodeid"] for r in ran]
    if not ran_ids:
        print("E_COLLECT: zero tests collected", file=sys.stderr)
        return 4
    if len(set(ran_ids)) != len(ran_ids):
        print("E_COLLECT: duplicate nodeids executed", file=sys.stderr)
        return 4
    # 清单原始 nodeid -> JUnit 标识的唯一映射（path::rest -> 点路径::rest）。
    # 两个清单 nodeid 映射到同一 JUnit 标识视为清单重名（拒绝）。
    req_junit = {}
    dup_map = []
    for rid in req_ids:
        jid = _required_to_junit_id(rid)
        if jid in req_junit:
            dup_map.append(jid)
        req_junit[jid] = rid
    if dup_map:
        print("E_REQUIRED_LIST: nodeids map to same JUnit id "
              f"{sorted(set(dup_map))}", file=sys.stderr)
        return 3
    if set(ran_ids) != set(req_junit):
        missing = sorted(req_junit[j] for j in set(req_junit) - set(ran_ids))
        extra = sorted(set(ran_ids) - set(req_junit))
        print("E_NODEID_SET: executed set != required set\n"
              f"  missing: {missing}\n"
              f"  extra:   {extra}",
              file=sys.stderr)
        return 5
    # 报告/记录的拒绝与明细统一用清单原始 nodeid（req_junit 反映射）。
    to_orig = {j: r for j, r in req_junit.items()}
    for r in ran:
        r["orig_nodeid"] = to_orig.get(r["nodeid"], r["nodeid"])
    skipped = [r["orig_nodeid"] for r in ran if r["outcome"] == "skipped"]
    failed = [r["orig_nodeid"] for r in ran if r["outcome"] == "failed"]
    if skipped:
        print(f"E_SKIPPED: {skipped}", file=sys.stderr)
        return 6
    if failed:
        print(f"E_FAILED: {failed}", file=sys.stderr)
        return 7

    code_files = {}
    if a.code_files:
        for pair in a.code_files.split(";"):
            rel, _, sha = pair.partition("=")
            code_files[rel] = sha
    else:
        # 单一来源：与 cli._code_files() 同一份 spec 清单 + 实测摘要
        from .spec import load_spec
        from .gate import sha256_file
        base = Path(a.repo_root)
        for rel in load_spec()["required_code_files"]:
            code_files[rel] = sha256_file(base / rel)
    record = {
        "all_required_tests_passed": True,
        "tests_collected": len(ran_ids),
        "tests_passed": sum(1 for r in ran if r["outcome"] == "passed"),
        "test_nodeids": sorted(r["orig_nodeid"] for r in ran),
        "code_files": code_files,
        "junit_xml": str(Path(a.junitxml).resolve()),
    }
    Path(a.out).write_text(json.dumps(record, indent=1, ensure_ascii=False),
                           encoding="utf-8")
    print(f"acceptance issued: {a.out} ({len(ran_ids)} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
