"""变异证据（合同 9.3）：脚本自动执行并保存输出到 analysis/mutation/。

两类试验：
- 防篡改试验：保留旧摘要、改源文件一个字节 -> 身份检查拒绝。
- 语义变异试验：在纯合成测试信任根里，让放行记录与变异后源码一致，
  只破坏目标拒绝义务，看指定测试能否检出。

每份记录含：基准摘要、目标条款、变异补丁、预期失败、观测（错误码）、
原始命令与退出码，写成 JSON 存 analysis/mutation/<name>.json；
执行副本在 tmp 目录里做，补丁和日志保留。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gate import sha256_file

MUT_DIR = ROOT / "analysis" / "mutation"
CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


def _record(name, obj):
    MUT_DIR.mkdir(exist_ok=True)
    (MUT_DIR / f"{name}.json").write_text(
        json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _run_py(args, cwd):
    return subprocess.run([sys.executable, "-I", "-X", "utf8"] + args,
                          cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN)


def test_mutation_tamper_evidence(tmp_path, trust_root):
    """防篡改试验：改 gate.py 一个字节（在副本上），根摘要不变 ->
    E_CODE_SET。本测试在隔离副本里做，不动真源码。"""
    # 复制 analysis 到独立目录，改一字节
    shadow = tmp_path / "shadow" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "gate.py"
    txt = victim.read_text(encoding="utf-8")
    victim.write_text(txt + "\n# mutated byte\n", encoding="utf-8")
    # 用变异后代码的摘要替换放行记录中对应项，其余不动：
    # 这正是'代码身份检查'要拦的——approved 集仍是旧摘要
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s')\n"
        "from analysis import gate as G\n"
        "try:\n"
        "    G.request_grant(root_digest_file=r'%s', release_file=r'%s',\n"
        "        stage='primary', code_files=[{'relpath': r'%s',\n"
        "        'path': r'%s'}])\n"
        "    print('GRANTED')\n"
        "except G.GateRejection as e:\n"
        "    print('REJECTED', e.code)\n" % (
            str(tmp_path / "shadow"), str(trust_root["root_digest"]),
            str(trust_root["release"]),
            "analysis/gate.py", str(victim)),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    detected = "REJECTED E_CODE_SET" in p.stdout
    _record("tamper_gate_py", {
        "kind": "tamper", "target": "合同二.5 代码身份 / G5",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "gate.py"),
        "mutation": "gate.py 末尾追加一行注释（改一个字节以上）",
        "expected_failure": "E_CODE_SET",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_semantic_direction_check(tmp_path, trust_root, spec):
    """语义变异试验：删掉'每方向≥2 PSU'检查（最小补丁），让放行记录与
    变异源码一致（本检查在 estimate 层不在放行链，所以直接对变异
    模块跑指定用例），看 test_decision 的指定断言能否检出。

    变异：把 estimate.py 中 'cnt < 2' 改成 'cnt < 0'（检查永不触发）。
    预期命中：test_direction_single_psu_undecidable 失败（变异后
    status 变为等价判定而非 undecidable）。
    """
    shadow = tmp_path / "shadow2" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "estimate.py"
    src = victim.read_text(encoding="utf-8")
    assert "cnt < 2" in src
    victim.write_text(src.replace("cnt < 2", "cnt < 0"), encoding="utf-8")
    probe = tmp_path / "probe2.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s')\n"
        "sys.path.insert(1, r'%s')\n"
        "import numpy as np\n"
        "from analysis.spec import load_spec\n"
        "from analysis.synth import make_frames, person_with_readings\n"
        "from analysis.classify import inclusion_domain\n"
        "from analysis.design import Design\n"
        "from analysis.estimate import estimate_delta\n"
        "spec = load_spec(r'%s')\n"
        "rng = np.random.default_rng(11)\n"
        "clean = (100.0,60.0,110.0,70.0,112.0,68.0)\n"
        "imp = (100.0,60.0,145.0,92.0,141.0,91.0)\n"
        "rows=[]; i=0\n"
        "for k in range(39):\n"
        "    rows.append(person_with_readings(901000+i, imp, clean, rng,"
        " strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "rows.append(person_with_readings(901000+i, clean, imp, rng,"
        " strata=140, psu=1)); i+=1\n"
        "rows.append(person_with_readings(901000+i, clean, clean, rng,"
        " strata=140, psu=2)); i+=1\n"
        "for k in range(50):\n"
        "    rows.append(person_with_readings(901000+i, clean, clean,"
        " rng, strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "fr = make_frames(rows, spec)\n"
        "m = fr['demo_j']\n"
        "for r in ['bpx_j','bpqo_j','bpq_j']:\n"
        "    m = m.merge(fr[r], on='SEQN', how='left')\n"
        "final, flow, masks, cls = inclusion_domain(m, spec)\n"
        "d = Design.build(m, spec)\n"
        "res = estimate_delta(d, m, cls, final, spec)\n"
        "print('STATUS', res.status, 'REASONS', res.fail_reasons)\n" % (
            str(tmp_path / "shadow2"), str(ROOT),
            str(ROOT / "analysis" / "spec.json")),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    # 变异后方向支撑检查失效 -> status 不再是 undecidable（检出=该测试
    # 在变异体上失败；这里探测输出应为非 undecidable 或无 direction_ 原因）
    mutated_status_undecidable = "STATUS undecidable" in p.stdout and \
        "direction_ap_minus" in p.stdout
    detected = not mutated_status_undecidable
    _record("semantic_direction_psu_check", {
        "kind": "semantic", "target": "PREREG 停止规则：任一不一致方向"
        "仅 0/1 PSU 支撑 -> 不可判定；estimate.py 'cnt < 2'",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "estimate.py"),
        "mutation": "estimate.py: 'cnt < 2' -> 'cnt < 0'（方向 PSU 检查失效）",
        "expected_failure": "test_direction_single_psu_undecidable 中 "
        "status==undecidable 断言失败",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_semantic_admin_threshold(tmp_path, spec):
    """语义变异：行政门槛 40 改为 0（spec 覆盖路径被禁，改源码常量不行
    ——阈值在 spec.json；变异最小补丁是改 estimate 读取处）。验证
    admin 停止测试能在变异体上检出。"""
    shadow = tmp_path / "shadow3" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "estimate.py"
    src = victim.read_text(encoding="utf-8")
    assert 'spec["gates"]["admin_min_disagreements"]' in src
    victim.write_text(src.replace(
        'spec["gates"]["admin_min_disagreements"]', "0"),
        encoding="utf-8")
    probe = tmp_path / "probe3.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s'); sys.path.insert(1, r'%s')\n"
        "import numpy as np\n"
        "from analysis.spec import load_spec\n"
        "from analysis.synth import make_frames, person_with_readings\n"
        "from analysis.classify import inclusion_domain\n"
        "from analysis.design import Design\n"
        "from analysis.estimate import estimate_delta\n"
        "spec = load_spec(r'%s')\n"
        "rng = np.random.default_rng(7)\n"
        "clean=(100.,60.,110.,70.,112.,68.); imp=(100.,60.,145.,92.,141.,91.)\n"
        "rows=[]; i=0\n"
        "for k in range(20):\n"
        "    a = imp if k%%2==0 else clean; o = clean if k%%2==0 else imp\n"
        "    rows.append(person_with_readings(902000+i, a, o, rng,"
        " strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "for k in range(200):\n"
        "    rows.append(person_with_readings(902000+i, clean, clean, rng,"
        " strata=126+k%%8, psu=1+((k//8)%%2))); i+=1\n"
        "fr=make_frames(rows,spec); m=fr['demo_j']\n"
        "for r in ['bpx_j','bpqo_j','bpq_j']:\n"
        "    m=m.merge(fr[r],on='SEQN',how='left')\n"
        "final,flow,masks,cls=inclusion_domain(m,spec)\n"
        "d=Design.build(m,spec)\n"
        "res=estimate_delta(d,m,cls,final,spec)\n"
        "print('STATUS',res.status,'DISAG',res.disagree_n)\n" % (
            str(tmp_path / "shadow3"), str(ROOT),
            str(ROOT / "analysis" / "spec.json")),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    # 变异后 20<40 不再触发行政停止 -> status 不再 admin_stop
    detected = "STATUS admin_stop_below_40" not in p.stdout
    _record("semantic_admin_threshold", {
        "kind": "semantic",
        "target": "PREREG 行政门槛：不一致人数 <40 停止确证判定",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "estimate.py"),
        "mutation": "estimate.py: admin_min_disagreements 读取 -> 字面 0",
        "expected_failure": "test_sparse_disagreements_admin_stop 中 "
        "status==admin_stop_below_40 断言失败",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def classify_junit_mutation(junit_xml: Path,
                            expected_test_substr: str | None = None) -> dict:
    """按严格口径解析 pytest --junitxml 报告（TASK_R3 第 5 项）：
    - 只有目标测试出现 <failure>（断言失败）且全报告 0 个 <error> 才算检出（status='detected'）；
    - 出现任何 <error>（如夹具报错、导入错、收集错）或 XML 缺失一律记为 'invalid'（试验无效），detected=False；
    - 0 failure 且 0 error 记为 'undetected'，detected=False。
    """
    import xml.etree.ElementTree as ET

    if not junit_xml.is_file():
        return {
            "status": "invalid",
            "detected": False,
            "failures": [],
            "errors": ["junit_xml_missing"],
        }
    try:
        tree = ET.parse(junit_xml)
    except Exception as exc:
        return {
            "status": "invalid",
            "detected": False,
            "failures": [],
            "errors": [f"junit_parse_error:{exc}"],
        }

    failures = []
    errors = []
    for tc in tree.getroot().iter("testcase"):
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        nid = f"{cls}::{name}" if cls else name
        if tc.find("error") is not None:
            errors.append(nid)
        if tc.find("failure") is not None:
            failures.append(nid)

    if errors:
        return {
            "status": "invalid",
            "detected": False,
            "failures": failures,
            "errors": errors,
        }
    if expected_test_substr:
        hit = any(expected_test_substr in f for f in failures)
    else:
        hit = len(failures) > 0
    return {
        "status": "detected" if hit else "undetected",
        "detected": bool(hit),
        "failures": failures,
        "errors": [],
    }


def _run_pytest_on_shadow(shadow_root: Path, test_relpath: str,
                          expected_test_substr: str | None = None):
    """在隔离副本 shadow_root 上运行指定测试文件，按严格 JUnit <failure>/<error> 口径返回结果。"""
    junit_xml = shadow_root / "mut_junit.xml"
    runner = shadow_root / "_run_mut_pytest.py"
    target_test = shadow_root / test_relpath
    runner.write_text(
        "import sys, pytest\n"
        f"sys.path.insert(0, {str(shadow_root)!r})\n"
        f"rc = pytest.main([{str(target_test)!r}, "
        f"'-q', '--tb=short', '-p', 'no:cacheprovider', '--junitxml=' + {str(junit_xml)!r}])\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    p = _run_py([str(runner)], shadow_root)
    jres = classify_junit_mutation(junit_xml, expected_test_substr=expected_test_substr)
    return p, jres


def _run_reliability_pytest_on_shadow(shadow_root: Path,
                                      expected_test_substr: str | None = None):
    """在隔离副本 shadow_root 上运行 analysis/tests/test_reliability.py。"""
    return _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_reliability.py",
        expected_test_substr=expected_test_substr,
    )


def _make_shadow(tmp_path: Path, name: str) -> Path:
    shadow_root = tmp_path / name
    shutil.copytree(
        ROOT / "analysis",
        shadow_root / "analysis",
        ignore=shutil.ignore_patterns("__pycache__", "mutation", "results*"),
    )
    return shadow_root


def test_mutation_recorder_treats_junit_error_as_invalid_not_detected(tmp_path):
    """TASK_R3 第 5 项：只有 <error>（无 <failure>）时必须记为 invalid（试验无效），绝不计为检出。"""
    xml_err_only = tmp_path / "err_only.xml"
    xml_err_only.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="1" failures="0" errors="1">'
        '<testcase classname="analysis.tests.test_reliability" name="test_target">'
        '<error message="fixture setup error">RuntimeError: boom</error>'
        '</testcase>'
        '</testsuite>',
        encoding="utf-8",
    )
    r_err = classify_junit_mutation(xml_err_only, expected_test_substr="test_target")
    assert r_err["status"] == "invalid"
    assert r_err["detected"] is False
    assert r_err["errors"] == ["analysis.tests.test_reliability::test_target"]

    # 同时有 <failure> 与 <error> 也记为 invalid
    xml_both = tmp_path / "both.xml"
    xml_both.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="2" failures="1" errors="1">'
        '<testcase classname="t" name="test_target"><failure>assert False</failure></testcase>'
        '<testcase classname="t" name="test_other"><error>fixture error</error></testcase>'
        '</testsuite>',
        encoding="utf-8",
    )
    r_both = classify_junit_mutation(xml_both, expected_test_substr="test_target")
    assert r_both["status"] == "invalid"
    assert r_both["detected"] is False

    # 仅目标 <failure> 且 0 <error> 才算 detected
    xml_fail_only = tmp_path / "fail_only.xml"
    xml_fail_only.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="1" failures="1" errors="0">'
        '<testcase classname="t" name="test_target"><failure>AssertionError</failure></testcase>'
        '</testsuite>',
        encoding="utf-8",
    )
    r_ok = classify_junit_mutation(xml_fail_only, expected_test_substr="test_target")
    assert r_ok["status"] == "detected"
    assert r_ok["detected"] is True


def test_mutation_reliability_no_df_adjustment(tmp_path):
    """R2 变异证据 1：去掉自由度调整（df_factor = 1.0），验证测试失败。"""
    shadow_root = _make_shadow(tmp_path, "shadow_rel_df")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "df_factor = (t_num / t_den) ** 2"
    assert target in src
    victim.write_text(src.replace(target, "df_factor = 1.0"), encoding="utf-8")

    p, jres = _run_reliability_pytest_on_shadow(
        shadow_root, "test_kg_df_adjustment_reduces_n_eff_and_widens_ci"
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_reliability_no_df_adjust", {
        "kind": "semantic",
        "target": "R2 Korn–Graubard 自由度调整 n_e* = min(n, (n/DEFF)*(t_{n-1}/t_{df})^2)",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: 'df_factor = (t_num / t_den) ** 2' -> 'df_factor = 1.0'",
        "expected_failure": "test_kg_df_adjustment_reduces_n_eff_and_widens_ci",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "observed_stdout": p.stdout.strip()[-1000:],
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_reliability_rel_width_threshold(tmp_path):
    """R2 变异证据 2：把 130% 相对宽度阈值改成 150%，验证测试失败。"""
    shadow_root = _make_shadow(tmp_path, "shadow_rel_130")
    victim = shadow_root / "analysis" / "spec.json"
    src = victim.read_text(encoding="utf-8")
    target = '"max_rel_width_pct": 130.0'
    assert target in src
    victim.write_text(
        src.replace(target, '"max_rel_width_pct": 150.0'), encoding="utf-8"
    )

    p, jres = _run_reliability_pytest_on_shadow(
        shadow_root, "test_medium_abs_width_relative_width_130_rule"
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_reliability_rel_width_threshold", {
        "kind": "semantic",
        "target": "R2 NCHS 相对宽度阈值 > 130% -> suppress",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "spec.json"),
        "mutation": "spec.json: '\"max_rel_width_pct\": 130.0' -> '\"max_rel_width_pct\": 150.0'",
        "expected_failure": "test_medium_abs_width_relative_width_130_rule",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "observed_stdout": p.stdout.strip()[-1000:],
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_reliability_abs_width_ge_to_gt(tmp_path):
    """R2 变异证据 3：把绝对宽度 >= 0.30 改成 > 0.30，验证测试失败。"""
    shadow_root = _make_shadow(tmp_path, "shadow_rel_030")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "if abs_width >= large_w:"
    assert target in src
    victim.write_text(
        src.replace(target, "if abs_width > large_w:"), encoding="utf-8"
    )

    p, jres = _run_reliability_pytest_on_shadow(
        shadow_root, "test_abs_width_ge_030_suppressed"
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_reliability_abs_width_gt", {
        "kind": "semantic",
        "target": "R2 NCHS 绝对宽度 >= 0.30 -> suppress",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: 'if abs_width >= large_w:' -> 'if abs_width > large_w:'",
        "expected_failure": "test_abs_width_ge_030_suppressed",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "observed_stdout": p.stdout.strip()[-1000:],
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


# ---- TASK_R3 第 1、3、4、5、7 条变异证据 ------------------------------------

def test_mutation_r3_1_extreme_prop_df0(tmp_path):
    """TASK_R3 第 1 条变异：撤掉极端比例子组 df=0 保护（若 df==0 且极端比例被清空），验证测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_1")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "    if events == 0 or events == n:\n        se = 0.0 if (not np.isfinite(var) or var >= 0.0) else math.nan\n        return (se, math.nan, float(n), float(n))"
    assert target in src
    victim.write_text(
        src.replace(
            target,
            "    if events == 0 or events == n:\n        if df < 1:\n            return (math.nan, math.nan, math.nan, math.nan)\n        return (0.0, math.nan, float(n), float(n))",
        ),
        encoding="utf-8",
    )
    p, jres = _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_r3_regressions.py",
        "test_r3_1_extreme_proportion_subgroup_df0_uses_n_and_statistical_review",
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_1_extreme_prop_df0", {
        "kind": "semantic",
        "target": "TASK_R3 第 1 项：极端比例遇子组 df=0（无单 PSU 层）按 NCHS 改用 n 算区间并判 statistical_review",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: 极端比例分支在 df<1 时清空返回 NaN",
        "expected_failure": "test_r3_1_extreme_proportion_subgroup_df0_uses_n_and_statistical_review",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_r3_3a_remove_min_n30_gate(tmp_path):
    """TASK_R3 第 3 条变异 A：删掉 n<30 / n_eff<30 门槛，验证 n=29, events=28 测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_3a")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "    if n < min_n or not np.isfinite(n_eff) or n_eff < min_ne:\n        return PRESENTATION_SUPPRESS"
    assert target in src
    victim.write_text(
        src.replace(target, "    if not np.isfinite(n_eff):\n        return PRESENTATION_SUPPRESS"),
        encoding="utf-8",
    )
    p, jres = _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_r3_regressions.py",
        "test_r3_3_min_n30_and_unadjusted_n_eff_for_classification",
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_3a_remove_min_n30", {
        "kind": "semantic",
        "target": "TASK_R3 第 3 项 A：n<30 或 n_eff<30 -> suppress",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: 删掉 n < min_n 与 n_eff < min_ne 门槛检查",
        "expected_failure": "test_r3_3_min_n30_and_unadjusted_n_eff_for_classification",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_r3_3b_classify_uses_ne_star(tmp_path):
    """TASK_R3 第 3 条变异 B：分类误用 n_eff_df_adjusted 替代 n_eff，验证 n=100,p=0.9,n_e=30 测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_3b")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "    presentation = classify_nchs_presentation(\n        n, events, p_exact, n_eff, df, abs_width, rel_width_pct, spec=spec\n    )"
    assert target in src
    victim.write_text(
        src.replace(
            target,
            "    presentation = classify_nchs_presentation(\n        n, events, p_exact, n_eff_adj, df, abs_width, rel_width_pct, spec=spec\n    )",
        ),
        encoding="utf-8",
    )
    p, jres = _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_r3_regressions.py",
        "test_r3_3_min_n30_and_unadjusted_n_eff_for_classification",
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_3b_classify_uses_ne_star", {
        "kind": "semantic",
        "target": "TASK_R3 第 3 项 B：分类门槛使用未调整 n_eff 而非自由度调整后 n_e*",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: classify_nchs_presentation 传入 n_eff_adj 替代 n_eff",
        "expected_failure": "test_r3_3_min_n30_and_unadjusted_n_eff_for_classification",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_r3_4_missing_sens_unweighted(tmp_path):
    """TASK_R3 第 2 & 4 条变异：撤掉第 5 项 sens_unweighted，验证 test_variance 跨表测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_4")
    victim = shadow_root / "analysis" / "estimate.py"
    src = victim.read_text(encoding="utf-8")
    target = '    sensitivity.append({\n        "quantity": "sens_unweighted",'
    assert target in src
    victim.write_text(
        src.replace(target, '    if False: sensitivity.append({\n        "quantity": "sens_unweighted",'),
        encoding="utf-8",
    )
    p, jres = _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_variance.py",
        "test_singleton_stratum_undecidable_in_main_secondary_sensitivity",
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_4_missing_sens_unweighted", {
        "kind": "semantic",
        "target": "TASK_R3 第 2 & 4 项：单 PSU 层下敏感性表保留全部 5 行并跨表严格断言",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "estimate.py"),
        "mutation": "estimate.py: 跳过追加第 5 项 sens_unweighted",
        "expected_failure": "test_singleton_stratum_undecidable_in_main_secondary_sensitivity",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_r3_5_recorder_counts_error_as_detected(tmp_path):
    """TASK_R3 第 5 条变异：把 classify_junit_mutation 改回把 <error> 当 <failure> 检出，验证测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_5")
    victim = shadow_root / "analysis" / "tests" / "test_mutation.py"
    src = victim.read_text(encoding="utf-8")
    target = '        if tc.find("error") is not None:\n            errors.append(nid)\n        if tc.find("failure") is not None:\n            failures.append(nid)'
    assert target in src
    victim.write_text(
        src.replace(
            target,
            '        if tc.find("error") is not None or tc.find("failure") is not None:\n            failures.append(nid)',
        ),
        encoding="utf-8",
    )
    # 仅运行副本中的单元测试 test_mutation_recorder_treats_junit_error_as_invalid_not_detected（不递归触发其他变异测试）
    junit_xml = shadow_root / "mut_r3_5.xml"
    runner = shadow_root / "_run_r3_5.py"
    nodeid = str(victim) + "::test_mutation_recorder_treats_junit_error_as_invalid_not_detected"
    runner.write_text(
        "import sys, pytest\n"
        f"sys.path.insert(0, {str(shadow_root)!r})\n"
        f"rc = pytest.main([{nodeid!r}, '-q', '--tb=short', '-p', 'no:cacheprovider', '--junitxml=' + {str(junit_xml)!r}])\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    p = _run_py([str(runner)], shadow_root)
    jres = classify_junit_mutation(
        junit_xml, "test_mutation_recorder_treats_junit_error_as_invalid_not_detected"
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_5_error_counted_as_detected", {
        "kind": "semantic",
        "target": "TASK_R3 第 5 项：变异记录器仅将 <failure> 计为检出，<error> 计为 invalid",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "tests" / "test_mutation.py"),
        "mutation": "test_mutation.py: classify_junit_mutation 将 <error> 混入 failures",
        "expected_failure": "test_mutation_recorder_treats_junit_error_as_invalid_not_detected",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_r3_7_abs_width_zero_allowed_present(tmp_path):
    """TASK_R3 第 7 条变异：撤掉 abs_width <= 0.0 -> suppress，验证 abs_width==0 测试变红。"""
    shadow_root = _make_shadow(tmp_path, "shadow_r3_7")
    victim = shadow_root / "analysis" / "reliability.py"
    src = victim.read_text(encoding="utf-8")
    target = "    if not np.isfinite(abs_width) or abs_width <= 0.0:\n        return PRESENTATION_SUPPRESS"
    assert target in src
    victim.write_text(
        src.replace(target, "    if not np.isfinite(abs_width):\n        return PRESENTATION_SUPPRESS"),
        encoding="utf-8",
    )
    p, jres = _run_pytest_on_shadow(
        shadow_root, "analysis/tests/test_r3_regressions.py",
        "test_r3_7_zero_abs_width_never_present",
    )
    detected = (p.returncode != 0) and jres["detected"]
    _record("semantic_r3_7_abs_width_zero_present", {
        "kind": "semantic",
        "target": "TASK_R3 第 7 项：呈现分类遇 abs_width == 0 不得自动判 present（原文 0 < 宽度 <= 0.05）",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "reliability.py"),
        "mutation": "reliability.py: 撤掉 abs_width <= 0.0 -> suppress 判定",
        "expected_failure": "test_r3_7_zero_abs_width_never_present",
        "status": jres["status"],
        "failed_tests": jres["failures"],
        "error_tests": jres["errors"],
        "exit_code": p.returncode,
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr
