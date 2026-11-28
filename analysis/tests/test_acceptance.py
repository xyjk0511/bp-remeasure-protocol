"""验收签发器测试（合同二：验收记录签发要求 + G6/G16）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    """-I 子进程不继承父 sys.path；显式给仓库根。"""
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e

JUNIT_OK = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis.tests.test_a" name="test_one"/>
  <testcase classname="analysis.tests.test_a" name="test_two"/>
</testsuite>"""

JUNIT_SKIP = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis.tests.test_a" name="test_one"/>
  <testcase classname="analysis.tests.test_a" name="test_two">
    <skipped message="x"/>
  </testcase>
</testsuite>"""

JUNIT_FAIL = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis.tests.test_a" name="test_one"/>
  <testcase classname="analysis.tests.test_a" name="test_two">
    <failure message="boom"/>
  </testcase>
</testsuite>"""


def _req(tmp_path, ids):
    p = tmp_path / "required.json"
    p.write_text(json.dumps({"nodeids": ids}), encoding="utf-8")
    return p


def _run(req, junit, out):
    return subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.acceptance",
         "--required-tests", str(req), "--junitxml", str(junit),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())


def test_acceptance_positive(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 0, p.stderr
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["all_required_tests_passed"] is True
    assert rec["tests_collected"] == 2


def test_acceptance_nodeid_set_mismatch(tmp_path):
    req = _req(tmp_path, ["analysis/tests/test_a.py::test_one",
                          "analysis/tests/test_a.py::test_other"])
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 5
    assert not out.exists()


def test_acceptance_skip_refused(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_SKIP, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 6
    assert not out.exists()


def test_acceptance_failure_refused(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_FAIL, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 7
    assert not out.exists()


def test_acceptance_empty_required_list(tmp_path):
    req = _req(tmp_path, [])
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    p = _run(req, j, tmp_path / "acc.json")
    assert p.returncode == 3


# ---- 修复第 1 条：真实 pytest JUnit（点路径 classname）能签发 ----------------

def _collect_two_tests(tmp_path):
    """真实收集两个测试文件，跑真 pytest 出 JUnit（classname 是点路径）。"""
    import os
    d = tmp_path / "analysis" / "tests"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "analysis" / "__init__.py").write_text("", encoding="utf-8")
    (d / "test_zeta.py").write_text(
        "def test_one():\n    assert 1 == 1\n\n"
        "def test_two():\n    assert 2 == 2\n", encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    p = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-m", "pytest",
         str(d), "--junitxml", str(junit), "-q"],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=env)
    assert p.returncode == 0, p.stderr + p.stdout
    return junit, ["analysis/tests/test_zeta.py::test_one",
                   "analysis/tests/test_zeta.py::test_two"]


def test_acceptance_real_pytest_junit_all_pass_issues(tmp_path):
    """真实 pytest 生成的 JUnit（classname 点路径）全绿时应能签发——
    修复前清单的 analysis/tests/test_x.py::name 与 JUnit 的
    analysis.tests.test_x::name 交集为空，一律 E_NODEID_SET。"""
    junit, ids = _collect_two_tests(tmp_path)
    req = _req(tmp_path, ids)
    out = tmp_path / "acc.json"
    p = _run(req, junit, out)
    assert p.returncode == 0, p.stderr
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["all_required_tests_passed"] is True
    assert rec["tests_collected"] == 2
    assert rec["test_nodeids"] == sorted(ids)


def test_acceptance_missing_one_refused(tmp_path):
    """JUnit 比清单少执行一项 -> E_NODEID_SET(5)。"""
    junit, ids = _collect_two_tests(tmp_path)
    req = _req(tmp_path, ids + ["analysis/tests/test_zeta.py::test_ghost"])
    p = _run(req, junit, tmp_path / "acc.json")
    assert p.returncode == 5


def test_acceptance_extra_one_refused(tmp_path):
    """JUnit 比清单多执行一项 -> E_NODEID_SET(5)。"""
    junit, ids = _collect_two_tests(tmp_path)
    req = _req(tmp_path, ids[:-1])
    p = _run(req, junit, tmp_path / "acc.json")
    assert p.returncode == 5


def test_acceptance_real_skip_refused(tmp_path):
    """真实 pytest 产出的跳过 -> E_SKIPPED(6)。"""
    import os
    d = tmp_path / "analysis" / "tests"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "analysis" / "__init__.py").write_text("", encoding="utf-8")
    (d / "test_zeta.py").write_text(
        "import pytest\n"
        "def test_one():\n    assert 1 == 1\n\n"
        "@pytest.mark.skip(reason='x')\ndef test_two():\n    pass\n",
        encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-m", "pytest",
                    str(d), "--junitxml", str(junit), "-q"],
                   cwd=tmp_path, capture_output=True, text=True,
                   encoding="utf-8", creationflags=CREATE_NO_WIN, env=env)
    ids = ["analysis/tests/test_zeta.py::test_one",
           "analysis/tests/test_zeta.py::test_two"]
    p = _run(_req(tmp_path, ids), junit, tmp_path / "acc.json")
    assert p.returncode == 6


def test_acceptance_real_failure_refused(tmp_path):
    """真实 pytest 产出的失败 -> E_FAILED(7)。"""
    import os
    d = tmp_path / "analysis" / "tests"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "analysis" / "__init__.py").write_text("", encoding="utf-8")
    (d / "test_zeta.py").write_text(
        "def test_one():\n    assert 1 == 1\n\n"
        "def test_two():\n    assert 1 == 2\n", encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-m", "pytest",
                    str(d), "--junitxml", str(junit), "-q"],
                   cwd=tmp_path, capture_output=True, text=True,
                   encoding="utf-8", creationflags=CREATE_NO_WIN, env=env)
    ids = ["analysis/tests/test_zeta.py::test_one",
           "analysis/tests/test_zeta.py::test_two"]
    p = _run(_req(tmp_path, ids), junit, tmp_path / "acc.json")
    assert p.returncode == 7


# ---- 修复第 2 次第 1 条：参数化函数与类方法的 JUnit 标识映射 ----------------

TEST_PROBE_SRC = (
    "import pytest\n"
    "\n"
    "@pytest.mark.parametrize('v', [1, 2])\n"
    "def test_func(v):\n"
    "    assert v > 0\n"
    "\n"
    "class TestCls:\n"
    "    @pytest.mark.parametrize('v', [1, 2])\n"
    "    def test_meth(self, v):\n"
    "        assert v > 0\n"
)

TEST_PROBE_IDS = [
    "analysis/tests/test_probe.py::test_func[1]",
    "analysis/tests/test_probe.py::test_func[2]",
    "analysis/tests/test_probe.py::TestCls::test_meth[1]",
    "analysis/tests/test_probe.py::TestCls::test_meth[2]",
]


def _collect_probe(tmp_path, extra_src=""):
    """真实收集含参数化函数用例与类方法用例的测试文件，跑真 pytest 出
    JUnit（类方法 nodeid 为 path.py::Cls::name[p]，JUnit classname 是
    点路径模块.类名、name 是 name[p]）。extra_src 追加到测试文件末尾
    （用来构造多一项/失败/跳过变体）。"""
    import os
    d = tmp_path / "analysis" / "tests"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "analysis" / "__init__.py").write_text("", encoding="utf-8")
    (d / "test_probe.py").write_text(TEST_PROBE_SRC + extra_src,
                                     encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    p = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-m", "pytest",
         str(d), "--junitxml", str(junit), "-q"],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=env)
    return junit, p


def test_acceptance_param_classmethod_all_pass_issues(tmp_path):
    """清单里 path.py::Cls::name[p] 映射到 JUnit 的
    classname=analysis.tests.test_probe.TestCls / name=test_meth[p]。
    修复前只转换文件路径段、保留了类名前的 '::'，全绿也必报
    E_NODEID_SET。参数标识含 '::' 的函数用例保持原有正确行为。"""
    junit, p = _collect_probe(
        tmp_path,
        "\n@pytest.mark.parametrize('v', ['1::2'])\n"
        "def test_func_colon(v):\n"
        "    assert '::' in v\n")
    assert p.returncode == 0, p.stderr + p.stdout
    ids = TEST_PROBE_IDS + [
        "analysis/tests/test_probe.py::test_func_colon[1::2]"]
    out = tmp_path / "acc.json"
    p = _run(_req(tmp_path, ids), junit, out)
    assert p.returncode == 0, p.stderr
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["tests_collected"] == 5
    assert rec["test_nodeids"] == sorted(ids)


def test_acceptance_param_classmethod_missing_refused(tmp_path):
    """清单多一项（少执行一项）-> E_NODEID_SET(5)。"""
    junit, p = _collect_probe(tmp_path)
    assert p.returncode == 0, p.stderr + p.stdout
    ids = TEST_PROBE_IDS + [
        "analysis/tests/test_probe.py::TestCls::test_ghost"]
    p = _run(_req(tmp_path, ids), junit, tmp_path / "acc.json")
    assert p.returncode == 5


def test_acceptance_param_classmethod_extra_refused(tmp_path):
    """JUnit 多执行一项（清单少一项）-> E_NODEID_SET(5)。"""
    junit, p = _collect_probe(tmp_path)
    assert p.returncode == 0, p.stderr + p.stdout
    p = _run(_req(tmp_path, TEST_PROBE_IDS[:-1]), junit,
             tmp_path / "acc.json")
    assert p.returncode == 5


def test_acceptance_param_classmethod_skip_refused(tmp_path):
    """类方法用例被跳过 -> E_SKIPPED(6)。"""
    junit, p = _collect_probe(
        tmp_path,
        "\nclass TestClsSkip:\n"
        "    @pytest.mark.skip(reason='x')\n"
        "    def test_sk(self):\n"
        "        pass\n")
    ids = TEST_PROBE_IDS + [
        "analysis/tests/test_probe.py::TestClsSkip::test_sk"]
    p = _run(_req(tmp_path, ids), junit, tmp_path / "acc.json")
    assert p.returncode == 6


def test_acceptance_param_classmethod_failure_refused(tmp_path):
    """类方法用例失败 -> E_FAILED(7)。"""
    junit, p = _collect_probe(
        tmp_path,
        "\nclass TestClsFail:\n"
        "    def test_bad(self):\n"
        "        assert 1 == 2\n")
    ids = TEST_PROBE_IDS + [
        "analysis/tests/test_probe.py::TestClsFail::test_bad"]
    p = _run(_req(tmp_path, ids), junit, tmp_path / "acc.json")
    assert p.returncode == 7



# ---- 主线程补（2026-11-26，第 2 次修复复审 C 类）：参数里含 ']::' 不得误切类名 ----

@pytest.mark.parametrize("nodeid,expected", [
    ("analysis/tests/test_x.py::test_suffix[]::Abs]",
     "analysis.tests.test_x::test_suffix[]::Abs]"),
    ("analysis/tests/test_x.py::Cls::test_m[]::Abs]",
     "analysis.tests.test_x.Cls::test_m[]::Abs]"),
    ("analysis/tests/test_x.py::Outer::Inner::test_m[a]::b[c]",
     "analysis.tests.test_x.Outer.Inner::test_m[a]::b[c]"),
    ("analysis/tests/test_x.py::test_f[1::2]",
     "analysis.tests.test_x::test_f[1::2]"),
    ("analysis/tests/test_x.py::Cls::test_plain",
     "analysis.tests.test_x.Cls::test_plain"),
])
def test_fix3_junit_id_params_with_bracket_colon(nodeid, expected):
    from analysis import acceptance
    assert acceptance._required_to_junit_id(nodeid) == expected
