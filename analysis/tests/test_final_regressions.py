"""p08-bp 收尾返工回归测试（对应 TASK_FINAL.md 第 1–3 项及 work/review-final/report.md）。

严格按 TDD 流程：先在现代码上运行确认失败（RED），再实施最小修复并全部转绿（GREEN）。
全部使用纯合成数据与合成测试信任根，绝不触碰任何真实 NHANES 数据。
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import inclusion_domain
from analysis.design import Design
from analysis.estimate import estimate_secondary, run_full_analysis
from analysis.gate import sha256_file
from analysis.reliability import (
    PRESENTATION_REVIEW,
    PRESENTATION_SUPPRESS,
    estimate_reliability,
    evaluate_proportion_reliability,
)
from analysis.spec import load_spec
from analysis.synth import make_frames, manifest_for_dir, write_synthetic_xpt
from conftest import write_json

SPEC = load_spec()

CREATE_NO_WIN = (
    subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
)
BOOT = (
    "import sys,runpy;sys.path.insert(0,r'"
    + str(ROOT)
    + "');runpy.run_module('%s',run_name='__main__')"
)


def _env():
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _person(seqn, ap, op, *, strata, psu, weight=1000.0):
    return {
        "SEQN": float(seqn),
        "RIDAGEYR": 45.0,
        "RIDEXPRG": np.nan,
        "WTMEC2YR": float(weight),
        "SDMVPSU": float(psu),
        "SDMVSTRA": float(strata),
        "PEASCCT1": np.nan,
        "BPAOMNTS": 30.0,
        "BPQ020": 2.0,
        "BPQ040A": np.nan,
        "BPQ050A": np.nan,
        "BPXSY1": ap[0], "BPXDI1": ap[1],
        "BPXSY2": ap[2], "BPXDI2": ap[3],
        "BPXSY3": ap[4], "BPXDI3": ap[5],
        "BPXOSY1": op[0], "BPXODI1": op[1],
        "BPXOSY2": op[2], "BPXODI2": op[3],
        "BPXOSY3": op[4], "BPXODI3": op[5],
    }


def _merge(rows):
    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")
    return merged


def _build_trust_root_for_rows(tmp_path, rows, granted_stages):
    """在 tmp_path 内基于合成行构建隔离测试信任根。"""
    base = tmp_path / "trust"
    xpt_dir = tmp_path / "xpt"
    base.mkdir(parents=True, exist_ok=True)
    frames = make_frames(rows, SPEC)
    paths = write_synthetic_xpt(frames, xpt_dir, SPEC)

    prereg_body = base / "PREREG_BODY.txt"
    prereg_body.write_text("synthetic prereg body for final tests\n", encoding="utf-8")
    seal_path = base / "prereg_seal.json"
    write_json(seal_path, {
        "prereg_body_file": str(prereg_body),
        "prereg_body_sha256": sha256_file(prereg_body),
    })

    manifest = manifest_for_dir(paths, SPEC)
    man_path = base / "input_manifest.json"
    write_json(man_path, manifest)

    code_files = {
        rel: sha256_file(ROOT / rel) for rel in SPEC["required_code_files"]
    }
    nodeids = ["analysis/tests/test_smoke.py::test_required_list_placeholder"]
    acc_path = base / "acceptance.json"
    write_json(acc_path, {
        "all_required_tests_passed": True,
        "tests_collected": len(nodeids),
        "tests_passed": len(nodeids),
        "test_nodeids": nodeids,
        "code_files": code_files,
    })

    import pyreadstat, pytest, scipy
    dep_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "pyreadstat": pyreadstat.__version__,
        "pytest": pytest.__version__,
    }
    rel_path = base / "release.json"
    write_json(rel_path, {
        "run_id": "test-final-run",
        "prereg_seal_file": str(seal_path),
        "prereg_seal_sha256": sha256_file(seal_path),
        "acceptance_file": str(acc_path),
        "acceptance_sha256": sha256_file(acc_path),
        "input_manifest_file": str(man_path),
        "input_manifest_sha256": sha256_file(man_path),
        "granted_stages": list(granted_stages),
        "pending_items": [],
        "approved_code_files": code_files,
        "approved_dep_versions": dep_versions,
    })
    root_path = base / "root_digest.txt"
    root_path.write_text(sha256_file(rel_path), encoding="utf-8")
    return {
        "root_digest": root_path,
        "release": rel_path,
        "manifest": man_path,
        "input_dir": xpt_dir,
    }


def _unweighted_20pp_rows():
    """非等权重合成 200 人设计（4 层 × 2 PSU）：
    40 人 AP 漏判多（权重 10000）+ 160 人无漏判（权重 1000），
    未加权差 = 40/200 = 20.0pp，加权差 = 400000/(400000+160000) ≈ 71.43pp。"""
    ap_missed = (100.0, 60.0, 145.0, 92.0, 145.0, 92.0)
    clean = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)
    rows = []
    for i in range(200):
        st_h = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        if i < 40:
            rows.append(_person(980000 + i, ap_missed, clean, strata=st_h, psu=psu, weight=10000.0))
        else:
            rows.append(_person(980000 + i, clean, clean, strata=st_h, psu=psu, weight=1000.0))
    return rows


# ---- 条目 1：非极端比例在 df=0 时 KG 区间留空、判 suppress ------------------

def test_final_01_non_extreme_prop_df0_suppressed_and_empty_kg_ci():
    """条目 1：一层两 PSU、101 人设计，PSU 1 的 100 名 AP 参考阳性者改为
    50 人漏判、50 人未漏判（p=0.5, df=0），非极端比例必须与次要表的
    design_not_estimable 一致：KG 区间留空（NaN）、判 suppress；
    同时极端比例例（100/100 漏判）仍得 [0.96378331, 1] 与 statistical_review。"""
    ref_pos_missed = (100.0, 60.0, 145.0, 92.0, 145.0, 92.0)
    ref_pos_caught = (150.0, 95.0, 145.0, 92.0, 145.0, 92.0)
    ref_neg_clean = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)

    # 非极端比例：50 漏判 + 50 未漏判
    rows_half = [
        _person(970000 + i, ref_pos_missed if i < 50 else ref_pos_caught,
                ref_neg_clean, strata=126, psu=1)
        for i in range(100)
    ]
    rows_half.append(_person(970100, ref_neg_clean, ref_neg_clean, strata=126, psu=2))

    merged = _merge(rows_half)
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)

    sec_by_q = {
        r["quantity"]: r
        for r in estimate_secondary(design, merged, cls, final, SPEC)
    }
    sec_sub = sec_by_q["missed_given_refpos_ap"]
    assert "design_not_estimable" in sec_sub["fail_reasons"]
    assert math.isnan(sec_sub["variance"])

    rel_by_q = {
        r["quantity"]: r
        for r in estimate_reliability(design, merged, cls, final, SPEC)
    }
    rel_sub = rel_by_q["missed_given_refpos_ap"]
    assert rel_sub["n"] == 100
    assert rel_sub["events"] == 50
    assert rel_sub["df"] == 0
    assert rel_sub["p"] == pytest.approx(0.5, abs=1e-12)
    assert math.isnan(rel_sub["n_eff_df_adjusted"])
    assert math.isnan(rel_sub["kg_lower"])
    assert math.isnan(rel_sub["kg_upper"])
    assert math.isnan(rel_sub["abs_width"])
    assert rel_sub["presentation"] == PRESENTATION_SUPPRESS

    # 直接调用 evaluate_proportion_reliability 遇 var=0, df=0 非极端比例也必须 suppress + 空区间
    direct = evaluate_proportion_reliability(
        n=100, events=50, p=0.5, var=0.0, df=0, spec=SPEC
    )
    assert math.isnan(direct["n_eff_df_adjusted"])
    assert math.isnan(direct["kg_lower"])
    assert math.isnan(direct["kg_upper"])
    assert direct["presentation"] == PRESENTATION_SUPPRESS

    # 回归保护：第 1 条极端比例例（100/100 漏判，df=0）仍得 [0.96378331, 1] 与 statistical_review
    rows_ext = [
        _person(971000 + i, ref_pos_missed, ref_neg_clean, strata=126, psu=1)
        for i in range(100)
    ]
    rows_ext.append(_person(971100, ref_neg_clean, ref_neg_clean, strata=126, psu=2))
    m_ext = _merge(rows_ext)
    f_ext, _, _, c_ext = inclusion_domain(m_ext, SPEC)
    d_ext = Design.build(m_ext, SPEC)
    ext_sub = {
        r["quantity"]: r
        for r in estimate_reliability(d_ext, m_ext, c_ext, f_ext, SPEC)
    }["missed_given_refpos_ap"]
    assert ext_sub["kg_lower"] == pytest.approx(0.96378331, abs=1e-7)
    assert ext_sub["kg_upper"] == pytest.approx(1.0, abs=1e-12)
    assert ext_sub["presentation"] == PRESENTATION_REVIEW


# ---- 条目 2：只放行 primary 时不计算也不写出 sens_unweighted ----------------

def test_final_02_primary_only_stage_does_not_compute_or_write_sens_unweighted(tmp_path):
    """条目 2：合成测试信任根签发仅含 primary 的放行记录并请求 --stage primary 时，
    不得计算也不得写出 sens_unweighted（及任何 sensitivity_results.csv）；
    仅在 sensitivity 阶段获准并请求 --stage sensitivity 时才计算并写出。"""
    rows = _unweighted_20pp_rows()

    # 1) 仅放行 primary 阶段
    tr_primary = _build_trust_root_for_rows(tmp_path / "p_only", rows, ["primary"])
    out_primary = tmp_path / "out_primary"
    proc = subprocess.run(
        [
            sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
            "--real",
            "--root-digest", str(tr_primary["root_digest"]),
            "--release", str(tr_primary["release"]),
            "--manifest", str(tr_primary["manifest"]),
            "--input-root", str(tr_primary["input_dir"]),
            "--stage", "primary",
            "--out", str(out_primary),
        ],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_primary / "main_result.csv").exists()
    assert not (out_primary / "sensitivity_results.csv").exists(), (
        "仅放行 primary 时不应写出 sensitivity_results.csv"
    )
    comp = json.loads((out_primary / "_completion.json").read_text(encoding="utf-8"))
    assert "sensitivity_results.csv" not in comp["tables"]
    for csv_path in out_primary.glob("*.csv"):
        assert "sens_unweighted" not in csv_path.read_text(encoding="utf-8")

    # 函数级验证：stage="primary" 根本不计算 sensitivity
    res_p = run_full_analysis(_merge(rows), SPEC, stage="primary")
    assert res_p["sensitivity"] is None

    # 2) 放行 sensitivity 阶段并请求 --stage sensitivity 时正常计算并写出 5 行（含 20.0pp）
    tr_sens = _build_trust_root_for_rows(
        tmp_path / "s_ok", rows, ["primary", "secondary", "sensitivity"]
    )
    out_sens = tmp_path / "out_sens"
    proc_s = subprocess.run(
        [
            sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
            "--real",
            "--root-digest", str(tr_sens["root_digest"]),
            "--release", str(tr_sens["release"]),
            "--manifest", str(tr_sens["manifest"]),
            "--input-root", str(tr_sens["input_dir"]),
            "--stage", "sensitivity",
            "--out", str(out_sens),
        ],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env(),
    )
    assert proc_s.returncode == 0, proc_s.stderr
    sens_csv = out_sens / "sensitivity_results.csv"
    assert sens_csv.exists()
    df_sens = pd.read_csv(sens_csv)
    assert len(df_sens) == 5
    unw_row = df_sens[df_sens["quantity"] == "sens_unweighted"].iloc[0]
    assert unw_row["point_pp"] == pytest.approx(20.0, abs=1e-9)


# ---- 条目 3：未加权行 note 包含预注册第 63 行原话“不可推广到美国人群” --------

def test_final_03_sens_unweighted_note_states_not_generalizable_to_us_pop():
    """条目 3：docs/PREREG.md 第 63 行要求未加权版本标注“不可推广到美国人群”。"""
    res = run_full_analysis(_merge(_unweighted_20pp_rows()), SPEC)
    by_q = {it["quantity"]: it for it in res["sensitivity"]}
    note = by_q["sens_unweighted"]["note"]
    assert "不可推广到美国人群" in note, f"missing PREREG required phrase in note: {note!r}"
