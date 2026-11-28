"""p08 封存后修复第 1 次回归测试（对应 work/review-agy1/VERIFY_REPORT.md 第 1、2、3、4、6、8、9 条）。

全部使用纯合成数据与合成测试信任根；不接触任何真实 NHANES 数据。
每条测试对应报告一条：封存实现上先红，最小修复后转绿。
"""
from __future__ import annotations

import json
import math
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

from analysis.classify import inclusion_domain, unmedicated_mask
from analysis.design import Design, domain_ratio_mean
from analysis.estimate import (STATUS_OUT, STATUS_UNDEC, estimate_delta,
                               run_full_analysis)
from analysis.gate import sha256_file
from analysis.reporting import blank_templates, tables_from_results
from analysis.spec import load_spec
from analysis.synth import (make_frames, manifest_for_dir,
                            person_with_readings, write_synthetic_xpt)
from conftest import read_json, write_json

SPEC = load_spec()

CREATE_NO_WIN = (subprocess.CREATE_NO_WINDOW
                 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _person(seqn, ap, op, *, strata, psu, weight=1000.0, **kw):
    row = {
        "SEQN": float(seqn), "RIDAGEYR": 45.0, "RIDEXPRG": np.nan,
        "WTMEC2YR": float(weight), "SDMVPSU": float(psu),
        "SDMVSTRA": float(strata), "PEASCCT1": np.nan, "BPAOMNTS": 30.0,
        "BPQ020": 2.0, "BPQ040A": np.nan, "BPQ050A": np.nan,
        "BPXSY1": ap[0], "BPXDI1": ap[1], "BPXSY2": ap[2], "BPXDI2": ap[3],
        "BPXSY3": ap[4], "BPXDI3": ap[5],
        "BPXOSY1": op[0], "BPXODI1": op[1], "BPXOSY2": op[2],
        "BPXODI2": op[3], "BPXOSY3": op[4], "BPXODI3": op[5],
    }
    row.update(kw)
    return row


def _merge(rows):
    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")
    return merged


IMP = (100.0, 60.0, 145.0, 92.0, 141.0, 91.0)   # AP 参考阳性且规则阴性（漏判）
CLEAN = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)


def _zero_direction_rows():
    """核实报告第 2 条样本：200 人、4 层，每层 2 PSU。
    每层 PSU1 7 人 AP 漏判多 + 18 人干净；PSU2 3 人 AP 漏判多 + 22 人干净。
    不一致 40 人全部 y=+1：ap_plus 方向 8 个 PSU，ap_minus 方向 0 个 PSU。"""
    rng = np.random.default_rng(11)
    rows = []
    i = 0
    for h in range(4):
        st = 126 + h
        for _ in range(7):
            rows.append(_person(980000 + i, IMP, CLEAN, strata=st, psu=1))
            i += 1
        for _ in range(18):
            rows.append(_person(980000 + i, CLEAN, CLEAN, strata=st, psu=1))
            i += 1
        for _ in range(3):
            rows.append(_person(980000 + i, IMP, CLEAN, strata=st, psu=2))
            i += 1
        for _ in range(22):
            rows.append(_person(980000 + i, CLEAN, CLEAN, strata=st, psu=2))
            i += 1
    return rows


def _estimate_rows(rows):
    merged = _merge(rows)
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    return estimate_delta(design, merged, cls, final, SPEC)


# ---- 第 2 条：零支撑不一致方向也必须 -> undecidable --------------------------

def test_fix1_02_zero_support_direction_is_undecidable():
    """封存代码对 ap_minus 方向人数为 0 跳过 PSU 支撑检查，得出
    out_of_margin；预注册要求任一不一致方向 0/1 PSU 支撑即不可判定。"""
    res = _estimate_rows(_zero_direction_rows())
    assert res.disagree_n == 40
    assert res.direction_psu["ap_plus"] == 8
    assert res.direction_psu["ap_minus"] == 0
    assert res.status == STATUS_UNDEC
    assert res.decision == "undecidable"
    assert "direction_ap_minus_psu_support_0" in res.fail_reasons


def test_fix1_02_zero_disagreements_not_penalized():
    """正向对照：不一致人数为 0 时（两个方向都不存在）不做方向支撑判定，
    仍按行政门槛停止，不得冒出 direction_*_psu_support_0 原因。"""
    rng = np.random.default_rng(3)
    rows = [_person(981000 + i, CLEAN, CLEAN, strata=126 + i % 4,
                    psu=1 + (i // 4) % 2) for i in range(80)]
    res = _estimate_rows(rows)
    assert res.disagree_n == 0
    assert res.status == "admin_stop_below_40"
    assert not any(r.startswith("direction_") for r in res.fail_reasons)




def test_fix1_02_both_directions_weak_reasons_recorded():
    """复审第 2 条剩余缺口：disagree_n>0 且两方向 PSU 支撑都不足 2 时
    （各 1 人、各占 1 PSU），两个方向原因码都应记录（LOW）。"""
    rows = []
    # 一个 +1（AP 漏判）、一个 -1（OP 漏判），各在不同 PSU；共 60 人满足域
    rows.append(_person(986000, IMP, CLEAN, strata=126, psu=1))
    rows.append(_person(986001, CLEAN, IMP, strata=126, psu=2))
    for i in range(58):
        rows.append(_person(986002 + i, CLEAN, CLEAN, strata=127,
                            psu=1 + (i % 2)))
    res = _estimate_rows(rows)
    assert res.disagree_n == 2
    assert res.direction_psu["ap_plus"] == 1
    assert res.direction_psu["ap_minus"] == 1
    assert "direction_ap_plus_psu_support_1" in res.fail_reasons
    assert "direction_ap_minus_psu_support_1" in res.fail_reasons

def test_fix1_02_both_directions_present_ok():
    """正向对照：两方向都 >=2 PSU 时方向检查不拦截，确证判定照常。"""
    rng = np.random.default_rng(5)
    rows = []
    i = 0
    # 22 个 +1、22 个 -1 分散到 4 层 × 2 PSU（每方向 8 PSU），加 156 干净
    ys = [1] * 22 + [-1] * 22 + [0] * 156
    for y in ys:
        st = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        ap, op = (IMP, CLEAN) if y > 0 else (
            (CLEAN, IMP) if y < 0 else (CLEAN, CLEAN))
        rows.append(_person(982000 + i, ap, op, strata=st, psu=psu))
        i += 1
    res = _estimate_rows(rows)
    assert res.direction_psu["ap_plus"] >= 2
    assert res.direction_psu["ap_minus"] >= 2
    assert not any(r.startswith("direction_") for r in res.fail_reasons)


# ---- 第 3 条：未服药注记的三类计数限定在主域内 --------------------------------

def _unmed_note_rows():
    """190 名主域成人（183 未服药 + 5 现服药 + 2 无法确定）+ 10 名域外儿童
    （问卷为空）。4 层 × 2 PSU 放主域成人；儿童另起一层两 PSU。"""
    rows = []
    i = 0
    # 183 未服药：BPQ020=2
    for k in range(183):
        rows.append(_person(983000 + i, CLEAN, CLEAN,
                            strata=126 + (i % 4), psu=1 + ((i // 4) % 2),
                            BPQ020=2.0))
        i += 1
    # 5 现服药：BPQ050A=1（取 BPQ040A=1 且 BPQ050A=1）
    for k in range(5):
        rows.append(_person(983000 + i, CLEAN, CLEAN,
                            strata=126 + (i % 4), psu=1 + ((i // 4) % 2),
                            BPQ020=1.0, BPQ040A=1.0, BPQ050A=1.0))
        i += 1
    # 2 无法确定：BPQ020 空白
    for k in range(2):
        rows.append(_person(983000 + i, CLEAN, CLEAN,
                            strata=126 + (i % 4), psu=1 + ((i // 4) % 2),
                            BPQ020=np.nan))
        i += 1
    # 10 域外儿童：未成年，问卷空白
    for k in range(10):
        rows.append(_person(983000 + i, CLEAN, CLEAN,
                            strata=140, psu=1 + (k % 2),
                            RIDAGEYR=10.0, BPQ020=np.nan))
        i += 1
    return rows


def test_fix1_03_unmed_counts_restricted_to_main_domain():
    """封存代码把域外 10 名儿童计入'无法确定者'（12 人）；修复后主域内
    只有 2 名无法确定者，且 in_domain/on_med 也只数主域内的人。"""
    merged = _merge(_unmed_note_rows())
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    assert int(final.sum()) == 190
    res = run_full_analysis(merged, SPEC)
    counts = res["unmed_counts"]
    assert counts["in_domain"] == 183
    assert counts["on_med"] == 5
    assert counts["undetermined"] == 2
    by_q = {it["quantity"]: it for it in res["sensitivity"]}
    note = by_q["delta_unmedicated"]["note"]
    assert "无法确定者单列 2 人" in note
    assert by_q["delta_unmedicated"]["result"].domain_n == 183


# ---- 第 6 条：样本流计数 -------------------------------------------------------

def _flow_probe_rows():
    """核实报告第 6 条 5 条记录：
    合格成人 / 零权重成人 / 正权重儿童 / 仅一项 DBP=0 成人 /
    缺一项 SBP 且一项 DBP=0 成人。期望 [mec_total, adults,
    dbp_zero_excluded, final_domain] = [4,3,1,1]。"""
    rng = np.random.default_rng(5)
    rows = []
    rows.append(_person(984000, CLEAN, CLEAN, strata=126, psu=1))
    rows.append(_person(984001, CLEAN, CLEAN, strata=126, psu=2,
                        weight=0.0))
    rows.append(_person(984002, CLEAN, CLEAN, strata=126, psu=2,
                        RIDAGEYR=10.0))
    # 仅一项舒张压为零的成人：AP 第 1 槽 DBP=0
    rows.append(_person(984003, (110.0, 0.0, 112.0, 72.0, 108.0, 71.0),
                        CLEAN, strata=127, psu=1))
    # 缺一项 SBP 且一项 DBP=0：即使允许零值也因缺读数退出
    rows.append(_person(984004, (np.nan, 0.0, 112.0, 72.0, 108.0, 71.0),
                        CLEAN, strata=127, psu=2))
    return rows


def test_fix1_06_sample_flow_counts():
    merged = _merge(_flow_probe_rows())
    final, flow, _masks, cls = inclusion_domain(merged, SPEC)
    got = [flow["mec_total"], flow["adults"], flow["dbp_zero_excluded"],
           flow["final_domain"]]
    assert got == [4, 3, 1, 1], got


def test_fix1_06_sample_flow_dbp_zero_is_difference_of_domains():
    """'仅因舒张压为零排除' = 允许 DBP=0 与要求 DBP>0 两个完整读数域人数
    之差；缺读数且 DBP=0 的人不归入此项。"""
    merged = _merge(_flow_probe_rows())
    _final, flow, masks, cls = inclusion_domain(merged, SPEC)
    # 缺 SBP 且 DBP=0 的记录不算'仅因零值排除'
    assert flow["dbp_zero_excluded"] == 1
    # 成人∩正权∩设计 ∩（其余 11 槽完整 且 至少一个 DBP=0）恰为 984003 一人
    assert flow["complete_readings"] == 1  # 只有合格成人进入 final 前


def test_fix1_06_dbp_zero_not_counted_when_other_slot_out_of_range():
    """复审反例：一槽 DBP=0、另一槽 DBP 为有限越界值（301 或 -1）时，
    即使允许零值该人其余读数也不全合格，"仅因零舒张压排除"应计 0。
    修复前 `(dbp_ok | has_dbp0)` 在任一槽为零时放过了其他槽的越界值。"""
    for bad in (301.0, -1.0):
        rows = [_person(985000, CLEAN, CLEAN, strata=126, psu=1)]
        # AP 第 1 槽 DBP=0，AP 第 2 槽 DBP=bad（有限越界）
        ap = (110.0, 0.0, 112.0, bad, 108.0, 71.0)
        rows.append(_person(985001, ap, CLEAN, strata=126, psu=2))
        merged = _merge(rows)
        final, flow, _masks, _cls = inclusion_domain(merged, SPEC)
        assert flow["final_domain"] == 1, (bad, flow)  # 只剩合格成人
        assert flow["dbp_zero_excluded"] == 0, (bad, flow)


# ---- 第 8 条：域外 NaN 权重不污染域估计 ----------------------------------------

def _design_df(strata, psu, w):
    return pd.DataFrame({
        "SDMVSTRA": np.asarray(strata, dtype=float),
        "SDMVPSU": np.asarray(psu, dtype=float),
        "WTMEC2YR": np.asarray(w, dtype=float)})


def test_fix1_08_nan_weight_outside_domain_does_not_poison():
    """4 条域内 + 1 条域外：域外 w=NaN 时点估计/方差/端点仍为有限值，
    与域外 w=0 时相同（point=50pp、var=0.125）；域外 PSU 仍贡献方差。"""
    strata = [1, 1, 2, 2, 3]
    psu = [1, 2, 1, 2, 1]
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    dom = np.array([True, True, True, True, False])

    df0 = _design_df(strata, psu, [1, 1, 1, 1, 0])
    est0 = domain_ratio_mean(Design.build(df0, SPEC), y, dom, SPEC)
    assert est0.ok and est0.point == pytest.approx(0.5)
    assert est0.variance == pytest.approx(0.125, abs=1e-12)

    dfn = _design_df(strata, psu, [1, 1, 1, 1, np.nan])
    estn = domain_ratio_mean(Design.build(dfn, SPEC), y, dom, SPEC)
    assert estn.ok, estn.fail_reasons
    assert estn.point == pytest.approx(0.5)
    assert estn.point_pp == pytest.approx(50.0)
    assert estn.variance == pytest.approx(0.125, abs=1e-12)
    assert estn.L == pytest.approx(est0.L)
    assert estn.U == pytest.approx(est0.U)
    assert np.isfinite(estn.se) and np.isfinite(estn.L) and np.isfinite(estn.U)


# ---- 第 9 条：模板与输出行集一致；失败表只收真失败 -------------------------------

def test_fix1_09_blank_template_row_sets_match_outputs(tmp_path, synth_frames):
    """空白模板与实际输出用同一份分表行定义：样本流、次要表、敏感性表、
    顺序分层表的行集合精确相等。"""
    from analysis.loader import load_input_frames
    merged = load_input_frames(None, spec=SPEC, mode="synthetic",
                               synthetic_frames=synth_frames)
    results = run_full_analysis(merged, SPEC)
    tables, _meta = tables_from_results(results, SPEC, synthetic=True)
    blank = blank_templates(SPEC, tmp_path / "blank")

    def rows_of(df, key):
        return set(df[key].dropna().astype(str))

    flow_res = tables["sample_flow_synthetic.csv"]
    flow_blk = pd.read_csv(blank / "sample_flow_blank.csv")
    assert rows_of(flow_res, "stage") == rows_of(flow_blk, "stage")

    sec_res = tables["secondary_results_synthetic.csv"]
    sec_blk = pd.read_csv(blank / "secondary_results_blank.csv")
    assert rows_of(sec_res, "quantity") == rows_of(sec_blk, "quantity")

    sens_res = tables["sensitivity_results_synthetic.csv"]
    sens_blk = pd.read_csv(blank / "sensitivity_results_blank.csv")
    assert rows_of(sens_res, "quantity") == rows_of(sens_blk, "quantity")

    ord_res = tables["order_strata_synthetic.csv"]
    ord_blk = pd.read_csv(blank / "order_strata_blank.csv")
    assert rows_of(ord_res, "order") == rows_of(ord_blk, "order")


def _straddling_rows(sign=1):
    """两方向各 >=2 PSU、区间跨界 -> insufficient（无失败原因）。"""
    rows = []
    i = 0
    for st in range(126, 130):
        for y in ([sign] * 6 + [-sign] * 5 + [0] * 14):
            ap, op = ((IMP, CLEAN) if y > 0 else
                      (CLEAN, IMP) if y < 0 else (CLEAN, CLEAN))
            rows.append(_person(985000 + i, ap, op, strata=st, psu=1))
            i += 1
        for _ in range(25):
            rows.append(_person(985000 + i, CLEAN, CLEAN, strata=st, psu=2))
            i += 1
    return rows


def _out_of_margin_rows():
    """单方向大净差且两方向 PSU 充足 -> out_of_margin（无失败原因）。
    40 个 +1、5 个 -1 分散到 4 层 × 2 PSU（每方向 8 PSU），155 干净。"""
    rows = []
    ys = [1] * 40 + [-1] * 5 + [0] * 155
    for i, y in enumerate(ys):
        st = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        ap, op = ((IMP, CLEAN) if y > 0 else
                  (CLEAN, IMP) if y < 0 else (CLEAN, CLEAN))
        rows.append(_person(986000 + i, ap, op, strata=st, psu=psu))
    return rows


def test_fix1_09_failure_table_excludes_clean_decisions():
    """out_of_margin / insufficient 且原因为空的确证性结论不进失败表；
    count_only 诊断行也不进失败表。"""
    for rows, want_status in [(_out_of_margin_rows(), "out_of_margin"),
                              (_straddling_rows(+1), "insufficient")]:
        merged = _merge(rows)
        results = run_full_analysis(merged, SPEC)
        assert results["main"].status == want_status
        assert results["main"].fail_reasons == []
        tables, _ = tables_from_results(results, SPEC, synthetic=True)
        fs = tables["failure_status_synthetic.csv"]
        scopes = set(fs["scope"]) if len(fs) else set()
        assert "main" not in scopes
        assert not (fs["quantity"].astype(str)
                    .str.startswith("discordant_")).any()


def test_fix1_09_failure_table_keeps_real_failures():
    """正向对照：真失败/停止条目仍入失败表（行政停止的主行）。"""
    merged = _merge(_unmed_note_rows())   # 0 不一致 -> admin_stop
    results = run_full_analysis(merged, SPEC)
    assert results["main"].status == "admin_stop_below_40"
    tables, _ = tables_from_results(results, SPEC, synthetic=True)
    fs = tables["failure_status_synthetic.csv"]
    main_rows = fs[fs["scope"] == "main"]
    assert len(main_rows) == 1
    assert main_rows.iloc[0]["status"] == "admin_stop_below_40"
    assert "disagreements_below_admin" in main_rows.iloc[0]["reasons"]


# ---- 第 4 条：获准文件集合与依赖版本集完整登记 -------------------------------

def test_fix1_04_code_file_set_includes_spec_tests_and_generator():
    """合同要求的代码集合应含 spec.json/spec.py/入口清单/清单生成器/
    全部测试及辅助文件——不只是 10 个模块 .py。"""
    req = set(SPEC["required_code_files"])
    must = {
        "analysis/spec.json", "analysis/spec.py",
        "analysis/entry_points.json", "analysis/make_required_tests.py",
        "analysis/tests/conftest.py",
    }
    assert must <= req, must - req
    for tf in (ROOT / "analysis" / "tests").glob("test_*.py"):
        assert f"analysis/tests/{tf.name}" in req, tf.name


def test_fix1_04_dep_versions_include_pytest():
    """依赖版本集须含 pytest 版本（合同：核对实际关键依赖）。"""
    from analysis.cli import _dep_versions
    deps = _dep_versions()
    assert "pytest" in deps
    import pytest as _pytest
    assert deps["pytest"] == _pytest.__version__
    for name in ["python", "numpy", "pandas", "scipy", "pyreadstat"]:
        assert name in deps


def test_fix1_04_precheck_passes_with_full_registration(trust_root):
    """按合同完整登记（spec+测试+pytest）时预检通过。"""
    from analysis import gate as G
    g = G.request_grant(
        root_digest_file=trust_root["root_digest"],
        release_file=trust_root["release"], stage="primary",
        code_files=[{"relpath": r, "path": ROOT / r}
                    for r in SPEC["required_code_files"]],
        dep_versions=read_json(trust_root["release"])
        ["approved_dep_versions"])
    assert g.mode == "real"


def test_fix1_04_extra_or_missing_file_rejected(trust_root):
    """获准集合多一个或少一个文件都被拒（E_CODE_SET）。"""
    from analysis import gate as G
    kw = dict(root_digest_file=trust_root["root_digest"],
              release_file=trust_root["release"], stage="primary")
    kw["code_files"] = [{"relpath": r, "path": ROOT / r}
                        for r in SPEC["required_code_files"]][:-1]
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_CODE_SET


def test_fix1_04_dep_version_mismatch_rejected(trust_root):
    """依赖版本与记录不符被拒（E_DEP_VERSION）。"""
    from analysis import gate as G
    deps = dict(read_json(trust_root["release"])["approved_dep_versions"])
    deps["pytest"] = "0.0.0"
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(
            root_digest_file=trust_root["root_digest"],
            release_file=trust_root["release"], stage="primary",
            code_files=[{"relpath": r, "path": ROOT / r}
                        for r in SPEC["required_code_files"]],
            dep_versions=deps)
    assert e.value.code == G.E_DEP_VERSION

