"""p08-bp 第 3 轮返工回归测试（对应 TASK_R3.md 第 1–3、6–7 项）。

先在现代码上运行确认失败（RED），再实施修复并全部转绿（GREEN）。
全部使用纯合成数据与手算数值，绝不触碰任何真实 NHANES 数据。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import inclusion_domain
from analysis.design import Design
from analysis.estimate import STATUS_UNDEC, run_full_analysis
from analysis.reliability import (
    PRESENTATION_PRESENT,
    PRESENTATION_REVIEW,
    PRESENTATION_SUPPRESS,
    classify_nchs_presentation,
    estimate_reliability,
    evaluate_proportion_reliability,
)
from analysis.spec import load_spec
from analysis.synth import make_frames

SPEC = load_spec()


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


# ---- Item 1 (HIGH): 极端比例遇子组 df=0（全设计无单 PSU 层）-> statistical_review ----

def test_r3_1_extreme_proportion_subgroup_df0_uses_n_and_statistical_review():
    """TASK_R3 第 1 项：全设计 1 层 2 PSU（无单 PSU 层）；PSU 1 有 100 人全部 AP 参考阳性且漏判；
    PSU 2 有 1 名参考阴性者。条件比例 missed_given_refpos_ap 是 n=events=100, df=0，
    按 NCHS 极端比例规则应采用 n=100，KG 区间约 [0.96378331, 1.0]，判 statistical_review。"""
    ref_pos_missed = (100.0, 60.0, 145.0, 92.0, 145.0, 92.0)  # 未触发、参考阳性 -> missed=True
    ref_neg_clean = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)   # 参考阴性

    rows = [
        _person(930000 + i, ref_pos_missed, ref_neg_clean, strata=126, psu=1)
        for i in range(100)
    ]
    rows.append(_person(930100, ref_neg_clean, ref_neg_clean, strata=126, psu=2))

    merged = _merge(rows)
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    rel_rows = estimate_reliability(design, merged, cls, final, SPEC)
    by_q = {r["quantity"]: r for r in rel_rows}

    sub = by_q["missed_given_refpos_ap"]
    assert sub["n"] == 100
    assert sub["events"] == 100
    assert sub["df"] == 0
    assert sub["p"] == pytest.approx(1.0, abs=1e-12)
    assert sub["n_eff"] == pytest.approx(100.0, abs=1e-12)
    assert sub["n_eff_df_adjusted"] == pytest.approx(100.0, abs=1e-12)
    assert sub["kg_lower"] == pytest.approx(0.96378331, abs=1e-7)
    assert sub["kg_upper"] == pytest.approx(1.0, abs=1e-12)
    assert sub["presentation"] == PRESENTATION_REVIEW
    assert math.isnan(sub["rel_width_complement_pct"])


# ---- Item 2 (MEDIUM): 单 PSU 层时敏感性表必须保留全部 5 行含 sens_unweighted ----

def test_r3_2_sensitivity_always_has_5_rows_including_sens_unweighted():
    """TASK_R3 第 2 项：任何情况下（含单 PSU 层输入）敏感性表必须输出全部 5 行，含 sens_unweighted。"""
    imp = (100.0, 60.0, 145.0, 92.0, 141.0, 91.0)
    clean = (100.0, 60.0, 110.0, 70.0, 112.0, 68.0)

    rows = []
    for i in range(60):
        st_h = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        ap, op = (imp, clean) if (i % 2 == 0) else (clean, imp)
        rows.append(_person(940000 + i, ap, op, strata=st_h, psu=psu))
    # 加入单 PSU 层
    rows.append(_person(940999, clean, clean, strata=199, psu=1))

    res = run_full_analysis(_merge(rows), SPEC)
    sens_names = [it["quantity"] for it in res["sensitivity"]]
    assert sens_names == [
        "delta_unmedicated",
        "delta_within_1440",
        "sens_trigger_140_90",
        "sens_classify_ref_130_80",
        "sens_unweighted",
    ]
    for it in res["sensitivity"]:
        assert it["result"].status == STATUS_UNDEC
        assert "singleton_stratum_in_design" in it["result"].fail_reasons


# ---- Item 3 (MEDIUM): 可靠性测试区分两类错误（n<30 vs n_e/n_e*） ----

def test_r3_3_min_n30_and_unadjusted_n_eff_for_classification():
    """TASK_R3 第 3 项：
    1) n=29, events=28, DEFF=1, df=15 -> suppress（撤掉 <30 门槛会变 present）；
    2) n=100, p=0.9, n_e=30, df=15 -> present（误用 n_e*≈25.999 分类会变 suppress）。"""
    # Case 3a: n=29, events=28, DEFF=1, df=15
    p1 = 28.0 / 29.0
    var1 = p1 * (1.0 - p1) / 29.0
    r1 = evaluate_proportion_reliability(
        n=29, events=28, p=p1, var=var1, df=15, spec=SPEC
    )
    assert r1["deff"] == pytest.approx(1.0, abs=1e-12)
    assert r1["abs_width"] < 0.30
    assert r1["rel_width_pct"] <= 130.0
    assert r1["presentation"] == PRESENTATION_SUPPRESS

    # Case 3b: n=100, events=90, p=0.9, n_eff=30 (DEFF=100/30), df=15 -> n_eff_df_adjusted ≈ 25.999
    p2 = 0.9
    deff2 = 100.0 / 30.0
    var2 = deff2 * p2 * (1.0 - p2) / 100.0
    r2 = evaluate_proportion_reliability(
        n=100, events=90, p=p2, var=var2, df=15, spec=SPEC
    )
    assert r2["n_eff"] == pytest.approx(30.0, abs=1e-12)
    assert r2["n_eff_df_adjusted"] < 30.0
    assert r2["n_eff_df_adjusted"] == pytest.approx(25.999, abs=0.01)
    assert r2["presentation"] == PRESENTATION_PRESENT


# ---- Item 6 (LOW): 极端比例按整数 events 判定 + 浮点权重下补比例相对宽度留空 ----

def test_r3_6_extreme_proportion_integer_events_and_empty_complement_rel_width():
    """TASK_R3 第 6 项复现：100 条记录、权重 1.1+(i%11)/10、10 层各 2 PSU、66 人全部漏判，
    按整数 events==n 判定极端比例，补比例相对宽度必须留空（NaN），绝不报 ~4.9e16%。"""
    ref_pos_missed = (100.0, 60.0, 145.0, 92.0, 145.0, 92.0)
    ref_neg_clean = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)

    rows = []
    for i in range(100):
        st_h = 126 + (i % 10)
        psu = 1 + ((i // 10) % 2)
        w = 1.1 + (i % 11) / 10.0
        # 66 人分散在 100 条记录中，触发浮点加总顺序 1 ULP 误差（t_y/t_d ≈ 1 - 1.1e-16）
        ap = ref_pos_missed if (i % 3 != 0 and i < 99) else ref_neg_clean
        rows.append(_person(950000 + i, ap, ref_neg_clean, strata=st_h, psu=psu, weight=w))

    merged = _merge(rows)
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    rel_rows = estimate_reliability(design, merged, cls, final, SPEC)
    by_q = {r["quantity"]: r for r in rel_rows}

    sub = by_q["missed_given_refpos_ap"]
    assert sub["n"] == 66
    assert sub["events"] == 66
    assert math.isnan(sub["rel_width_complement_pct"]), sub["rel_width_complement_pct"]
    assert sub["kg_upper"] == pytest.approx(1.0, abs=1e-12)
    assert sub["presentation"] == PRESENTATION_REVIEW

    # events == 0 时同样：rel_width_pct 与 rel_width_complement_pct 均留空（NaN）
    r0 = evaluate_proportion_reliability(
        n=100, events=0, p=0.0, var=0.0, df=15, spec=SPEC
    )
    assert math.isnan(r0["rel_width_pct"])
    assert math.isnan(r0["rel_width_complement_pct"])


# ---- Item 7 (LOW): abs_width == 0 不得自动判 present ----

def test_r3_7_zero_abs_width_never_present():
    """TASK_R3 第 7 项：呈现分类遇 abs_width == 0 不得自动判 present（原文条件是 0 < 宽度 <= 0.05）。"""
    assert classify_nchs_presentation(
        n=100, events=50, p=0.5, n_eff=100.0, df=15,
        abs_width=0.0, rel_width_pct=0.0, spec=SPEC,
    ) == PRESENTATION_SUPPRESS
    assert classify_nchs_presentation(
        n=100, events=50, p=0.5, n_eff=100.0, df=15,
        abs_width=-0.01, rel_width_pct=0.0, spec=SPEC,
    ) == PRESENTATION_SUPPRESS
