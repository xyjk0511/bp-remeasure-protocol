"""NCHS 比例呈现标准与 Korn–Graubard 区间测试（任务书 R2）。

覆盖任务书规定的全部 9 条测试 + 自由度调整校验 + 表格列与空白模板校验。
全部采用确定性手算数字或确定性合成数据。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as _stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import inclusion_domain
from analysis.design import Design
from analysis.estimate import run_full_analysis
from analysis.reliability import (
    PRESENTATION_PRESENT,
    PRESENTATION_REVIEW,
    PRESENTATION_SUPPRESS,
    classify_nchs_presentation,
    estimate_reliability,
    evaluate_proportion_reliability,
    korn_graubard_ci,
)
from analysis.reporting import blank_templates, tables_from_results
from analysis.spec import load_spec
from analysis.synth import make_frames

SPEC = load_spec()


def _det_person(seqn, ap, op, *, strata, psu, weight=1000.0):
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


def test_kg_matches_clopper_pearson_when_deff_one_and_large_df():
    """R2 测试 1：DEFF=1 且自由度很大时，与 scipy.stats.beta 的 Clopper–Pearson 一致。"""
    n, events = 100, 25
    p = events / n
    var = p * (1.0 - p) / n  # DEFF = 1.0

    # 普通 Clopper–Pearson 95% 区间（Beta 分位数）
    cp_lo = float(_stats.beta.ppf(0.025, events, n - events + 1))
    cp_hi = float(_stats.beta.ppf(0.975, events + 1, n - events))

    # df = n - 1 -> t 比值恰为 1，n_e* = n
    r_exact = evaluate_proportion_reliability(n, events, p, var, df=n - 1, spec=SPEC)
    assert r_exact["deff"] == pytest.approx(1.0, abs=1e-12)
    assert r_exact["n_eff"] == pytest.approx(float(n), abs=1e-12)
    assert r_exact["n_eff_df_adjusted"] == pytest.approx(float(n), abs=1e-12)
    assert r_exact["kg_lower"] == pytest.approx(cp_lo, abs=1e-10)
    assert r_exact["kg_upper"] == pytest.approx(cp_hi, abs=1e-10)

    # df 极大（100000）：(t_{99}/t_{100000})^2 > 1，截断到 n -> 与 Clopper–Pearson 精确一致
    r_large_df = evaluate_proportion_reliability(n, events, p, var, df=100000, spec=SPEC)
    assert r_large_df["n_eff_df_adjusted"] == pytest.approx(float(n), abs=1e-12)
    assert r_large_df["kg_lower"] == pytest.approx(cp_lo, abs=1e-10)
    assert r_large_df["kg_upper"] == pytest.approx(cp_hi, abs=1e-10)


def test_kg_df_adjustment_reduces_n_eff_and_widens_ci():
    """自由度较小时（df < n-1 且 DEFF > 1），自由度调整缩小 n_e* 并展宽区间。"""
    n, events, df = 200, 60, 10
    p = events / n
    deff = 2.0
    var = deff * p * (1.0 - p) / n
    t_ratio_sq = (
        float(_stats.t.ppf(0.975, n - 1)) / float(_stats.t.ppf(0.975, df))
    ) ** 2
    expected_n_star = (n / deff) * t_ratio_sq
    assert expected_n_star < n / deff

    res = evaluate_proportion_reliability(n, events, p, var, df=df, spec=SPEC)
    assert res["n_eff"] == pytest.approx(100.0, abs=1e-12)
    assert res["n_eff_df_adjusted"] == pytest.approx(expected_n_star, rel=1e-9)

    # 未做自由度调整的区间宽度严格小于调整后的宽度
    lo_unadj, hi_unadj = korn_graubard_ci(p, res["n_eff"], alpha=0.05)
    assert res["abs_width"] > (hi_unadj - lo_unadj) + 0.01


def test_zero_events_uses_n_and_flags_statistical_review():
    """R2 测试 2：events=0（及其补 events=n）时改用 n，判定为 statistical_review。"""
    # events = 0, n = 100 -> 上界 1 - 0.025^(1/100) ≈ 0.0362 <= 0.05
    r0 = evaluate_proportion_reliability(
        n=100, events=0, p=0.0, var=0.0, df=15, spec=SPEC
    )
    assert math.isnan(r0["deff"])
    assert r0["n_eff"] == 100.0
    assert r0["n_eff_df_adjusted"] == 100.0
    assert r0["kg_lower"] == 0.0
    expected_hi = 1.0 - (0.025 ** (1.0 / 100.0))
    assert r0["kg_upper"] == pytest.approx(expected_hi, abs=1e-12)
    assert r0["abs_width"] <= 0.05
    assert r0["presentation"] == PRESENTATION_REVIEW
    assert r0["complement_unreliable"] is False

    # events = n (补事件), n = 100 -> 同样改用 n 且 statistical_review
    rn = evaluate_proportion_reliability(
        n=100, events=100, p=1.0, var=0.0, df=15, spec=SPEC
    )
    assert math.isnan(rn["deff"])
    assert rn["n_eff"] == 100.0
    assert rn["n_eff_df_adjusted"] == 100.0
    assert rn["kg_upper"] == 1.0
    assert rn["presentation"] == PRESENTATION_REVIEW

    # events = n, n = 50 -> 0.05 < abs_width (~0.0711) < 0.30 且 rel_width <= 130%，
    # 按 NCHS sr02-175 正文第 2/3/5 页仍应标 statistical_review
    rn50 = evaluate_proportion_reliability(
        n=50, events=50, p=1.0, var=0.0, df=15, spec=SPEC
    )
    assert 0.05 < rn50["abs_width"] < 0.30
    assert rn50["presentation"] == PRESENTATION_REVIEW


def test_sample_size_below_30_suppressed():
    """R2 测试 3：n < 30 或 n_eff < 30 → suppress。"""
    # n = 29 < 30
    p = 15 / 29
    r1 = evaluate_proportion_reliability(
        n=29, events=15, p=p, var=p * (1.0 - p) / 29, df=15, spec=SPEC
    )
    assert r1["presentation"] == PRESENTATION_SUPPRESS

    # n = 60 >= 30 但 DEFF = 2.5 -> n_eff = 24 < 30 -> suppress
    p2 = 0.5
    var2 = 2.5 * p2 * (1.0 - p2) / 60
    r2 = evaluate_proportion_reliability(
        n=60, events=30, p=p2, var=var2, df=15, spec=SPEC
    )
    assert r2["n_eff"] == pytest.approx(24.0, abs=1e-12)
    assert r2["presentation"] == PRESENTATION_SUPPRESS


def test_abs_width_ge_030_suppressed():
    """R2 测试 4：绝对宽度 >= 0.30 → suppress（含精确等于 0.30 边界）。"""
    # 完整计算用例：n=50, n_eff=35 >= 30, df=10, p=0.5 -> abs_width > 0.30 -> suppress
    p = 0.5
    var = (50.0 / 35.0) * p * (1.0 - p) / 50.0
    r = evaluate_proportion_reliability(
        n=50, events=25, p=p, var=var, df=10, spec=SPEC
    )
    assert r["n_eff"] >= 30.0
    assert r["abs_width"] >= 0.30
    assert r["presentation"] == PRESENTATION_SUPPRESS

    # 精确边界：abs_width == 0.30 必须 suppress（>= 0.30），0.2999 则 present
    assert classify_nchs_presentation(
        n=100, events=50, p=0.5, n_eff=100.0, df=15,
        abs_width=0.30, rel_width_pct=60.0, spec=SPEC,
    ) == PRESENTATION_SUPPRESS
    assert classify_nchs_presentation(
        n=100, events=50, p=0.5, n_eff=100.0, df=15,
        abs_width=0.2999, rel_width_pct=59.98, spec=SPEC,
    ) == PRESENTATION_PRESENT


def test_medium_abs_width_relative_width_130_rule():
    """R2 测试 5：0.05 < abs_width < 0.30 时，rel_width > 130% → suppress；
    <= 130% 且 df >= 8 → present（含精确 130% 边界）。"""
    # 完整计算：rel_width > 130% -> suppress（类似 NCHS Table I NHB elevated）
    r_sup = evaluate_proportion_reliability(
        n=447, events=9, p=0.020, var=0.0117 ** 2, df=13, spec=SPEC
    )
    assert 0.05 < r_sup["abs_width"] < 0.30
    assert r_sup["rel_width_pct"] > 130.0
    assert r_sup["presentation"] == PRESENTATION_SUPPRESS

    # 完整计算：rel_width <= 130% 且 df >= 8 -> present
    p_ok = 0.30
    r_ok = evaluate_proportion_reliability(
        n=200, events=60, p=p_ok, var=1.5 * p_ok * (1.0 - p_ok) / 200.0,
        df=12, spec=SPEC
    )
    assert 0.05 < r_ok["abs_width"] < 0.30
    assert r_ok["rel_width_pct"] <= 130.0
    assert r_ok["presentation"] == PRESENTATION_PRESENT

    # 精确 130% 边界测试（保护 > 130% 与 <= 130%）
    assert classify_nchs_presentation(
        n=200, events=20, p=0.10, n_eff=150.0, df=12,
        abs_width=0.13, rel_width_pct=130.0, spec=SPEC,
    ) == PRESENTATION_PRESENT
    assert classify_nchs_presentation(
        n=200, events=20, p=0.10, n_eff=150.0, df=12,
        abs_width=0.1301, rel_width_pct=130.1, spec=SPEC,
    ) == PRESENTATION_SUPPRESS


def test_df_below_8_flags_statistical_review():
    """R2 测试 6：df < 8 → statistical_review；df == 8 → present。"""
    p = 0.40
    var = p * (1.0 - p) / 200.0
    r7 = evaluate_proportion_reliability(
        n=200, events=80, p=p, var=var, df=7, spec=SPEC
    )
    assert r7["presentation"] == PRESENTATION_REVIEW

    r8 = evaluate_proportion_reliability(
        n=200, events=80, p=p, var=var, df=8, spec=SPEC
    )
    assert r8["presentation"] == PRESENTATION_PRESENT


def test_effective_sample_size_capped_at_n():
    """R2 测试 7：有效样本量大于 n（DEFF < 1）时被截到 n。"""
    n, events = 100, 50
    p = 0.5
    var = 0.5 * p * (1.0 - p) / n  # DEFF = 0.5 -> n / DEFF = 200 > 100
    r = evaluate_proportion_reliability(
        n=n, events=events, p=p, var=var, df=15, spec=SPEC
    )
    assert r["deff"] == pytest.approx(0.5, abs=1e-12)
    assert r["n_eff"] == float(n)
    assert r["n_eff_df_adjusted"] == float(n)


def test_complement_unreliable_flag():
    """R2 测试 8：比例可呈现而补比例不可呈现 → complement_unreliable 为真。"""
    # 参考 NCHS Series 2 No. 175 Table I NHB normal/borderline:
    # p=0.98 可呈现（rel_width ≈ 6.2% <= 130%），补比例 0.02 不可呈现（rel_width ≈ 305% > 130%）
    r = evaluate_proportion_reliability(
        n=447, events=438, p=0.980, var=0.0117 ** 2, df=13, spec=SPEC
    )
    assert r["presentation"] == PRESENTATION_PRESENT
    assert r["rel_width_pct"] <= 130.0
    assert r["rel_width_complement_pct"] > 130.0
    assert r["complement_unreliable"] is True

    # 对称比例 p=0.50 可呈现且补比例也可呈现 -> False
    r_sym = evaluate_proportion_reliability(
        n=200, events=100, p=0.50, var=0.25 / 200.0, df=15, spec=SPEC
    )
    assert r_sym["presentation"] == PRESENTATION_PRESENT
    assert r_sym["complement_unreliable"] is False


def test_subgroup_df_uses_subgroup_psus_and_strata():
    """R2 测试 9：子组只出现在部分 PSU 时，df 按子组实际 PSU 与层计算，不用全设计 df。"""
    # 全设计：10 层 × 2 PSU（全设计 df = 20 - 10 = 10），每 PSU 20 人共 400 人。
    # 仅前 5 层（strata 126..130，10 个 PSU，子组 df = 10 - 5 = 5 < 8）出现 AP 参考阳性：
    # 每 PSU 内混合漏判（missed）与规则阳性（ref_pos 且未漏判），使子组 n=200、n_eff>=30。
    ref_pos_missed = (100.0, 60.0, 145.0, 92.0, 145.0, 92.0)   # 未触发、参考阳性 -> missed=True
    ref_pos_caught = (150.0, 95.0, 145.0, 92.0, 145.0, 92.0)   # 触发、规则阳性、参考阳性 -> missed=False
    ref_neg_clean = (110.0, 70.0, 110.0, 70.0, 110.0, 70.0)    # 参考阴性

    rows = []
    seqn = 910000
    for st in range(126, 136):       # 10 层
        for psu in (1, 2):           # 每层 2 PSU -> 全设计 df = 10
            for j in range(20):
                if st < 131:
                    # 前 5 层全为 AP 参考阳性：PSU 1 漏判比例 30%，PSU 2 漏判比例 40%
                    n_miss = 6 if psu == 1 else 8
                    ap = ref_pos_missed if j < n_miss else ref_pos_caught
                else:
                    ap = ref_neg_clean
                rows.append(_det_person(seqn, ap, ref_neg_clean, strata=st, psu=psu))
                seqn += 1

    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")

    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    rel_rows = estimate_reliability(design, merged, cls, final, SPEC)
    by_q = {r["quantity"]: r for r in rel_rows}

    # 全域比例 df 应为全设计 10（20 PSU - 10 层）
    assert by_q["refpos_rate_ap"]["df"] == 10
    assert by_q["refpos_rate_ap"]["n"] == 400

    # 子组条件比例 missed_given_refpos_ap 仅出现在前 5 层（10 PSU - 5 层 -> df = 5）
    sub = by_q["missed_given_refpos_ap"]
    assert sub["n"] == 200
    assert sub["df"] == 5
    assert sub["presentation"] == PRESENTATION_REVIEW


def test_reliability_table_columns_and_blank_template(tmp_path, synth_frames):
    """验证 reliability 表固定 16 列（不含 Δ，写死预期列名不引用实现常量）及空白模板同步更新。"""
    from analysis.loader import load_input_frames

    expected_cols = [
        "quantity",
        "n",
        "events",
        "p",
        "se",
        "deff",
        "n_eff",
        "df",
        "n_eff_df_adjusted",
        "kg_lower",
        "kg_upper",
        "abs_width",
        "rel_width_pct",
        "rel_width_complement_pct",
        "presentation",
        "complement_unreliable",
    ]
    merged = load_input_frames(
        None, spec=SPEC, mode="synthetic", synthetic_frames=synth_frames
    )
    results = run_full_analysis(merged, SPEC)
    assert len(results["reliability"]) == 8
    quantities = [r["quantity"] for r in results["reliability"]]
    assert quantities == SPEC["reliability"]["proportion_quantities"]
    assert all("delta" not in q for q in quantities)

    # 正式模式表：严格 16 列
    tables_formal, _ = tables_from_results(results, SPEC, synthetic=False)
    df_formal = tables_formal["reliability_report.csv"]
    assert list(df_formal.columns) == expected_cols

    # 合成模式表：16 列 + synthetic_data 标记列
    tables_syn, _ = tables_from_results(results, SPEC, synthetic=True)
    df_syn = tables_syn["reliability_report_synthetic.csv"]
    assert list(df_syn.columns) == expected_cols + ["synthetic_data"]
    assert bool(df_syn["synthetic_data"].all())

    # 空白模板：严格 16 列
    blank_dir = blank_templates(SPEC, tmp_path / "blank")
    df_blank = pd.read_csv(blank_dir / "reliability_report_blank.csv")
    assert list(df_blank.columns) == expected_cols
    assert list(df_blank["quantity"]) == SPEC["reliability"]["proportion_quantities"]
