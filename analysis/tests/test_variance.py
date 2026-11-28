"""Taylor 线性化方差的独立验证（任务书第 3 条）。

两个可手算的小设计（手算过程写在 docstring 与注释里，数值写死），
加一个"域外 PSU 仍贡献方差"的用例。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.design import Design, domain_ratio_mean
from analysis.spec import load_spec

SPEC = load_spec()


def _design_df(strata, psu, w):
    return pd.DataFrame({
        "SDMVSTRA": np.asarray(strata, dtype=float),
        "SDMVPSU": np.asarray(psu, dtype=float),
        "WTMEC2YR": np.asarray(w, dtype=float)})


def test_handcalc_two_strata_two_psu_each():
    """手算设计 A：2 层、每层 2 PSU、每 PSU 1 人、w=1 全员在域。

    y = [0, 1, 0, 1]；d 全为 1。r = 2/4 = 0.5。
    层1: u1=w(0-0.5)=-0.5, u2=0.5 → mean0 → dev²=0.5 → ×2/(2-1)=1.0
    层2: 同理贡献 1.0。Var(r) = (1.0+1.0)/4² = 2/16 = 0.125。
    SE = sqrt(0.125) ≈ 0.35355339。df = 4-2 = 2。
    """
    df = _design_df([1, 1, 2, 2], [1, 2, 1, 2], [1, 1, 1, 1])
    design = Design.build(df, SPEC)
    y = np.array([0.0, 1.0, 0.0, 1.0])
    dom = np.ones(4, dtype=bool)
    est = domain_ratio_mean(design, y, dom, SPEC)
    assert est.ok
    assert est.point == pytest.approx(0.5)
    assert est.variance == pytest.approx(0.125, abs=1e-12)
    assert est.se == pytest.approx(math.sqrt(0.125), abs=1e-9)
    assert est.df == 2
    tcrit = st.t.ppf(0.975, 2)
    assert est.L == pytest.approx((0.5 - tcrit * math.sqrt(0.125)) * 100)
    assert est.U == pytest.approx((0.5 + tcrit * math.sqrt(0.125)) * 100)


def test_handcalc_weighted_unequal_cluster_sizes():
    """手算设计 B：1 层、2 PSU；PSU1 两人 (w=2,y=0)、(w=1,y=1)，
    PSU2 一人 (w=3,y=1)；全员在域。

    t_d = 2+1+3 = 6；t_y = 0+1+3 = 4；r = 4/6 = 2/3。
    u1 = 2·(0-2/3) + 1·(1-2/3) = -4/3 + 1/3 = -1
    u2 = 3·(1-2/3) = 1
    mean = 0；dev² = 1+1 = 2；×2/(2-1) = 4
    Var(r) = 4/36 = 1/9 ≈ 0.111…；df = 2-1 = 1。
    """
    df = _design_df([1, 1, 1], [1, 1, 2], [2, 1, 3])
    design = Design.build(df, SPEC)
    y = np.array([0.0, 1.0, 1.0])
    est = domain_ratio_mean(design, y, np.ones(3, bool), SPEC)
    assert est.ok
    assert est.point == pytest.approx(2.0 / 3.0)
    assert est.variance == pytest.approx(1.0 / 9.0, abs=1e-12)
    assert est.df == 1


def test_out_of_domain_psu_still_contributes_variance():
    """"域外 PSU 仍贡献方差"：层内 n_h 与 ū_h 由全设计决定。

    对照构造：1 层 3 个 PSU（各 1 人，w=1）。y=[1,0,0]，域只含前 2 个
    PSU（第 3 个 PSU 域外）。若错误地先丢域外行再建设计，层内只剩
    2 个 PSU：dev² = ((u1-ū)²+(u2-ū)²)，u1=1-0.5=0.5, u2=-0.5, ū=0
    → dev²=0.5，×2/1 = 1.0 → Var = 1/(2²)=0.25。
    正确做法保留域外 PSU 在全设计：n_h=3，u=[0.5,-0.5,0]，ū=0，
    dev²=0.5，×3/2=0.75 → Var = 0.75/4 = 0.1875。
    两者不相等即证明域外 PSU 改变了方差（本实现取 0.1875）。
    """
    df = _design_df([1, 1, 1], [1, 2, 3], [1, 1, 1])
    design = Design.build(df, SPEC)
    y = np.array([1.0, 0.0, 0.0])
    dom = np.array([True, True, False])
    est = domain_ratio_mean(design, y, dom, SPEC)
    assert est.ok
    assert est.point == pytest.approx(0.5)
    # 全设计口径：Var = (3/2)·0.5 / 2² = 0.1875
    assert est.variance == pytest.approx(0.1875, abs=1e-12)
    # 域内自由度按域内 PSU/层：2 PSU、1 层 → df=1
    assert est.df == 1


def test_singleton_stratum_contributes_zero_and_is_counted():
    """R4：全设计中存在单 PSU 层 -> 不可判定（singleton_stratum_in_design），
    不用"贡献记 0"算方差或区间，并保留 singleton_strata 计数。"""
    df = _design_df([1, 1, 2], [1, 2, 1], [1, 1, 1])
    design = Design.build(df, SPEC)
    y = np.array([0.0, 1.0, 1.0])
    est = domain_ratio_mean(design, y, np.ones(3, bool), SPEC)
    assert not est.ok
    assert est.singleton_strata == 1
    assert "singleton_stratum_in_design" in est.fail_reasons
    assert math.isnan(est.variance)
    assert math.isnan(est.se)
    assert math.isnan(est.L) and math.isnan(est.U)


def test_singleton_stratum_undecidable_in_main_secondary_sensitivity():
    """R4 端到端：全设计出现单 PSU 层时，主结果、次要量（比例项）与敏感性分析
    全部记为 undecidable 且原因含 singleton_stratum_in_design，不给出等价或界外结论，
    且保留 singleton_strata 计数。"""
    from analysis.estimate import STATUS_UNDEC, run_full_analysis
    from analysis.synth import make_frames

    imp = (100.0, 60.0, 145.0, 92.0, 141.0, 91.0)
    clean = (100.0, 60.0, 110.0, 70.0, 112.0, 68.0)

    def _p(seqn, ap, op, strata, psu):
        return {
            "SEQN": float(seqn), "RIDAGEYR": 45.0, "RIDEXPRG": np.nan,
            "WTMEC2YR": 1000.0, "SDMVPSU": float(psu), "SDMVSTRA": float(strata),
            "PEASCCT1": np.nan, "BPAOMNTS": 30.0,
            "BPQ020": 2.0, "BPQ040A": np.nan, "BPQ050A": np.nan,
            "BPXSY1": ap[0], "BPXDI1": ap[1], "BPXSY2": ap[2], "BPXDI2": ap[3],
            "BPXSY3": ap[4], "BPXDI3": ap[5],
            "BPXOSY1": op[0], "BPXODI1": op[1], "BPXOSY2": op[2], "BPXODI2": op[3],
            "BPXOSY3": op[4], "BPXODI3": op[5],
        }

    # 4 层 × 2 PSU 正常样本（含 60 个正负抵消不一致者，无单 PSU 层时本可判等价）
    rows = []
    seqn = 920000
    for i in range(60):
        st_h = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        ap, op = (imp, clean) if (i % 2 == 0) else (clean, imp)
        rows.append(_p(seqn, ap, op, st_h, psu))
        seqn += 1
    for i in range(200):
        st_h = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        rows.append(_p(seqn, clean, clean, st_h, psu))
        seqn += 1
    # 额外引入 1 个单 PSU 层（strata=199 仅有 psu=1）
    rows.append(_p(seqn, clean, clean, 199, 1))

    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")

    results = run_full_analysis(merged, SPEC)
    main = results["main"]
    assert main.singleton_strata == 1
    assert main.status == STATUS_UNDEC
    assert main.decision == "undecidable"
    assert "singleton_stratum_in_design" in main.fail_reasons
    assert math.isnan(main.variance) and math.isnan(main.L) and math.isnan(main.U)
    assert results["design_summary"]["singleton_strata"] == 1

    # 次要量（8 个比例项，不含 count_only 的 discordant_*）逐个断言状态、方差、上下限
    expected_sec_quantities = [
        "missed_rate_ap", "missed_rate_op",
        "refpos_rate_ap", "refpos_rate_op",
        "retest_rate_ap", "retest_rate_op",
        "missed_given_refpos_ap", "missed_given_refpos_op",
    ]
    ratio_sec = [r for r in results["secondary"] if r["status"] != "count_only"]
    assert len(ratio_sec) == 8
    sec_by_q = {r["quantity"]: r for r in ratio_sec}
    assert set(sec_by_q.keys()) == set(expected_sec_quantities)
    for qname in expected_sec_quantities:
        r = sec_by_q[qname]
        assert r["status"] == STATUS_UNDEC, (qname, r)
        assert "singleton_stratum_in_design" in r["fail_reasons"], (qname, r)
        assert math.isnan(r["variance"]), (qname, r["variance"])
        assert math.isnan(r["L_pp"]), (qname, r["L_pp"])
        assert math.isnan(r["U_pp"]), (qname, r["U_pp"])

    # 敏感性分析恰为 5 行（含 sens_unweighted），全部记 undecidable
    expected_sens_quantities = [
        "delta_unmedicated", "delta_within_1440",
        "sens_trigger_140_90", "sens_classify_ref_130_80",
        "sens_unweighted",
    ]
    assert len(results["sensitivity"]) == 5
    assert [it["quantity"] for it in results["sensitivity"]] == expected_sens_quantities
    for item in results["sensitivity"]:
        sr = item["result"]
        assert sr.singleton_strata == 1
        assert sr.status == STATUS_UNDEC, (item["quantity"], sr)
        assert sr.decision == "undecidable"
        assert "singleton_stratum_in_design" in sr.fail_reasons
        assert math.isnan(sr.L) and math.isnan(sr.U)

    # 读取生成的可靠性表：8 行全部为 suppress 且区间（kg_lower/kg_upper/abs_width）留空
    from analysis.reporting import tables_from_results
    tables, _meta = tables_from_results(results, SPEC, synthetic=True)
    rel_df = tables["reliability_report_synthetic.csv"]
    assert len(rel_df) == 8
    assert list(rel_df["quantity"]) == expected_sec_quantities
    assert (rel_df["presentation"] == "suppress").all(), rel_df[["quantity", "presentation"]]
    assert rel_df["kg_lower"].isna().all()
    assert rel_df["kg_upper"].isna().all()
    assert rel_df["abs_width"].isna().all()


def test_zero_denominator_fails():
    df = _design_df([1, 1], [1, 2], [1, 1])
    design = Design.build(df, SPEC)
    est = domain_ratio_mean(design, np.array([1.0, 0.0]),
                            np.array([False, False]), SPEC)
    assert not est.ok
    assert "denominator_zero" in est.fail_reasons


def test_zero_width_interval_fails_gate():
    """退化：所有 PSU 得分相同 -> 方差=0 -> 门槛失败（L_ge_U 前拦截）。"""
    df = _design_df([1, 1, 2, 2], [1, 2, 1, 2], [1, 1, 1, 1])
    design = Design.build(df, SPEC)
    y = np.array([0.5, 0.5, 0.5, 0.5])  # u 全 0 → Var=0
    est = domain_ratio_mean(design, y, np.ones(4, bool), SPEC)
    assert not est.ok
    assert "variance_nonfinite_or_nonpos" in est.fail_reasons
