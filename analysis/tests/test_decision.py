"""判定分档测试（任务书 R1 / PREREG 判定标准）：
界内（等价）、界外（双方向）、单边跨界（上界/下界各一条）、端点恰等于界值、
未舍入端点判定、退化零宽、稀疏停止、方向单 PSU 支撑。

全部采用确定性固定输入（不依赖随机数），每条用例只断言唯一状态，不含任何跳过或预期失败标记。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as _stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import inclusion_domain
from analysis.design import Design, domain_ratio_mean
from analysis.estimate import (STATUS_ADMIN_STOP, STATUS_EQUIV,
                               STATUS_INSUFF, STATUS_OUT, STATUS_UNDEC,
                               decide, estimate_delta)
from analysis.spec import load_spec
from analysis.synth import make_frames

SPEC = load_spec()

IMPLANTED_MISS = (100.0, 60.0, 145.0, 92.0, 141.0, 91.0)
CLEAN_READINGS = (100.0, 60.0, 110.0, 70.0, 112.0, 68.0)


def _det_person(seqn, ap, op, *, strata, psu, weight=1000.0):
    """完全确定性的单人记录构造（无随机数）。"""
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


def _estimate_rows(rows):
    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    return estimate_delta(design, merged, cls, final, SPEC)


def _merged_with_diffs(diffs, *, extra_clean=0, weights=None):
    """确定性合并表：len(diffs) 个不一致者 y=±1 + 干净者 y=0，按 8 层 × 2 PSU 轮转。"""
    rows = []
    seqn = 900000
    all_y = list(diffs) + [0] * extra_clean
    for i, y in enumerate(all_y):
        strata = 126 + (i % 8)
        psu = 1 + ((i // 8) % 2)
        w = 1000.0 if weights is None else weights[i]
        if y > 0:
            ap, op = IMPLANTED_MISS, CLEAN_READINGS
        elif y < 0:
            ap, op = CLEAN_READINGS, IMPLANTED_MISS
        else:
            ap, op = CLEAN_READINGS, CLEAN_READINGS
        rows.append(_det_person(seqn + i, ap, op, strata=strata, psu=psu, weight=w))
    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left")
    return merged, all_y


def _estimate(diffs, extra_clean=0):
    merged, _ = _merged_with_diffs(diffs, extra_clean=extra_clean)
    final, _flow, _masks, cls = inclusion_domain(merged, SPEC)
    design = Design.build(merged, SPEC)
    return estimate_delta(design, merged, cls, final, SPEC)


def test_inside_margin_equivalent():
    """区间完全在等价界内：L>-2 且 U<2 → 等效（equivalent_margin）。"""
    diffs = [1, -1] * 30          # 60 个不一致，均值≈0
    r = _estimate(diffs, extra_clean=200)
    assert r.disagree_n == 60
    assert r.status == STATUS_EQUIV, (r.L, r.U, r.fail_reasons)
    assert r.decision == "equivalent_margin"
    assert -2.0 < r.L and r.U < 2.0


def test_out_of_margin_ap_more():
    """区间完全在界外（正方向）：L > +2 → out_of_margin_ap_more。"""
    diffs = [1] * 43 + [-1, -1]
    r = _estimate(diffs)
    assert r.status == STATUS_OUT, (r.L, r.U, r.fail_reasons)
    assert r.decision == "out_of_margin_ap_more"
    assert r.L > 2.0


def test_out_of_margin_op_more():
    """区间完全在界外（负方向）：U < -2 → out_of_margin_op_more。"""
    diffs = [-1] * 43 + [1, 1]
    r = _estimate(diffs)
    assert r.status == STATUS_OUT, (r.L, r.U, r.fail_reasons)
    assert r.decision == "out_of_margin_op_more"
    assert r.U < -2.0


def test_one_endpoint_exactly_at_margin_insufficient():
    """端点正好落在界上与未舍入端点判定（PREREG 判定标准）。

    PREREG：
      - 若 L>-2 且 U<2 -> equivalent_margin
      - 若 L>2 或 U<-2 -> out_of_margin
      - 其余（含区间跨界、端点恰等于界值在内）-> insufficient
    """
    m = SPEC["gates"]["decision_margin_pp"]
    # U 恰 = +2 -> 证据不足
    st, dec = decide(-1.0, 2.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    # L 恰 = -2 -> 证据不足
    st, dec = decide(-2.0, 1.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    # 双端同时触界 L=-2, U=2 -> 证据不足
    st, dec = decide(-2.0, 2.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    # L 恰 = +2（界外方向端点恰触界，不满足严格 L>2）-> 证据不足
    st, dec = decide(2.0, 3.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    # U 恰 = -2（界外方向端点恰触界，不满足严格 U<-2）-> 证据不足
    st, dec = decide(-3.0, -2.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    # 严格界内（未舍入端点严格满足 L>-2 且 U<2）-> 等效
    st, dec = decide(-1.9999999999, 1.9999999999, m)
    assert st == STATUS_EQUIV and dec == "equivalent_margin"
    # 严格界外（正/负方向）
    st, dec = decide(2.0000000001, 3.0, m)
    assert st == STATUS_OUT and dec == "out_of_margin_ap_more"
    st, dec = decide(-3.0, -2.0000000001, m)
    assert st == STATUS_OUT and dec == "out_of_margin_op_more"

    # 数值通道：验证未舍入端点判定（印刷精度看似 [-2.00, 2.00]，按实际端点判）
    tcrit = float(_stats.t.ppf(0.975, 1))
    df = pd.DataFrame({"SDMVSTRA": [1.0, 1.0], "SDMVPSU": [1.0, 2.0],
                       "WTMEC2YR": [1.0, 1.0]})
    design = Design.build(df, SPEC)

    # 确定略小于 2.0 的端点 -> 严格判 equivalent_margin
    a_in = (2.0 - 1e-6) / (100.0 * tcrit)
    est_in = domain_ratio_mean(design, np.array([a_in, -a_in]),
                               np.ones(2, bool), SPEC)
    assert est_in.ok
    assert -2.0 < est_in.L < -1.99999 and 1.99999 < est_in.U < 2.0
    st, dec = decide(est_in.L, est_in.U, m)
    assert st == STATUS_EQUIV and dec == "equivalent_margin"

    # 确定略大于 2.0 的端点 -> 严格判 insufficient
    a_over = (2.0 + 1e-6) / (100.0 * tcrit)
    est_over = domain_ratio_mean(design, np.array([a_over, -a_over]),
                                 np.ones(2, bool), SPEC)
    assert est_over.ok
    assert est_over.L < -2.0 and est_over.U > 2.0
    st, dec = decide(est_over.L, est_over.U, m)
    assert st == STATUS_INSUFF and dec == "insufficient"


def test_upper_exactly_at_margin_lower_inside():
    """U 恰触 +2、L 在界内 -> 证据不足；U 恰触 -2 -> 证据不足。"""
    m = SPEC["gates"]["decision_margin_pp"]
    st, dec = decide(-1.0, 2.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"
    st, dec = decide(-3.0, -2.0, m)
    assert st == STATUS_INSUFF and dec == "insufficient"


def test_degenerate_zero_variance_undecidable():
    """退化零宽：方差 0 -> 门槛失败 -> 不可判定（不是证据不足）。"""
    rows = []
    seqn = 900500
    i = 0
    for strata in [126, 127]:
        for psu in [1, 2]:
            for _ in range(25):
                rows.append(_det_person(
                    seqn + i, IMPLANTED_MISS, CLEAN_READINGS,
                    strata=strata, psu=psu))
                i += 1
    res = _estimate_rows(rows)
    assert res.disagree_n == 100
    assert res.status == STATUS_UNDEC
    assert res.decision == "undecidable"
    assert "variance_nonfinite_or_nonpos" in res.fail_reasons


def test_sparse_disagreements_admin_stop():
    """稀疏停止：不一致人数 <40 -> 行政门槛，不作确证性判定。"""
    diffs = [1, -1] * 10   # 20 < 40
    r = _estimate(diffs, extra_clean=200)
    assert r.disagree_n == 20
    assert r.status == STATUS_ADMIN_STOP
    assert r.decision == "undecidable"
    assert any("disagreements_below_admin" in x for x in r.fail_reasons)


def test_direction_single_psu_undecidable():
    """某个不一致方向只由 1 个 PSU 支撑 -> 不可判定（设计本身无单 PSU 层）。"""
    rows = []
    seqn = 901000
    i = 0
    # 39 个 y=+1 分散在 6 层 × 2 PSU；1 个 y=-1 独占层 140 的 PSU 1
    for k in range(39):
        rows.append(_det_person(
            seqn + i, IMPLANTED_MISS, CLEAN_READINGS,
            strata=126 + k % 6, psu=1 + ((k // 6) % 2)))
        i += 1
    rows.append(_det_person(
        seqn + i, CLEAN_READINGS, IMPLANTED_MISS, strata=140, psu=1))
    i += 1
    # 给层 140 补足第 2 个 PSU（干净者），避免设计自身出现单 PSU 层（与 R4 解耦）
    rows.append(_det_person(
        seqn + i, CLEAN_READINGS, CLEAN_READINGS, strata=140, psu=2))
    i += 1
    for k in range(50):
        rows.append(_det_person(
            seqn + i, CLEAN_READINGS, CLEAN_READINGS,
            strata=126 + k % 6, psu=1 + ((k // 6) % 2)))
        i += 1
    res = _estimate_rows(rows)
    assert res.disagree_n == 40
    assert res.singleton_strata == 0
    assert res.direction_psu["ap_minus"] == 1
    assert res.status == STATUS_UNDEC
    assert res.decision == "undecidable"
    assert any("direction_ap_minus_psu_support_1" in x
               for x in res.fail_reasons)


def _straddling_rows(sign: int):
    """构造确定性跨界样本（4 层 × 2 PSU × 25 人 = 200 人）：
    每层 PSU 1 含 6 个同向 (+sign)、5 个反向 (-sign)、14 个干净；
    每层 PSU 2 含 25 个干净。
    净差 = 4*sign / 200 = ±2.0pp，disagree_n = 44，两方向各占 4 个 PSU；
    95% CI 约为 [-0.78, +4.78]pp（sign=+1，单边跨上界）或
    [-4.78, +0.78]pp（sign=-1，单边跨下界）。
    """
    rows = []
    seqn = 902000 if sign > 0 else 903000
    i = 0
    for st in range(126, 130):
        for y in ([sign] * 6 + [-sign] * 5 + [0] * 14):
            if y > 0:
                ap, op = IMPLANTED_MISS, CLEAN_READINGS
            elif y < 0:
                ap, op = CLEAN_READINGS, IMPLANTED_MISS
            else:
                ap, op = CLEAN_READINGS, CLEAN_READINGS
            rows.append(_det_person(seqn + i, ap, op, strata=st, psu=1))
            i += 1
        for _ in range(25):
            rows.append(_det_person(
                seqn + i, CLEAN_READINGS, CLEAN_READINGS, strata=st, psu=2))
            i += 1
    return rows


def test_insufficient_straddling():
    """区间跨过上界（-2 < L < +2 < U）-> 严格判为证据不足（insufficient）。"""
    r = _estimate_rows(_straddling_rows(+1))
    assert r.disagree_n == 44
    assert r.singleton_strata == 0
    assert r.direction_psu["ap_plus"] >= 2 and r.direction_psu["ap_minus"] >= 2
    assert -2.0 < r.L < 2.0 < r.U, (r.L, r.U)
    assert r.status == STATUS_INSUFF
    assert r.decision == "insufficient"


def test_insufficient_straddling_lower_margin():
    """区间跨过下界（L < -2 < U < +2）-> 严格判为证据不足（insufficient）。"""
    r = _estimate_rows(_straddling_rows(-1))
    assert r.disagree_n == 44
    assert r.singleton_strata == 0
    assert r.direction_psu["ap_plus"] >= 2 and r.direction_psu["ap_minus"] >= 2
    assert r.L < -2.0 < r.U < 2.0, (r.L, r.U)
    assert r.status == STATUS_INSUFF
    assert r.decision == "insufficient"
