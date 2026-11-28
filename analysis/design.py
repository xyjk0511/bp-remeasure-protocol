"""复杂抽样设计与 Taylor 线性化方差（PREREG"抽样设计与区间"）。

设计：在全部正 MEC 权重记录上以 SDMVSTRA 分层、层内 SDMVPSU 聚类、
WTMEC2YR 加权建立全设计，再取分析域（域外 PSU 仍贡献方差——
通过把全设计逐 PSU 总得分矩阵固定下来，再在其上取域行实现）。

比率型域均值的线性化（标准教科书写法，与 survey 包 svymean 等价）：
  对目标 y 与域指示 d：t_y = Σ w·y·d，t_d = Σ w·d，估计 r = t_y/t_d。
  逐 PSU 得分 u_hj = Σ_{i∈hj} w_i·(y_i - r)·d_i（对全设计求和）。
  Var(r) = Σ_h [ n_h/(n_h-1) · Σ_j (u_hj - ū_h)² ] / t_d²
  单 PSU 层（n_h=1）处理口径（作者 2026-11-24 授权选定，见 SPEC_QUESTIONS_CODE.md Q1）：
  全设计中只要存在任一层仅有 1 个 PSU，即标记不可判定（singleton_stratum_in_design），
  不以"贡献记 0"计算方差或区间，并保留 singleton_strata 计数。
  无域内 PSU 的层贡献为零（u_hj 全零），自然保留。
df = 域内 PSU 数 - 域内层数（域内层数 = 含 ≥1 个域内 PSU 的层数；
全设计的层全部保留在得分矩阵中）。

全部为纯 numpy 实现；独立验证：两个手算小设计 + 域外 PSU 用例在
analysis/tests/test_variance.py。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats as _stats


@dataclass
class Design:
    """全设计：全部正权重记录的分层-PSU-权重结构。"""
    strata: np.ndarray      # 每行层号（原值）
    psu: np.ndarray         # 每行 PSU 号（原值）
    weight: np.ndarray      # WTMEC2YR（>0）
    # 逐 (strata,psu) 的索引
    psu_index: list = field(default_factory=list)   # [(strata, psu, rows[])]
    strata_psus: dict = field(default_factory=dict)  # strata -> [psu keys]

    @classmethod
    def build(cls, df, spec):
        w = df[spec["design"]["weight"]].to_numpy(dtype=float)
        s = df[spec["design"]["strata"]].to_numpy(dtype=float)
        p = df[spec["design"]["psu"]].to_numpy(dtype=float)
        ok = np.isfinite(w) & (w > 0) & np.isfinite(s) & np.isfinite(p)
        idx = np.nonzero(ok)[0]
        key = list(zip(s[idx].tolist(), p[idx].tolist()))
        psu_map = {}
        for row_i, k in zip(idx.tolist(), key):
            psu_map.setdefault(k, []).append(row_i)
        strata_psus = {}
        for (sh, ph) in psu_map:
            strata_psus.setdefault(sh, []).append(ph)
        return cls(strata=s, psu=p, weight=w,
                   psu_index=[(k[0], k[1], np.asarray(rows, dtype=int))
                              for k, rows in psu_map.items()],
                   strata_psus=strata_psus)


@dataclass
class DomainEstimate:
    ok: bool
    point: float = math.nan          # 比例/差（分数尺度）
    point_pp: float = math.nan       # 百分点
    variance: float = math.nan       # 分数尺度方差
    se: float = math.nan
    df: int = 0
    n_strata_domain: int = 0
    n_psu_domain: int = 0
    singleton_strata: int = 0
    fail_reasons: list = field(default_factory=list)
    L: float = math.nan              # 百分点尺度
    U: float = math.nan
    psu_support: dict = field(default_factory=dict)  # y 值 -> 支撑 PSU 集合


def domain_ratio_mean(design: Design, y: np.ndarray, domain: np.ndarray,
                      spec, *, alpha=0.05, psu_support_values=None):
    """比率型域均值 + Taylor 方差 + 设计自由度 t 区间。

    y: 每行数值（NaN 视为不在域/不贡献，由 domain 控制）
    domain: 布尔掩码（分析域）
    psu_support_values: 需要统计支撑 PSU 数的 y 取值集合（如 {-1.0, 1.0}）
    """
    res = DomainEstimate(ok=True)
    w, s, p = design.weight, design.strata, design.psu
    d = np.asarray(domain, dtype=bool)
    yv = np.asarray(y, dtype=float)

    # 全设计单 PSU 层计数（全部正 MEC 权重记录）
    singleton = sum(1 for psus in design.strata_psus.values() if len(psus) == 1)
    res.singleton_strata = singleton

    in_dom = d & np.isfinite(yv) & np.isfinite(w) & (w > 0)
    t_d = float(np.sum(w[in_dom]))
    if not (t_d > 0):
        res.ok = False
        res.fail_reasons.append("denominator_zero")
        if singleton > 0:
            res.fail_reasons.append("singleton_stratum_in_design")
        return res
    y0 = np.where(in_dom, yv, 0.0)
    # 分子只累加域内 w*y：域外（含 NaN/非正权重）一律按 0 处理，
    # 不让域外缺失权重污染有效的域估计（修复 VERIFY_REPORT 第 8 条）。
    w0 = np.where(in_dom, w, 0.0)
    t_y = float(np.sum(w0 * y0))
    r = t_y / t_d
    res.point = r
    res.point_pp = r * 100.0

    # 域内 (层, PSU) 结构
    dom_psu = {}
    for (sh, ph, rows) in design.psu_index:
        dom_rows = [i for i in rows if in_dom[i]]
        if dom_rows:
            dom_psu.setdefault(sh, []).append((ph, rows))
    res.n_strata_domain = len(dom_psu)
    res.n_psu_domain = sum(len(v) for v in dom_psu.values())
    res.df = res.n_psu_domain - res.n_strata_domain

    # 不一致方向 PSU 支撑（域内，始终统计供诊断）
    if psu_support_values:
        support = {v: set() for v in psu_support_values}
        for (sh, ph, rows) in design.psu_index:
            dom_rows = [i for i in rows if in_dom[i]]
            if not dom_rows:
                continue
            vals = set(yv[i] for i in dom_rows)
            for v in psu_support_values:
                if v in vals:
                    support[v].add((sh, ph))
        res.psu_support = support

    # 全设计中只要存在单 PSU 层 -> 不可判定，不用“贡献记 0”算方差或区间
    if singleton > 0:
        res.ok = False
        res.fail_reasons.append("singleton_stratum_in_design")
        return res

    if res.n_psu_domain <= 0 or res.n_strata_domain <= 0 or res.df < 1:
        res.ok = False
        res.fail_reasons.append("design_not_estimable")
        return res

    # 全设计逐 PSU 线性化得分：u_hj = Σ_{i∈hj} w_i (y_i - r) d_i
    # 域外 PSU/行贡献为 0，但全设计结构保留（域外 PSU 所在层的
    # 层内均值 ū_h 包含它们的零得分——这就是"域外 PSU 仍贡献方差"
    # 的体现：n_h 和 ū_h 由全设计而非域内子集决定）。
    var_num = 0.0
    rows_by_key = {(sh, ph): rows for (sh, ph, rows) in design.psu_index}
    for sh, psus in design.strata_psus.items():
        scores = []
        for ph in psus:
            rows = rows_by_key[(sh, ph)]
            u = float(np.sum(w0[rows] * (y0[rows] - r) * in_dom[rows]))
            scores.append((ph, u))
        n_h = len(scores)
        us = np.array([u for _, u in scores])
        mean_u = us.mean()
        var_num += (n_h / (n_h - 1.0)) * float(np.sum((us - mean_u) ** 2))
    res.variance = var_num / (t_d ** 2)
    res.se = math.sqrt(res.variance) if res.variance >= 0 else math.nan

    # 区间（t 分位数，设计自由度）
    if not (np.isfinite(res.variance) and res.variance > 0):
        res.ok = False
        res.fail_reasons.append(
            "variance_nonfinite_or_nonpos" if np.isfinite(res.variance)
            else "variance_nonfinite")
        return res
    tcrit = _stats.t.ppf(1.0 - alpha / 2.0, res.df)
    half = tcrit * res.se * 100.0
    res.L = res.point_pp - half
    res.U = res.point_pp + half
    if not (np.isfinite(res.L) and np.isfinite(res.U)):
        res.ok = False
        res.fail_reasons.append("endpoint_nonfinite")
        return res
    if not (res.L < res.U):
        res.ok = False
        res.fail_reasons.append("L_ge_U")
        return res
    return res
