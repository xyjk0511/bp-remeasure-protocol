"""Korn–Graubard 95% 置信区间与 NCHS 比例呈现标准（PREREG"复现基准与 NCHS 可靠性标准"）。

依据（以 docs_r2/ 两份原文为准）：
  1. Parker JD et al. National Center for Health Statistics Data Presentation
     Standards for Proportions. Vital Health Stat 2(175). 2017 (rev. 2018/2021).
  2. CDC/NCHS NHANES Tutorials: Reliability of Estimates.

仅适用于次要量里的协议比例（差值 Δ 不适用比例呈现标准）；不参与主结果三档判定。
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _stats

from .design import Design, domain_ratio_mean
from .spec import load_spec

PRESENTATION_PRESENT = "present"
PRESENTATION_SUPPRESS = "suppress"
PRESENTATION_REVIEW = "statistical_review"

RELIABILITY_COLUMNS = [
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


def _reliability_cfg(spec=None):
    spec = spec or load_spec()
    return spec["reliability"]


def korn_graubard_ci(p: float, n_eff_df_adjusted: float, *,
                     alpha: float = 0.05) -> tuple[float, float]:
    """Korn–Graubard 置信区间（采用 NCHS NHANES 教程的 F 分布分位数公式）。

    与 Clopper–Pearson 的 Beta 分位数公式数学等价：
      x = p * n_e*
      P_L = 1 / (1 + (n_e* - x + 1) / (x * F(alpha/2, 2x, 2(n_e* - x + 1))))
      P_U = 1 / (1 + (n_e* - x) / ((x + 1) * F(1 - alpha/2, 2(x + 1), 2(n_e* - x))))
    边界：x <= 0 -> P_L = 0；x >= n_e* -> P_U = 1。
    """
    if not (np.isfinite(p) and np.isfinite(n_eff_df_adjusted)
            and n_eff_df_adjusted > 0.0):
        return (math.nan, math.nan)
    p_c = min(1.0, max(0.0, float(p)))
    n_star = float(n_eff_df_adjusted)
    x = p_c * n_star

    if x <= 0.0:
        p_l = 0.0
    else:
        df1_l = 2.0 * x
        df2_l = 2.0 * (n_star - x + 1.0)
        f_lo = float(_stats.f.ppf(alpha / 2.0, df1_l, df2_l))
        p_l = 1.0 / (1.0 + (n_star - x + 1.0) / (x * f_lo))

    if x >= n_star:
        p_u = 1.0
    else:
        df1_u = 2.0 * (x + 1.0)
        df2_u = 2.0 * (n_star - x)
        f_hi = float(_stats.f.ppf(1.0 - alpha / 2.0, df1_u, df2_u))
        p_u = 1.0 / (1.0 + (n_star - x) / ((x + 1.0) * f_hi))

    return (float(p_l), float(p_u))


def compute_effective_sample_sizes(
    n: int,
    events: int,
    p: float,
    var: float,
    df: int,
    *,
    alpha: float = 0.05,
    design_singleton: bool = False,
) -> tuple[float, float, float, float]:
    """计算 (se, deff, n_eff, n_eff_df_adjusted)。

    依据：
      - 全设计存在单 PSU 层（R4: design_singleton=True）-> 不可估，全返 NaN。
      - events == 0 或 events == n（严格按整数事件数判定，不依赖浮点 p==1）：
        按 NCHS Series 2 No. 175 第 3 页，方差为 0、有效样本量无定义，
        直接改用 n 作为有效样本量及 CI 计算样本量（即使子组 df==0 亦然）。
      - 其余情形：
        DEFF = var / (p*(1-p)/n)
        n_e = min(n, n / DEFF)
        n_e* = min(n, (n / DEFF) * (t_{n-1, 1-alpha/2} / t_{df, 1-alpha/2})^2)
    """
    if design_singleton or n <= 0 or not np.isfinite(p):
        return (math.nan, math.nan, math.nan, math.nan)

    if events == 0 or events == n:
        se = 0.0 if (not np.isfinite(var) or var >= 0.0) else math.nan
        return (se, math.nan, float(n), float(n))

    # 非极端比例遇 df < 1：自由度调整 t(df) 无定义，不得沿用极端比例例外返回原始分母 n
    if df < 1:
        return (math.nan, math.nan, math.nan, math.nan)

    if not np.isfinite(var) or var < 0.0:
        return (math.nan, math.nan, math.nan, math.nan)

    se = math.sqrt(var)
    srs_var = p * (1.0 - p) / float(n)
    if srs_var <= 0.0:
        return (se, math.nan, float(n), float(n))

    if var == 0.0:
        return (0.0, 0.0, float(n), float(n))

    deff = var / srs_var
    n_eff_raw = float(n) / deff
    n_eff = min(float(n), n_eff_raw)

    if n > 1 and df >= 1:
        t_num = float(_stats.t.ppf(1.0 - alpha / 2.0, n - 1))
        t_den = float(_stats.t.ppf(1.0 - alpha / 2.0, df))
        df_factor = (t_num / t_den) ** 2
        n_eff_adj = min(float(n), n_eff_raw * df_factor)
    else:
        n_eff_adj = math.nan

    return (se, deff, n_eff, n_eff_adj)


def classify_nchs_presentation(
    n: int,
    events: int,
    p: float,
    n_eff: float,
    df: int,
    abs_width: float,
    rel_width_pct: float,
    *,
    spec=None,
) -> str:
    """按 NCHS Series 2 No. 175 标准判定比例呈现状态。

    返回值闭集：'suppress' | 'present' | 'statistical_review'。
    步骤：
      1. n < 30 或 n_eff < 30（或有效样本量/区间宽度非有限）-> suppress
      2. abs_width >= 0.30 -> suppress
      3. abs_width <= 0.05：events == 0 或 events == n -> statistical_review；
         否则 df < 8 -> statistical_review，否则 present
      4. 0.05 < abs_width < 0.30：rel_width_pct > 130%（含 p == 0 导致无定义）
         -> suppress；否则若 events == 0 或 events == n（正文第 2/3/5 页）或
         df < 8 -> statistical_review，否则 present。
    """
    cfg = _reliability_cfg(spec)
    min_n = cfg["min_sample_size"]
    min_ne = cfg["min_effective_sample_size"]
    large_w = cfg["large_abs_width_ge"]
    small_w = cfg["small_abs_width_le"]
    max_rw = cfg["max_rel_width_pct"]
    min_df = cfg["min_df"]

    if n < min_n or not np.isfinite(n_eff) or n_eff < min_ne:
        return PRESENTATION_SUPPRESS
    if not np.isfinite(abs_width) or abs_width <= 0.0:
        return PRESENTATION_SUPPRESS
    if abs_width >= large_w:
        return PRESENTATION_SUPPRESS

    is_extreme = (events == 0) or (events == n)
    if abs_width <= small_w:
        if is_extreme or df < min_df:
            return PRESENTATION_REVIEW
        return PRESENTATION_PRESENT

    # 0.05 < abs_width < 0.30
    if not np.isfinite(rel_width_pct) or rel_width_pct > max_rw:
        return PRESENTATION_SUPPRESS
    if is_extreme or df < min_df:
        return PRESENTATION_REVIEW
    return PRESENTATION_PRESENT


def evaluate_proportion_reliability(
    n: int,
    events: int,
    p: float,
    var: float,
    df: int,
    *,
    quantity: str = "",
    spec=None,
    alpha: float | None = None,
    design_singleton: bool = False,
) -> dict:
    """对单个比例计算完整 NCHS 可靠性指标与呈现判定（返回固定 16 列 dict）。"""
    cfg = _reliability_cfg(spec)
    a = cfg["alpha"] if alpha is None else float(alpha)

    se, deff, n_eff, n_eff_adj = compute_effective_sample_sizes(
        n, events, p, var, df, alpha=a, design_singleton=design_singleton
    )
    # 极端比例严格按整数 events==0 / events==n 判定（避免浮点权重误差把 1.0 变成 1-1e-16）
    is_extreme_zero = (n > 0 and events == 0)
    is_extreme_one = (n > 0 and events == n)
    p_exact = 0.0 if is_extreme_zero else (1.0 if is_extreme_one else p)
    kg_lower, kg_upper = korn_graubard_ci(p_exact, n_eff_adj, alpha=a)

    if np.isfinite(kg_lower) and np.isfinite(kg_upper):
        abs_width = kg_upper - kg_lower
    else:
        abs_width = math.nan

    if (not is_extreme_zero) and np.isfinite(abs_width) and np.isfinite(p_exact) and p_exact > 0.0:
        rel_width_pct = (abs_width / p_exact) * 100.0
    else:
        rel_width_pct = math.nan

    p_comp = (1.0 - p_exact) if np.isfinite(p_exact) else math.nan
    # 补比例相对宽度在极端比例（events==0 或 events==n，即 p 为 0 或 1）时留空（NaN）
    if (not is_extreme_zero and not is_extreme_one
            and np.isfinite(abs_width) and np.isfinite(p_comp) and p_comp > 0.0):
        rel_width_comp_pct = (abs_width / p_comp) * 100.0
    else:
        rel_width_comp_pct = math.nan

    presentation = classify_nchs_presentation(
        n, events, p_exact, n_eff, df, abs_width, rel_width_pct, spec=spec
    )
    comp_presentation = classify_nchs_presentation(
        n, n - events, p_comp, n_eff, df, abs_width, rel_width_comp_pct,
        spec=spec
    )
    complement_unreliable = bool(
        presentation == PRESENTATION_PRESENT
        and comp_presentation != PRESENTATION_PRESENT
    )

    return {
        "quantity": quantity,
        "n": int(n),
        "events": int(events),
        "p": float(p_exact) if np.isfinite(p_exact) else math.nan,
        "se": float(se) if np.isfinite(se) else math.nan,
        "deff": float(deff) if np.isfinite(deff) else math.nan,
        "n_eff": float(n_eff) if np.isfinite(n_eff) else math.nan,
        "df": int(df),
        "n_eff_df_adjusted": (
            float(n_eff_adj) if np.isfinite(n_eff_adj) else math.nan
        ),
        "kg_lower": float(kg_lower) if np.isfinite(kg_lower) else math.nan,
        "kg_upper": float(kg_upper) if np.isfinite(kg_upper) else math.nan,
        "abs_width": float(abs_width) if np.isfinite(abs_width) else math.nan,
        "rel_width_pct": (
            float(rel_width_pct) if np.isfinite(rel_width_pct) else math.nan
        ),
        "rel_width_complement_pct": (
            float(rel_width_comp_pct)
            if np.isfinite(rel_width_comp_pct)
            else math.nan
        ),
        "presentation": presentation,
        "complement_unreliable": complement_unreliable,
    }


def estimate_reliability(
    design: Design,
    merged,
    cls,
    domain_mask,
    spec=None,
    *,
    alpha: float | None = None,
) -> list[dict]:
    """对次要量里全部协议比例（不含差值 Δ）计算 reliability 表行。"""
    spec = spec or load_spec()
    cfg = _reliability_cfg(spec)
    a = cfg["alpha"] if alpha is None else float(alpha)

    dm = np.asarray(domain_mask, dtype=bool)
    w = design.weight

    ap_m = cls["ap_missed"].to_numpy(dtype=float)
    op_m = cls["op_missed"].to_numpy(dtype=float)
    ap_ref = cls["ap_ref_pos"].to_numpy(dtype=float)
    op_ref = cls["op_ref_pos"].to_numpy(dtype=float)
    ap_ret = cls["ap_retested"].to_numpy(dtype=float)
    op_ret = cls["op_retested"].to_numpy(dtype=float)

    ap_ref_dom = dm & (cls["ap_ref_pos"].to_numpy() == True)
    op_ref_dom = dm & (cls["op_ref_pos"].to_numpy() == True)

    targets = [
        ("missed_rate_ap", np.nan_to_num(np.where(dm, ap_m, np.nan)), dm),
        ("missed_rate_op", np.nan_to_num(np.where(dm, op_m, np.nan)), dm),
        ("refpos_rate_ap", np.nan_to_num(np.where(dm, ap_ref, np.nan)), dm),
        ("refpos_rate_op", np.nan_to_num(np.where(dm, op_ref, np.nan)), dm),
        ("retest_rate_ap", np.nan_to_num(np.where(dm, ap_ret, np.nan)), dm),
        ("retest_rate_op", np.nan_to_num(np.where(dm, op_ret, np.nan)), dm),
        (
            "missed_given_refpos_ap",
            np.where(ap_ref_dom, ap_m, np.nan),
            ap_ref_dom,
        ),
        (
            "missed_given_refpos_op",
            np.where(op_ref_dom, op_m, np.nan),
            op_ref_dom,
        ),
    ]

    rows = []
    for name, y, sub_mask in targets:
        yv = np.asarray(y, dtype=float)
        in_sub = sub_mask & np.isfinite(yv) & np.isfinite(w) & (w > 0)
        n = int(in_sub.sum())
        events = int(np.sum(yv[in_sub] == 1.0)) if n > 0 else 0
        est = domain_ratio_mean(design, yv, sub_mask, spec, alpha=a)
        # 明确区分 R4（全设计存在单 PSU 层 -> suppress 且区间留空）
        # 与子组极端比例遇 df=0（全设计无单 PSU 层 -> 按 NCHS 极端比例规则用 n 算区间并判 statistical_review）
        has_singleton = "singleton_stratum_in_design" in est.fail_reasons
        var = math.nan if has_singleton else est.variance
        rows.append(
            evaluate_proportion_reliability(
                n=n,
                events=events,
                p=est.point,
                var=var,
                df=est.df,
                quantity=name,
                spec=spec,
                alpha=a,
                design_singleton=has_singleton,
            )
        )
    return rows
