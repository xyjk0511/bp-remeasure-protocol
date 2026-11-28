"""估计、区间与判定（PREREG 主估计量、抽样设计与区间、判定标准）。

输入：合并表 + 已建全设计。输出结构化结果（不直接写文件，写文件归
reporting.py）。判定使用未舍入端点；所有阈值来自 spec.json。
失败分支（PREREG 停止规则，每种原因独立编码）：
  denominator_zero / design_not_estimable / direction_psu_support_lt2 /
  disagreements_below_admin / variance_nonfinite_or_nonpos /
  endpoint_nonfinite / L_ge_U
失败时状态为 undecidable，不得切换别种区间（合同与 PREREG 禁止回退）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import classify as cls_mod
from .design import Design, domain_ratio_mean
from .reliability import estimate_reliability
from .spec import load_spec

STATUS_EQUIV = "equivalent_margin"      # 净差在容许范围内
STATUS_OUT = "out_of_margin"            # 净差超出容许范围（报告方向）
STATUS_INSUFF = "insufficient"          # 证据不足
STATUS_UNDEC = "undecidable"            # 不可判定（门槛失败）
STATUS_ADMIN_STOP = "admin_stop_below_40"  # 行政门槛停止


def decide(L, U, margin):
    """三档判定（PREREG 判定标准；未舍入端点）。"""
    if L > -margin and U < margin:
        return STATUS_EQUIV, "equivalent_margin"
    if L > margin or U < -margin:
        return STATUS_OUT, "out_of_margin_" + \
            ("ap_more" if L > margin else "op_more")
    return STATUS_INSUFF, "insufficient"


@dataclass
class EstimateResult:
    name: str
    domain_n: int = 0
    denominator_weight: float = math.nan
    point_pp: float = math.nan
    variance: float = math.nan
    se: float = math.nan
    L: float = math.nan
    U: float = math.nan
    df: int = 0
    n_strata: int = 0
    n_psu: int = 0
    singleton_strata: int = 0
    disagree_n: int = 0
    disagree_wsum: float = math.nan
    direction_psu: dict = field(default_factory=dict)
    status: str = STATUS_UNDEC
    decision: str = ""
    fail_reasons: list = field(default_factory=list)


def _paired_difference(merged, cls, domain_mask):
    """带方向的配对指示差 y = missed_ap - missed_op ∈ {-1,0,1}。"""
    y = np.where(domain_mask,
                 cls["ap_missed"].to_numpy(dtype=float)
                 - cls["op_missed"].to_numpy(dtype=float),
                 np.nan)
    return y


def estimate_delta(design: Design, merged, cls, domain_mask, spec, *,
                   name="delta_main", alpha=0.05):
    """主估计 Δ（百分点）+ 区间 + 分档判定。"""
    spec = spec or load_spec()
    res = EstimateResult(name=name)
    domain_mask = np.asarray(domain_mask, dtype=bool)
    res.domain_n = int(domain_mask.sum())
    y = _paired_difference(merged, cls, domain_mask)

    in_dom = domain_mask
    # 不一致人数与权重和（PREREG：不一致人数是信息量诊断，非分母）
    disag = np.abs(y[in_dom]) > 0
    res.disagree_n = int(disag.sum())
    w = design.weight
    res.disagree_wsum = float(np.sum(w[in_dom][disag])) if res.disagree_n else 0.0
    res.denominator_weight = float(np.sum(w[in_dom]))

    # 行政门槛：不一致人数 <40 停止确证性判定（先于区间门槛）
    admin = spec["gates"]["admin_min_disagreements"]
    if res.domain_n == 0:
        res.singleton_strata = sum(
            1 for psus in design.strata_psus.values() if len(psus) == 1
        )
        res.status = STATUS_UNDEC
        res.decision = "undecidable"
        res.fail_reasons.append("empty_domain")
        if res.singleton_strata > 0:
            res.fail_reasons.append("singleton_stratum_in_design")
        return res
    if res.disagree_n < admin:
        res.status = STATUS_ADMIN_STOP
        res.decision = "undecidable"
        res.fail_reasons.append(
            f"disagreements_below_admin({res.disagree_n}<{admin})")

    est = domain_ratio_mean(design, y, domain_mask, spec, alpha=alpha,
                            psu_support_values=[-1.0, 1.0])
    res.point_pp = est.point_pp
    res.variance = est.variance
    res.se = est.se
    res.L, res.U = est.L, est.U
    res.df = est.df
    res.n_strata = est.n_strata_domain
    res.n_psu = est.n_psu_domain
    res.singleton_strata = est.singleton_strata
    res.direction_psu = {
        "ap_plus": len(est.psu_support.get(1.0, set())),   # AP 漏判多
        "ap_minus": len(est.psu_support.get(-1.0, set())), # OP 漏判多
    }
    res.fail_reasons.extend(est.fail_reasons)

    # 每个不一致方向占据的 PSU 数（PREREG：任一不一致方向仅 0 或 1 个
    # PSU 支撑即不可估）。存在不一致者（disagree_n>0）时两个方向都检查：
    # 某方向 0 人/0 PSU 同样按 direction_<方向>_psu_support_0 记录。
    if res.disagree_n > 0:
        for direction, cnt in res.direction_psu.items():
            if cnt < 2:
                res.fail_reasons.append(
                    f"direction_{direction}_psu_support_{cnt}")
    if "singleton_stratum_in_design" in est.fail_reasons:
        res.status = STATUS_UNDEC
        res.decision = "undecidable"
        return res
    if res.status == STATUS_ADMIN_STOP:
        # 行政停止已终止确证判定；仍记录上面算出的描述性量
        return res
    if not est.ok:
        res.status = STATUS_UNDEC
        res.decision = "undecidable"
        return res
    if any(r.startswith("direction_") for r in res.fail_reasons):
        res.status = STATUS_UNDEC
        res.decision = "undecidable"
        return res

    # 三档判定（未舍入端点，PREREG 判定标准）
    m = spec["gates"]["decision_margin_pp"]
    res.status, res.decision = decide(res.L, res.U, m)
    return res


def estimate_secondary(design: Design, merged, cls, domain_mask, spec, *,
                       alpha=0.05):
    """次要量（PREREG 主估计量·次要量；均不改变主判定）。

    每个量一行；失败保留一行写 NA + 原始分母 + 失败原因（不删组）。
    """
    spec = spec or load_spec()
    w = merged[spec["design"]["weight"]].to_numpy(dtype=float)
    dm = np.asarray(domain_mask, dtype=bool)
    rows = []

    def _ratio(name, y, denom_mask=None, denominator_note=""):
        dmask = dm if denom_mask is None else (dm & np.asarray(denom_mask, bool))
        est = domain_ratio_mean(design, np.asarray(y, dtype=float), dmask,
                                spec, alpha=alpha)
        denom_w = float(np.sum(w[dmask & np.isfinite(np.asarray(y, float))]))
        if est.ok:
            sec_status = "ok"
        elif "singleton_stratum_in_design" in est.fail_reasons:
            sec_status = STATUS_UNDEC
        else:
            sec_status = "failed"
        rows.append({
            "quantity": name, "domain_n": int(dmask.sum()),
            "denominator_weight": denom_w,
            "point": est.point if est.ok or np.isfinite(est.point) else np.nan,
            "point_pp": est.point_pp,
            "variance": est.variance, "se": est.se,
            "L_pp": est.L, "U_pp": est.U,
            "df": est.df, "n_strata": est.n_strata_domain,
            "n_psu": est.n_psu_domain,
            "status": sec_status,
            "fail_reasons": ";".join(est.fail_reasons),
            "note": denominator_note,
        })

    ap_m = np.where(dm, cls["ap_missed"].to_numpy(dtype=float), np.nan)
    op_m = np.where(dm, cls["op_missed"].to_numpy(dtype=float), np.nan)
    ap_ref = np.where(dm, cls["ap_ref_pos"].to_numpy(dtype=float), np.nan)
    op_ref = np.where(dm, cls["op_ref_pos"].to_numpy(dtype=float), np.nan)
    ap_ret = np.where(dm, cls["ap_retested"].to_numpy(dtype=float), np.nan)
    op_ret = np.where(dm, cls["op_retested"].to_numpy(dtype=float), np.nan)

    _ratio("missed_rate_ap", np.nan_to_num(ap_m))
    _ratio("missed_rate_op", np.nan_to_num(op_m))
    _ratio("refpos_rate_ap", np.nan_to_num(ap_ref))
    _ratio("refpos_rate_op", np.nan_to_num(op_ref))
    _ratio("retest_rate_ap", np.nan_to_num(ap_ret))
    _ratio("retest_rate_op", np.nan_to_num(op_ret))

    # 参考阳性者中的漏判比例：分母为本协议参考阳性者权重和
    ap_ref_dom = dm & (cls["ap_ref_pos"].to_numpy() == True)
    op_ref_dom = dm & (cls["op_ref_pos"].to_numpy() == True)
    _ratio("missed_given_refpos_ap",
           np.where(ap_ref_dom, cls["ap_missed"].to_numpy(dtype=float), np.nan),
           denom_mask=ap_ref_dom, denominator_note="AP 参考阳性者权重和")
    _ratio("missed_given_refpos_op",
           np.where(op_ref_dom, cls["op_missed"].to_numpy(dtype=float), np.nan),
           denom_mask=op_ref_dom, denominator_note="OP 参考阳性者权重和")

    y = _paired_difference(merged, cls, dm)
    in_dom_y = dm & np.isfinite(y)
    for val, tag in [(1.0, "ap_plus"), (-1.0, "ap_minus")]:
        sub = in_dom_y & (y == val)
        rows.append({
            "quantity": f"discordant_{tag}",
            "domain_n": int(sub.sum()),
            "denominator_weight": float(np.sum(w[sub])),
            "point": np.nan, "point_pp": np.nan,
            "variance": np.nan, "se": np.nan, "L_pp": np.nan, "U_pp": np.nan,
            "df": 0, "n_strata": 0, "n_psu": 0,
            "status": "count_only",
            "fail_reasons": "",
            "note": "原始人数与 MEC 权重和（诊断用，非分母）",
        })
    return rows


def _estimate_sensitivity(design: Design, merged, cls, final_mask, spec, *,
                          alpha=0.05):
    """敏感性分析（5 项，只在 sensitivity 阶段获准或合成模式下运行）。"""
    sensitivity = []
    unmed, unmed_counts = cls_mod.unmedicated_mask(
        merged, spec, domain=final_mask)
    sens_domains = [
        ("delta_unmedicated", final_mask & unmed,
         f"未服药域；无法确定者单列 {unmed_counts['undetermined']} 人"),
        ("delta_within_1440", final_mask & cls_mod.timewindow_mask(merged, spec),
         "BPAOMNTS 非缺失且 |.|<=1440"),
    ]
    for sname, dmask, note in sens_domains:
        r = estimate_delta(design, merged, cls, dmask, spec,
                           name=sname, alpha=alpha)
        sensitivity.append({"quantity": sname, "result": r, "note": note})

    # 阈值敏感性（两个各只改一项的版本，PREREG 敏感性分析）
    sens_spec_variants = [
        ("sens_trigger_140_90",
         {"trigger": {"sbp_ge": 140.0, "dbp_ge": 90.0}},
         "只把触发阈值换为 140/90，分类与参考保持冻结口径"),
        ("sens_classify_ref_130_80",
         {"classify": {"sbp_ge": 130.0, "dbp_ge": 80.0},
          "ref": {"mean_sbp_ge": 130.0, "mean_dbp_ge": 80.0}},
         "触发保持 130/80，规则末端分类和参考分类换为 130/80（ACC/AHA）"),
    ]
    for sname, kw, note in sens_spec_variants:
        cls2 = cls_mod.classify_frame(merged, spec, **kw)
        r = estimate_delta(design, merged, cls2, final_mask, spec,
                           name=sname, alpha=alpha)
        sensitivity.append({"quantity": sname, "result": r, "note": note})

    # 第 5 项敏感性分析：未加权（保留原分层与 PSU 结构，全设计单 PSU 层时同样记不可判定；
    # 照 docs/PREREG.md 第 63 行标注"不可推广到美国人群"）
    unw_design = Design(
        strata=design.strata,
        psu=design.psu,
        weight=np.ones_like(design.weight),
        psu_index=design.psu_index,
        strata_psus=design.strata_psus,
    )
    r_unw = estimate_delta(unw_design, merged, cls, final_mask, spec,
                           name="sens_unweighted", alpha=alpha)
    sensitivity.append({
        "quantity": "sens_unweighted",
        "result": r_unw,
        "note": "未加权（权重置 1，保留分层与 PSU 设计结构）；不可推广到美国人群",
    })
    return sensitivity, unmed_counts


def run_full_analysis(merged, spec=None, *, alpha=0.05,
                      trigger=None, classify=None, ref=None,
                      unweighted=False, name="main",
                      stage: str | None = None):
    """按放行阶段执行估计：主 Δ +（获准时）次要 +（获准时）敏感性。

    stage=None（默认，用于合成模式与单元测试）运行全部阶段；
    正式模式必须传入获准阶段：
      - "primary": 仅计算主分析（不计算次要、可靠性、敏感性含 sens_unweighted）
      - "secondary": 计算主分析 + 次要 + 可靠性（不计算敏感性）
      - "sensitivity": 计算全部（含 5 项敏感性与顺序分层）

    trigger/classify/ref/unweighted 只用于敏感性分析与合成测试；
    真实模式主分析必须全为默认（调用方保证，cli 做校验）。
    """
    if stage is not None and stage not in ("primary", "secondary", "sensitivity"):
        raise ValueError(f"unknown stage: {stage!r}")
    run_secondary = stage in (None, "secondary", "sensitivity")
    run_sensitivity = stage in (None, "sensitivity")

    spec = spec or load_spec()
    final_mask, flow, masks, cls = cls_mod.inclusion_domain(merged, spec)
    design = Design.build(merged, spec)
    if unweighted:
        design = Design(
            strata=design.strata, psu=design.psu,
            weight=np.ones_like(design.weight),
            psu_index=design.psu_index, strata_psus=design.strata_psus)
    if trigger or classify or ref:
        cls = cls_mod.classify_frame(merged, spec, trigger=trigger,
                                     classify=classify, ref=ref)

    main = estimate_delta(design, merged, cls, final_mask, spec,
                          name=f"delta_{name}", alpha=alpha)
    secondary = (
        estimate_secondary(design, merged, cls, final_mask, spec, alpha=alpha)
        if run_secondary else None
    )
    reliability = (
        estimate_reliability(design, merged, cls, final_mask, spec, alpha=alpha)
        if run_secondary else None
    )

    if run_sensitivity:
        sensitivity, unmed_counts = _estimate_sensitivity(
            design, merged, cls, final_mask, spec, alpha=alpha
        )
        # 顺序分层描述（只作描述，PREREG 敏感性分析）
        strata_order = cls_mod.order_strata(merged, spec)
        w = merged[spec["design"]["weight"]].to_numpy(dtype=float)
        order_desc = {}
        for tag in ["ap_first", "op_first", "missing_or_zero"]:
            m = final_mask & (strata_order == tag)
            order_desc[tag] = {"n": int(m.sum()),
                               "weight_sum": float(np.sum(w[m]))}
    else:
        sensitivity = None
        unmed_counts = None
        order_desc = None

    return {
        "flow": flow, "main": main, "secondary": secondary,
        "reliability": reliability,
        "sensitivity": sensitivity, "order_strata": order_desc,
        "unmed_counts": unmed_counts,
        "design_summary": {
            "n_psu_domain": main.n_psu, "n_strata_domain": main.n_strata,
            "df": main.df, "singleton_strata": main.singleton_strata,
            "direction_psu": main.direction_psu,
        },
    }
