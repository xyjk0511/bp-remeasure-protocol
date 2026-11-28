"""冻结规则与参考标准的逐人分类（PREREG"冻结的规则与参考标准"）。

所有阈值、槽位、界值只从 spec.json 取（合同四：唯一权威）。
返回逐人分类表：reference positive、rule positive、missed、retest（触发）。
缺失或越界读数在本模块保持 NaN/False，由纳入域先行处理——本模块
不在此作纳排裁决；传入的应已按域筛好或调用方自行解释 missing flags。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import load_spec


def _reading_ok(v, spec):
    lo = spec["inclusion"]["reading_bounds"]["lower_exclusive"]
    hi = spec["inclusion"]["reading_bounds"]["upper_inclusive"]
    return np.isfinite(v) and lo < v <= hi


def classify_person(row, spec, *, trigger=None, classify=None, ref=None):
    """单行分类。返回 dict。

    trigger/classify/ref 允许在合成模式和敏感性分析里覆盖；
    真实模式调用方不得传（由 analysis 控制，合同四.1）。
    """
    trig = trigger or spec["rule"]["trigger"]
    cls = classify or spec["rule"]["classify"]
    rf = ref or spec["rule"]["reference"]

    ap = {k: row.get(k) for k in spec["inclusion"]["ap_readings"]}
    op = {k: row.get(k) for k in spec["inclusion"]["op_readings"]}
    return {
        "ap": _classify_protocol(
            ap["BPXSY1"], ap["BPXDI1"], ap["BPXSY2"], ap["BPXDI2"],
            ap["BPXSY3"], ap["BPXDI3"], trig, cls, rf, spec),
        "op": _classify_protocol(
            op["BPXOSY1"], op["BPXODI1"], op["BPXOSY2"], op["BPXODI2"],
            op["BPXOSY3"], op["BPXODI3"], trig, cls, rf, spec),
    }


def _classify_protocol(s1, d1, s2, d2, s3, d3, trig, cls, rf, spec):
    readings = [s1, d1, s2, d2, s3, d3]
    complete = all(_reading_ok(v, spec) for v in readings)
    out = {"complete": complete}
    if not complete:
        out.update({"rule_positive": None, "ref_positive": None,
                    "missed": None, "retested": None})
        return out
    triggered = (s1 >= trig["sbp_ge"]) or (d1 >= trig["dbp_ge"])
    rs, rd = (s2, d2) if triggered else (s1, d1)
    rule_pos = (rs >= cls["sbp_ge"]) or (rd >= cls["dbp_ge"])
    # 参考均值比较前不取整（PREREG）：半毫米均值直接比
    ref_pos = ((s2 + s3) / 2.0 >= rf["mean_sbp_ge"]) or \
              ((d2 + d3) / 2.0 >= rf["mean_dbp_ge"])
    out.update({
        "rule_positive": bool(rule_pos),
        "ref_positive": bool(ref_pos),
        "missed": bool(ref_pos and not rule_pos),
        "retested": bool(triggered),
    })
    return out


def classify_frame(df, spec=None, *, trigger=None, classify=None, ref=None):
    """逐人分类。df 含全部读数列；输出带 _ap/_op 后缀的列。"""
    spec = spec or load_spec()
    ap_cols = spec["inclusion"]["ap_readings"]
    op_cols = spec["inclusion"]["op_readings"]
    trig = trigger or spec["rule"]["trigger"]
    cls = classify or spec["rule"]["classify"]
    rf = ref or spec["rule"]["reference"]

    res = {}
    for proto, cols, pre in [("ap", ap_cols, "ap"), ("op", op_cols, "op")]:
        s1, d1, s2, d2, s3, d3 = (df[c] for c in cols)
        lo = spec["inclusion"]["reading_bounds"]["lower_exclusive"]
        hi = spec["inclusion"]["reading_bounds"]["upper_inclusive"]
        ok = np.logical_and.reduce(
            [np.isfinite(df[c].to_numpy(dtype=float)) &
             (df[c].to_numpy(dtype=float) > lo) &
             (df[c].to_numpy(dtype=float) <= hi) for c in cols])
        triggered = (s1 >= trig["sbp_ge"]) | (d1 >= trig["dbp_ge"])
        rs = np.where(triggered, s2, s1)
        rd = np.where(triggered, d2, d1)
        rule_pos = (rs >= cls["sbp_ge"]) | (rd >= cls["dbp_ge"])
        ref_pos = ((s2 + s3) / 2.0 >= rf["mean_sbp_ge"]) | \
                  ((d2 + d3) / 2.0 >= rf["mean_dbp_ge"])
        res[f"{pre}_complete"] = ok
        res[f"{pre}_rule_pos"] = np.where(ok, rule_pos, np.nan)
        res[f"{pre}_ref_pos"] = np.where(ok, ref_pos, np.nan)
        res[f"{pre}_missed"] = np.where(ok, ref_pos & ~rule_pos, np.nan)
        res[f"{pre}_retested"] = np.where(ok, triggered, np.nan)
    out = pd.DataFrame(res, index=df.index)
    return out


def inclusion_domain(df, spec=None):
    """主域掩码与样本流（PREREG 纳入/排除）。

    返回 (domain_mask, flow dict, per-step masks)。流程：
    MEC 总样本 -> 成人 -> 完整读数(0<值≤300, 12 个槽均非缺失)
    -> DBP 零值排除（上一步已含；单列展示）-> 已知孕排除 -> 安全排除
    -> 最终分析域。样本流行按 PREREG 人数记录条。
    """
    spec = spec or load_spec()
    inc = spec["inclusion"]
    n0 = len(df)
    adult = df["RIDAGEYR"].to_numpy(dtype=float) >= inc["min_age_years"]
    adult = (np.isfinite(df["RIDAGEYR"].to_numpy(dtype=float)) & adult)
    wpos = df["WTMEC2YR"].to_numpy(dtype=float) > 0
    wpos = (np.isfinite(df["WTMEC2YR"].to_numpy(dtype=float)) & wpos)
    des = np.isfinite(df["SDMVSTRA"].to_numpy(dtype=float)) & \
          np.isfinite(df["SDMVPSU"].to_numpy(dtype=float))

    cls = classify_frame(df, spec)
    complete = cls["ap_complete"].to_numpy() & cls["op_complete"].to_numpy()
    # DBP 零值排除是 complete 的子集表现：complete 含 0<DBP≤300
    prelim = adult & wpos & des & complete
    preg = df["RIDEXPRG"].to_numpy(dtype=float)
    known_preg = np.isfinite(preg) & (preg == inc["pregnancy"]["exclude_value"])
    after_preg = prelim & ~known_preg
    safe = df["PEASCCT1"].to_numpy(dtype=float) if "PEASCCT1" in df.columns \
        else np.full(len(df), np.nan)
    safety_excl = np.isfinite(safe) & \
        (safe == inc["safety_exclusion"]["exclude_value"])
    final = after_preg & ~safety_excl

    # RIDEXPRG 按原编码分别计数（PREREG：1 被排除，2、3、空白保留），
    # 针对"排除已知孕妇"这一步之前的人数（prelim），四档之和必等于 prelim 人数
    pre_preg_n = int(prelim.sum())
    c_preg_1 = int((prelim & np.isfinite(preg) & (preg == 1)).sum())
    c_preg_2 = int((prelim & np.isfinite(preg) & (preg == 2)).sum())
    c_preg_3 = int((prelim & np.isfinite(preg) & (preg == 3)).sum())
    c_preg_blank = int((prelim & ~np.isfinite(preg)).sum())
    assert c_preg_1 + c_preg_2 + c_preg_3 + c_preg_blank == pre_preg_n, (
        f"RIDEXPRG counts ({c_preg_1}+{c_preg_2}+{c_preg_3}+{c_preg_blank}) "
        f"!= pre-pregnancy count ({pre_preg_n})"
    )

    # 样本流（PREREG 人数记录条）：MEC 总样本、成人、完整读数、
    # DBP 零值排除、已知孕排除（旁列 RIDEXPRG 四档）、安全排除、最终分析域。
    # MEC 总样本与成人两项按有限正 MEC 权重计（PREREG 主域要求 WTMEC2YR>0；
    # 修复 VERIFY_REPORT 第 6 条：封存代码把零权重记录也计入）。
    # "仅因舒张压为零排除" = 允许 DBP=0 与要求 DBP>0 两个完整读数域人数之差：
    # 在其余条件（成人∩正权∩设计∩其余槽位完整）相同的前提下，仅把 DBP=0
    # 视作可记录值时会多保留的人数——缺读数且 DBP=0 的人不归入此项。
    sbp_cols = [c for c in inc["ap_readings"] + inc["op_readings"] if "SY" in c]
    dbp_cols = [c for c in inc["ap_readings"] + inc["op_readings"] if "DI" in c]
    lo = inc["reading_bounds"]["lower_exclusive"]
    hi = inc["reading_bounds"]["upper_inclusive"]
    sbp_ok = np.ones(len(df), dtype=bool)
    for c in sbp_cols:
        v = df[c].to_numpy(dtype=float)
        sbp_ok &= np.isfinite(v) & (v > lo) & (v <= hi)
    dbp_finite = np.ones(len(df), dtype=bool)
    dbp_ok = np.ones(len(df), dtype=bool)
    # 除"等于下界（0）"之外全部合格的 DBP 掩码：把每个槽的合格条件
    # 放宽为 (v > lo) | (v == lo)，即 v >= lo 且 <= hi；零值单独标出。
    dbp_ok_relaxed = np.ones(len(df), dtype=bool)
    for c in dbp_cols:
        v = df[c].to_numpy(dtype=float)
        dbp_finite &= np.isfinite(v)
        ok_strict = np.isfinite(v) & (v > lo) & (v <= hi)
        dbp_ok &= ok_strict
        dbp_ok_relaxed &= np.isfinite(v) & (v >= lo) & (v <= hi)
    # "允许零值"域 = 其余读数在"允许零值"口径下全部合格（零值被放过，
    # 但其他槽的有限越界、缺失仍排除）；"要求 DBP>0"域维持严格口径。
    dom_dbp0_allowed = adult & wpos & des & sbp_ok & dbp_ok_relaxed
    dom_dbp0_required = adult & wpos & des & sbp_ok & dbp_ok
    flow = {
        "mec_total": int(wpos.sum()),
        "adults": int((adult & wpos).sum()),
        "complete_readings": pre_preg_n,
        "dbp_zero_excluded": int(dom_dbp0_allowed.sum() - dom_dbp0_required.sum()),
        "known_pregnant_excluded": int((prelim & known_preg).sum()),
        "ridexprg_1_excluded": c_preg_1,
        "ridexprg_2_retained": c_preg_2,
        "ridexprg_3_retained": c_preg_3,
        "ridexprg_blank_retained": c_preg_blank,
        "safety_excluded": int((after_preg & safety_excl).sum()),
        "final_domain": int(final.sum()),
    }
    masks = {"adult": adult, "wpos": wpos, "design": des,
             "complete": complete, "known_preg": known_preg,
             "safety_excl": safety_excl, "final": final}
    return final, flow, masks, cls


def unmedicated_mask(df, spec=None, domain=None):
    """未服药敏感性域（PREREG 纳入/排除·服药者）。

    入域：BPQ020=2，或 BPQ020=1 且 BPQ040A=2，或 BPQ040A=1 且 BPQ050A=2。
    其余（空白、拒答、不知道、BPQ050A=1 现服药、无法确定）不进入。
    返回 (mask, counts)：counts 记单列人数。

    domain（主域 final_mask）给定时，三类状态计数都限定在主域内
    （修复 VERIFY_REPORT 第 3 条：封存代码把主域外人员也计入
    "无法确定者单列"）。返回的 in_dom 掩码仍是逐人问卷分类、
    不含 domain 限定（调用方负责 & domain，与敏感性域口径一致）。
    """
    spec = spec or load_spec()
    q20 = df["BPQ020"].to_numpy(dtype=float) if "BPQ020" in df.columns else \
        np.full(len(df), np.nan)
    q40 = df["BPQ040A"].to_numpy(dtype=float) if "BPQ040A" in df.columns else \
        np.full(len(df), np.nan)
    q50 = df["BPQ050A"].to_numpy(dtype=float) if "BPQ050A" in df.columns else \
        np.full(len(df), np.nan)
    in_dom = (q20 == 2) | ((q20 == 1) & (q40 == 2)) | ((q40 == 1) & (q50 == 2))
    # 确定在服药（现服药）：BPQ050A=1
    on_med = q50 == 1
    undetermined = ~in_dom & ~on_med
    scope = np.ones(len(df), dtype=bool) if domain is None \
        else np.asarray(domain, dtype=bool)
    return in_dom, {"in_domain": int((in_dom & scope).sum()),
                    "on_med": int((on_med & scope).sum()),
                    "undetermined": int((undetermined & scope).sum())}


def timewindow_mask(df, spec=None):
    spec = spec or load_spec()
    lim = spec["inclusion"]["timewindow_domain"]["abs_max_minutes"]
    v = df["BPAOMNTS"].to_numpy(dtype=float) if "BPAOMNTS" in df.columns else \
        np.full(len(df), np.nan)
    return np.isfinite(v) & (np.abs(v) <= lim)


def order_strata(df, spec=None):
    """顺序分层（PREREG 敏感性分析）：正=AP 先测，负=OP 先测；0 和缺失单列。"""
    v = df["BPAOMNTS"].to_numpy(dtype=float) if "BPAOMNTS" in df.columns else \
        np.full(len(df), np.nan)
    out = np.full(len(df), "missing_or_zero", dtype=object)
    out[np.isfinite(v) & (v > 0)] = "ap_first"
    out[np.isfinite(v) & (v < 0)] = "op_first"
    return out
