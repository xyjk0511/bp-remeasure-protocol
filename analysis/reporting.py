"""正式结果写出（登记入口）与空白模板。

合同一.1：写正式结果的函数第一步调用放行函数；只有持 real Grant 且
阶段获准才写 results_formal/。合成模式输出一律带 _synthetic 后缀与
标记列，写 results/（G11：合成输出不得标成正式）。
合同六.3：全部结果先在独占暂存目录生成并验证，最后原子写出完成记录
（含应有工件精确集合和各自摘要）；完成记录无效则结果包不算正式结果。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import gate as gate_mod
from .reliability import RELIABILITY_COLUMNS
from .spec import load_spec

PROVENANCE_COL = "synthetic_data"

# ---- 分表行定义（单一来源）：模板与结果共用（修复 VERIFY_REPORT 第 9 条）
# 样本流：spec flow_rows + 安全排除 + 未服药三类计数 + 顺序分层三档计数。
ORDER_STRATA_ROWS = ["ap_first", "op_first", "missing_or_zero"]
SENSITIVITY_ITEMS = ["delta_unmedicated", "delta_within_1440",
                     "sens_trigger_140_90", "sens_classify_ref_130_80",
                     "sens_unweighted"]
# spec["secondary"]["items"] 里属于敏感性表/顺序描述、不进 secondary 表的项
_NON_SECONDARY_ROWS = set(SENSITIVITY_ITEMS) | {"order_strata_description"}


def sample_flow_stages(spec):
    """样本流全部行名（模板与结果共用同一份定义）。"""
    return list(spec["inclusion"]["flow_rows"]) + [
        "safety_excluded",
        "unmedicated_in_domain", "unmedicated_on_med",
        "unmedicated_undetermined",
        "order_ap_first_n", "order_op_first_n", "order_missing_or_zero_n"]


def secondary_table_items(spec):
    """真正写入 secondary 表的行（spec 次要量清单扣除敏感性/顺序描述项）。"""
    return [q for q in spec["secondary"]["items"]
            if q not in _NON_SECONDARY_ROWS]


def sample_flow_rows(results, spec):
    """按同一份行定义生成样本流行：flow dict + 未服药计数 + 顺序分层计数。"""
    flow = dict(results["flow"])
    unmed = results.get("unmed_counts") or {}
    order = results.get("order_strata") or {}
    flow["unmedicated_in_domain"] = unmed.get("in_domain")
    flow["unmedicated_on_med"] = unmed.get("on_med")
    flow["unmedicated_undetermined"] = unmed.get("undetermined")
    for tag in ORDER_STRATA_ROWS:
        flow[f"order_{tag}_n"] = (order.get(tag) or {}).get("n")
    return [{"stage": k, "n": flow.get(k)} for k in sample_flow_stages(spec)]



def _num(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return float(v)


def _int(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return int(v)


def _rows_main(main):
    return [{
        "quantity": main.name,
        "domain_n": _int(main.domain_n),
        "denominator_weight": _num(main.denominator_weight),
        "point_pp": _num(main.point_pp),
        "variance": _num(main.variance),
        "se": _num(main.se),
        "L_pp": _num(main.L), "U_pp": _num(main.U),
        "df": _int(main.df),
        "n_strata_domain": _int(main.n_strata),
        "n_psu_domain": _int(main.n_psu),
        "singleton_strata": _int(main.singleton_strata),
        "disagree_n": _int(main.disagree_n),
        "disagree_weight_sum": _num(main.disagree_wsum),
        "psu_ap_plus": _int(main.direction_psu.get("ap_plus")),
        "psu_ap_minus": _int(main.direction_psu.get("ap_minus")),
        "status": main.status,
        "decision": main.decision,
        "fail_reasons": ";".join(main.fail_reasons),
        "unit": "percentage_points",
    }]


def _rows_secondary(rows):
    out = []
    for r in rows:
        out.append({
            "quantity": r["quantity"], "domain_n": _int(r["domain_n"]),
            "denominator_weight": _num(r["denominator_weight"]),
            "point": _num(r["point"]), "point_pp": _num(r["point_pp"]),
            "variance": _num(r["variance"]), "se": _num(r["se"]),
            "L_pp": _num(r["L_pp"]), "U_pp": _num(r["U_pp"]),
            "df": _int(r["df"]), "n_strata": _int(r["n_strata"]),
            "n_psu": _int(r["n_psu"]), "status": r["status"],
            "fail_reasons": r["fail_reasons"], "note": r["note"],
            "unit": "fraction_or_count",
        })
    return out


def _rows_sensitivity(items):
    out = []
    for it in items:
        r = it["result"]
        out.append({
            "quantity": it["quantity"], "domain_n": _int(r.domain_n),
            "point_pp": _num(r.point_pp),
            "L_pp": _num(r.L), "U_pp": _num(r.U),
            "df": _int(r.df), "n_psu_domain": _int(r.n_psu),
            "disagree_n": _int(r.disagree_n),
            "status": r.status, "decision": r.decision,
            "fail_reasons": ";".join(r.fail_reasons),
            "note": it["note"], "unit": "percentage_points",
        })
    return out


def _rows_reliability(rows):
    out = []
    for r in rows:
        out.append({
            "quantity": r["quantity"],
            "n": _int(r["n"]),
            "events": _int(r["events"]),
            "p": _num(r["p"]),
            "se": _num(r["se"]),
            "deff": _num(r["deff"]),
            "n_eff": _num(r["n_eff"]),
            "df": _int(r["df"]),
            "n_eff_df_adjusted": _num(r["n_eff_df_adjusted"]),
            "kg_lower": _num(r["kg_lower"]),
            "kg_upper": _num(r["kg_upper"]),
            "abs_width": _num(r["abs_width"]),
            "rel_width_pct": _num(r["rel_width_pct"]),
            "rel_width_complement_pct": _num(r["rel_width_complement_pct"]),
            "presentation": r["presentation"],
            "complement_unreliable": bool(r["complement_unreliable"]),
        })
    return out


def _rows_failure_status(main, secondary, sensitivity):
    """失败状态表：每行一个失败/停止分支（预注册规定的编码）。

    只收有失败原因（fail_reasons 非空）或明确停止状态（行政停止、
    不可判定）的条目：确证性结论 equivalent_margin / out_of_margin /
    insufficient 且原因为空的不进失败表；count_only 诊断行也不进
    （修复 VERIFY_REPORT 第 9 条）。
    """
    out = []
    if main.fail_reasons or main.status in ("undecidable",
                                            "admin_stop_below_40"):
        out.append({"scope": "main", "quantity": main.name,
                    "status": main.status,
                    "reasons": ";".join(main.fail_reasons)})
    for r in secondary:
        if r["fail_reasons"] or r["status"] in ("failed", "undecidable"):
            out.append({"scope": "secondary", "quantity": r["quantity"],
                        "status": r["status"], "reasons": r["fail_reasons"]})
    for it in sensitivity:
        r = it["result"]
        if r.fail_reasons or r.status in ("undecidable",
                                          "admin_stop_below_40"):
            out.append({"scope": "sensitivity", "quantity": it["quantity"],
                        "status": r.status,
                        "reasons": ";".join(r.fail_reasons)})
    return out


def tables_from_results(results, spec, *, synthetic: bool):
    main = results["main"]
    t = spec["outputs"]["tables"]
    suffix = spec["outputs"]["synthetic_suffix"] if synthetic else ""
    secondary = results.get("secondary")
    reliability = results.get("reliability")
    sensitivity = results.get("sensitivity")
    order_strata = results.get("order_strata")

    tables = {}
    tables[f"{t['main_result']}{suffix}.csv"] = pd.DataFrame(_rows_main(main))
    tables[f"{t['sample_flow']}{suffix}.csv"] = pd.DataFrame(
        sample_flow_rows(results, spec))
    if secondary is not None:
        tables[f"{t['secondary']}{suffix}.csv"] = pd.DataFrame(
            _rows_secondary(secondary))
    if reliability is not None:
        tables[f"{t['reliability']}{suffix}.csv"] = pd.DataFrame(
            _rows_reliability(reliability),
            columns=RELIABILITY_COLUMNS)
    if sensitivity is not None:
        tables[f"{t['sensitivity']}{suffix}.csv"] = pd.DataFrame(
            _rows_sensitivity(sensitivity))
    tables[f"{t['failure_status']}{suffix}.csv"] = pd.DataFrame(
        _rows_failure_status(main, secondary or [], sensitivity or []),
        columns=["scope", "quantity", "status", "reasons"])
    # 顺序分层描述单列一行进 secondary 表之外的描述表（仅在敏感性阶段计算时写出）
    if order_strata is not None:
        tables[f"order_strata{suffix}.csv"] = pd.DataFrame([
            {"order": k, "n": v["n"], "weight_sum": v["weight_sum"]}
            for k, v in order_strata.items()])
    if synthetic:
        for name, df in tables.items():
            df[PROVENANCE_COL] = True
    meta = {
        "synthetic": bool(synthetic),
        "run_id": "synthetic" if synthetic else None,
        "tables": sorted(tables),
    }
    return tables, meta


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_results(grant, tables: dict, meta: dict, out_dir, *, mode):
    """唯一正式写入入口（登记入口清单）。

    mode="synthetic"：写 out_dir（results/ 下），文件名必须带合成后缀，
    且每表已有合成标记列。
    mode="real"：必须持 real Grant；写入前目录必须不存在或为空
    （G12：正式输出目录含子目录和隐藏文件里不得有预先存在的文件）；
    暂存 -> 验证 -> 原子提交 -> 写完成记录。
    """
    if mode == "real":
        g = grant
        if g is None or getattr(g, "mode", None) != "real":
            raise gate_mod.GateRejection(
                gate_mod.E_NO_RELEASE,
                "formal write without a real-mode grant")
        if meta.get("synthetic"):
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                "synthetic-tagged artifact cannot be committed as formal")
    else:
        g = gate_mod.synthetic_grant()
        if not meta.get("synthetic"):
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                "synthetic-mode write requires the synthetic tag")

    out = Path(out_dir)
    if mode == "real":
        if out.exists():
            preexisting = [p for p in out.rglob("*")]
            if preexisting:
                raise gate_mod.GateRejection(
                    gate_mod.E_OUTPUT_DIRTY,
                    f"formal output dir not empty: "
                    f"{[str(p) for p in preexisting[:5]]}")
    out.mkdir(parents=True, exist_ok=mode == "synthetic")

    staged = Path(tempfile.mkdtemp(prefix=".stage_", dir=out.parent))
    try:
        digests = {}
        for name, df in tables.items():
            if mode == "real" and PROVENANCE_COL in df.columns:
                raise gate_mod.GateRejection(
                    gate_mod.E_PROVENANCE,
                    f"formal table {name} carries synthetic flag")
            if mode == "synthetic" and PROVENANCE_COL not in df.columns:
                raise gate_mod.GateRejection(
                    gate_mod.E_PROVENANCE,
                    f"synthetic table {name} missing synthetic flag")
            path = staged / name
            df.to_csv(path, index=False)
            digests[name] = _sha(path.read_bytes())
        completion = {
            "mode": mode, "run_id": meta.get("run_id"),
            "tables": digests,
        }
        (staged / "_completion.json").write_text(
            json.dumps(completion, indent=1, ensure_ascii=False),
            encoding="utf-8")
        # 验证暂存内容后原子提交：逐文件移入
        for name in digests:
            src = staged / name
            dst = out / name
            if _sha(src.read_bytes()) != digests[name]:
                raise gate_mod.GateRejection(
                    gate_mod.E_NOT_COMMITTED, f"stage verify failed: {name}")
            os.replace(src, dst)
        os.replace(staged / "_completion.json", out / "_completion.json")
    finally:
        for p in staged.glob("*"):
            p.unlink(missing_ok=True)
        staged.rmdir()
    return out


def blank_templates(spec, out_dir):
    """空白结果表与失败状态表模板（列名、行、单位齐全，数值留空）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = spec["outputs"]["tables"]
    cols_main = list(_rows_main(_blank_main()))[0].keys()
    pd.DataFrame(columns=cols_main).to_csv(
        out / f"{t['main_result']}_blank.csv", index=False)
    _flow_stages = sample_flow_stages(spec)
    pd.DataFrame({"stage": _flow_stages,
                  "n": [None] * len(_flow_stages)}
                 ).to_csv(out / f"{t['sample_flow']}_blank.csv", index=False)
    pd.DataFrame({"quantity": secondary_table_items(spec),
                  "domain_n": None, "denominator_weight": None,
                  "point": None, "point_pp": None, "variance": None,
                  "se": None, "L_pp": None, "U_pp": None,
                  "df": None, "n_strata": None, "n_psu": None,
                  "status": None, "fail_reasons": None,
                  "note": None, "unit": "fraction_or_count"}
                 ).to_csv(out / f"{t['secondary']}_blank.csv", index=False)
    sens_items = list(SENSITIVITY_ITEMS)
    pd.DataFrame({"quantity": sens_items, "domain_n": None,
                  "point_pp": None, "L_pp": None, "U_pp": None,
                  "df": None, "n_psu_domain": None,
                  "disagree_n": None, "status": None, "decision": None,
                  "fail_reasons": None, "note": None,
                  "unit": "percentage_points"}
                 ).to_csv(out / f"{t['sensitivity']}_blank.csv", index=False)
    pd.DataFrame(columns=["scope", "quantity", "status", "reasons"]
                 ).to_csv(out / f"{t['failure_status']}_blank.csv",
                          index=False)
    pd.DataFrame({"order": list(ORDER_STRATA_ROWS),
                  "n": None, "weight_sum": None}
                 ).to_csv(out / "order_strata_blank.csv", index=False)
    rel_items = spec["reliability"]["proportion_quantities"]
    rel_blank = {col: [None] * len(rel_items) for col in RELIABILITY_COLUMNS}
    rel_blank["quantity"] = list(rel_items)
    pd.DataFrame(rel_blank, columns=RELIABILITY_COLUMNS).to_csv(
        out / f"{t['reliability']}_blank.csv", index=False)
    return out


def _blank_main():
    class M:
        name = "delta_main"
        domain_n = denominator_weight = point_pp = variance = se = L = U = \
            disagree_wsum = None
        df = n_strata = n_psu = singleton_strata = disagree_n = None
        direction_psu = {}
        status = decision = fail_reasons = ""
        fail_reasons = []
    return M()
