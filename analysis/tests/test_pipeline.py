"""全管道与模板输出测试：合成 XPT -> 合并 -> 域 -> 估计 -> 表。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import inclusion_domain, order_strata, \
    timewindow_mask, unmedicated_mask
from analysis.estimate import run_full_analysis
from analysis.loader import load_input_frames
from analysis.reporting import (blank_templates, tables_from_results,
                                write_results)
from analysis.spec import load_spec
from analysis.synth import make_frames, person_with_readings

SPEC = load_spec()


def test_full_pipeline_on_synthetic_frames(synth_frames):
    merged = load_input_frames(None, spec=SPEC, mode="synthetic",
                               synthetic_frames=synth_frames)
    assert len(merged) == 60
    results = run_full_analysis(merged, SPEC)
    assert results["flow"]["final_domain"] == 60
    assert results["flow"]["mec_total"] == 60
    # 两协议读数相同 -> Δ=0 且不一致 0 -> 行政停止（<40）
    main = results["main"]
    assert main.disagree_n == 0
    assert main.status == "admin_stop_below_40"


def test_pipeline_via_xpt_files(synth_xpt_dir):
    """从磁盘上的合成 XPT 读取（经合成模式读取入口）。"""
    merged = load_input_frames(None, spec=SPEC, mode="synthetic",
                               synthetic_frames=synth_xpt_dir["paths"])
    assert len(merged) == 60
    assert merged["SEQN"].is_unique


def test_sample_flow_counts(spec):
    """样本流各阶段计数：未成年、零权重、缺读数、DBP=0、孕、安全排除。"""
    rng = np.random.default_rng(5)
    clean = (110, 70, 112, 72, 108, 71)
    rows = []
    s = 900200
    rows.append(person_with_readings(s, clean, clean, rng))          # 入域
    r2 = person_with_readings(s + 1, clean, clean, rng)
    r2["RIDAGEYR"] = 12.0                                            # 未成年
    rows.append(r2)
    r3 = person_with_readings(s + 2, clean, clean, rng)
    r3["WTMEC2YR"] = 0.0                                             # 零权重
    rows.append(r3)
    r4 = person_with_readings(s + 3,
                              (np.nan, 70, 112, 72, 108, 71), clean, rng)
    rows.append(r4)                                                  # 缺读数
    r5 = person_with_readings(s + 4, (110, 0, 112, 72, 108, 71),
                              clean, rng)
    rows.append(r5)                                                  # DBP=0
    r6 = person_with_readings(s + 5, clean, clean, rng)
    r6["RIDEXPRG"] = 1.0                                             # 已知孕
    rows.append(r6)
    r7 = person_with_readings(s + 6, clean, clean, rng)
    r7["PEASCCT1"] = 1.0                                             # 安全排除
    rows.append(r7)
    frames = make_frames(rows, spec)
    merged = load_input_frames(None, spec=spec, mode="synthetic",
                               synthetic_frames=frames)
    final, flow, masks, cls = inclusion_domain(merged, spec)
    # 修复第 6 条后 MEC 总样本与成人两项按有限正 MEC 权重计：r3（WTMEC2YR=0）
    # 不计入这两项（旧断言 7/6 是封存代码的错误口径，输入不变；新断言在旧实现上失败）。
    assert flow["mec_total"] == 6
    assert flow["adults"] == 5
    # 完整读数步是 成人∩正权∩设计∩12 读数完整 的交集：s、r6、r7 三人
    #（r3 零权已被前一步排除，r2 未成年排除，r4 缺槽排除，r5 DBP=0 排除）
    assert flow["complete_readings"] == 3
    assert flow["dbp_zero_excluded"] == 1
    assert flow["known_pregnant_excluded"] == 1
    assert flow["ridexprg_1_excluded"] == 1
    assert flow["ridexprg_2_retained"] == 0
    assert flow["ridexprg_3_retained"] == 0
    assert flow["ridexprg_blank_retained"] == 2
    assert (flow["ridexprg_1_excluded"] + flow["ridexprg_2_retained"]
            + flow["ridexprg_3_retained"] + flow["ridexprg_blank_retained"]
            == flow["complete_readings"])
    assert flow["safety_excluded"] == 1
    assert flow["final_domain"] == 1


def test_sample_flow_ridexprg_four_level_counts(spec):
    """R3：RIDEXPRG 四档（1/2/3/空白）按原编码分别计数进样本流表，
    四档之和等于排除已知孕妇这一步之前的人数。"""
    rng = np.random.default_rng(2026)
    clean = (110.0, 70.0, 112.0, 72.0, 108.0, 71.0)
    rows = []
    seqn = 905000
    # 15 名通过 prelim 的受检者：RIDEXPRG 1(2人), 2(4人), 3(3人), 空白(6人)
    preg_codes = [1.0] * 2 + [2.0] * 4 + [3.0] * 3 + [np.nan] * 6
    for idx, code in enumerate(preg_codes):
        r = person_with_readings(
            seqn + idx, clean, clean, rng,
            strata=126 + (idx % 2), psu=1 + ((idx // 2) % 2),
        )
        r["RIDEXPRG"] = code
        rows.append(r)
    # 2 名在 prelim 之前已被排除的记录（不应计入四档）
    r_minor = person_with_readings(seqn + 100, clean, clean, rng, strata=126, psu=1)
    r_minor["RIDAGEYR"] = 15.0
    r_minor["RIDEXPRG"] = 1.0
    rows.append(r_minor)
    r_miss = person_with_readings(
        seqn + 101, (np.nan, 70.0, 112.0, 72.0, 108.0, 71.0), clean, rng,
        strata=126, psu=2,
    )
    r_miss["RIDEXPRG"] = 2.0
    rows.append(r_miss)

    frames = make_frames(rows, spec)
    merged = load_input_frames(
        None, spec=spec, mode="synthetic", synthetic_frames=frames
    )
    results = run_full_analysis(merged, spec)
    tables, _meta = tables_from_results(results, spec, synthetic=True)
    sf = tables["sample_flow_synthetic.csv"]
    by_stage = dict(zip(sf["stage"], sf["n"]))

    assert by_stage["complete_readings"] == 15
    assert by_stage["known_pregnant_excluded"] == 2
    assert by_stage["ridexprg_1_excluded"] == 2
    assert by_stage["ridexprg_2_retained"] == 4
    assert by_stage["ridexprg_3_retained"] == 3
    assert by_stage["ridexprg_blank_retained"] == 6
    assert (
        by_stage["ridexprg_1_excluded"]
        + by_stage["ridexprg_2_retained"]
        + by_stage["ridexprg_3_retained"]
        + by_stage["ridexprg_blank_retained"]
        == by_stage["complete_readings"]
    )
    assert by_stage["final_domain"] == 13
    # 四档在表里紧跟在 known_pregnant_excluded 旁边
    stages = list(sf["stage"])
    kp_idx = stages.index("known_pregnant_excluded")
    assert stages[kp_idx + 1 : kp_idx + 5] == [
        "ridexprg_1_excluded",
        "ridexprg_2_retained",
        "ridexprg_3_retained",
        "ridexprg_blank_retained",
    ]


def test_unmedicated_domain_rules(spec):
    """未服药域三个入域路径 + 现服药排除 + 无法确定单列。"""
    rng = np.random.default_rng(6)
    clean = (110, 70, 112, 72, 108, 71)
    rows = []
    s = 900300
    r = person_with_readings(s, clean, clean, rng)
    r["BPQ020"] = 2.0                                 # 从未被告知 -> 入域
    rows.append(r)
    r = person_with_readings(s + 1, clean, clean, rng)
    r["BPQ020"], r["BPQ040A"] = 1.0, 2.0              # 被告知不需服 -> 入域
    rows.append(r)
    r = person_with_readings(s + 2, clean, clean, rng)
    r["BPQ020"], r["BPQ040A"], r["BPQ050A"] = 1.0, 1.0, 2.0  # 曾需服现未服
    rows.append(r)
    r = person_with_readings(s + 3, clean, clean, rng)
    r["BPQ020"], r["BPQ040A"], r["BPQ050A"] = 1.0, 1.0, 1.0  # 现服药 -> 排除
    rows.append(r)
    r = person_with_readings(s + 4, clean, clean, rng)
    r["BPQ020"], r["BPQ040A"], r["BPQ050A"] = 1.0, 7.0, np.nan  # 拒答
    rows.append(r)
    frames = make_frames(rows, spec)
    merged = load_input_frames(None, spec=spec, mode="synthetic",
                               synthetic_frames=frames)
    m, counts = unmedicated_mask(merged, spec)
    assert counts["in_domain"] == 3
    assert counts["on_med"] == 1
    assert counts["undetermined"] == 1


def test_timewindow_and_order(spec):
    rng = np.random.default_rng(8)
    clean = (110, 70, 112, 72, 108, 71)
    rows = []
    for i, m in enumerate([30.0, -30.0, 2000.0, 0.0, np.nan]):
        r = person_with_readings(900400 + i, clean, clean, rng)
        r["BPAOMNTS"] = m
        rows.append(r)
    frames = make_frames(rows, spec)
    merged = load_input_frames(None, spec=spec, mode="synthetic",
                               synthetic_frames=frames)
    tw = timewindow_mask(merged, spec)
    assert tw.tolist() == [True, True, False, True, False]
    order = order_strata(merged, spec)
    assert list(order) == ["ap_first", "op_first", "ap_first",
                           "missing_or_zero", "missing_or_zero"]


def test_sensitivity_variants_classify(spec):
    """触发 140/90 版本：S1=135 不再触发（主版本触发）。"""
    from analysis.classify import classify_person
    rd = {"BPXSY1": 135, "BPXDI1": 70, "BPXSY2": 100, "BPXDI2": 60,
          "BPXSY3": 100, "BPXDI3": 60,
          "BPXOSY1": 135, "BPXODI1": 70, "BPXOSY2": 100, "BPXODI2": 60,
          "BPXOSY3": 100, "BPXODI3": 60}
    base = classify_person(rd, spec)
    assert base["ap"]["retested"] is True      # 135>=130
    alt = classify_person(rd, spec,
                          trigger={"sbp_ge": 140.0, "dbp_ge": 90.0})
    assert alt["ap"]["retested"] is False      # 135<140 不触发
    # 分类/参考 130/80 版本
    # 触发保持 130/80：S1=135 触发 -> 用第 2 读；让第 2 读 132 证明
    # 分类阈值 130 下规则阳性（主版本 140 下阴性），参考均值也阳性
    rd2 = dict(rd)
    rd2.update({"BPXSY2": 132, "BPXSY3": 131})
    alt2 = classify_person(rd2, spec,
                           classify={"sbp_ge": 130.0, "dbp_ge": 80.0},
                           ref={"mean_sbp_ge": 130.0,
                                "mean_dbp_ge": 80.0})
    base2 = classify_person(rd2, spec)
    assert alt2["ap"]["rule_positive"] is True    # (S2,D2)=(132,60), >=130
    assert base2["ap"]["rule_positive"] is False  # 主版本 132<140
    # 参考 (132+131)/2=131.5>=130 -> 参考阳性（主版本 140 下阴性）
    assert alt2["ap"]["ref_positive"] is True
    assert base2["ap"]["ref_positive"] is False


def test_tables_and_templates(tmp_path, synth_frames):
    merged = load_input_frames(None, spec=SPEC, mode="synthetic",
                               synthetic_frames=synth_frames)
    results = run_full_analysis(merged, SPEC)
    tables, meta = tables_from_results(results, SPEC, synthetic=True)
    meta["synthetic"] = True
    out = write_results(None, tables, meta, tmp_path / "res",
                        mode="synthetic")
    names = {p.name for p in out.glob("*.csv")}
    assert "main_result_synthetic.csv" in names
    assert "failure_status_synthetic.csv" in names
    assert (out / "_completion.json").exists()
    df = pd.read_csv(out / "main_result_synthetic.csv")
    assert "synthetic_data" in df.columns
    assert df["decision"].iloc[0] == "undecidable"

    blank = blank_templates(SPEC, tmp_path / "blank")
    bt = pd.read_csv(blank / "main_result_blank.csv")
    assert {"quantity", "point_pp", "L_pp", "U_pp", "decision",
            "unit"} <= set(bt.columns)
    sf = pd.read_csv(blank / "sample_flow_blank.csv")
    assert set(sf["stage"]) >= {"mec_total", "adults",
                                "complete_readings", "dbp_zero_excluded",
                                "known_pregnant_excluded", "final_domain"}
    fs = pd.read_csv(blank / "failure_status_blank.csv")
    assert list(fs.columns) == ["scope", "quantity", "status", "reasons"]
    sens = pd.read_csv(blank / "sensitivity_results_blank.csv")
    assert set(sens["quantity"]) == {
        "delta_unmedicated", "delta_within_1440", "sens_trigger_140_90",
        "sens_classify_ref_130_80", "sens_unweighted"}


CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    """-I 子进程不继承父 sys.path；显式给仓库根。"""
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def test_cli_synthetic_runs(tmp_path):
    """唯一入口默认路径：python -I -m analysis.cli --synthetic。"""
    out = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
         "--synthetic", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())
    assert proc.returncode == 0, proc.stderr
    assert (out / "main_result_synthetic.csv").exists()


def test_cli_real_without_chain_rejected(tmp_path):
    """--real 无放行链 -> 非零退出码，不产生结果文件。"""
    out = tmp_path / "formal"
    proc = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
         "--real", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())
    assert proc.returncode != 0
    assert "GATE_REJECTED" in proc.stderr
    assert not out.exists() or not list(out.glob("*.csv"))
