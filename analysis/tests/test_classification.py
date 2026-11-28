"""逐人分类合成测试（PREREG"对照与合成测试"逐条，预期写死）。

覆盖：两协议复制同一组三读时逐人分类相同；只在 AP 侧植入"首读未触发、
后两读参考阳性"时只有 AP 漏判；交换协议后方向反转；恰等于触发或分类
界值；仅 DBP 触发；半毫米均值（不取整路径）；缺槽；零 DBP；零分母。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.classify import (classify_frame, classify_person,
                               inclusion_domain)
from analysis.spec import load_spec
from analysis.synth import make_frames, person_with_readings

SPEC = load_spec()


def _row(readings_ap, readings_op, seqn=1.0):
    """直接构造单行 dict（不经过四表合并），列名为 spec 字段。"""
    rng = np.random.default_rng(0)
    return person_with_readings(seqn, readings_ap, readings_op, rng)


def _cls(readings):
    p = classify_person({"BPXSY1": readings[0], "BPXDI1": readings[1],
                         "BPXSY2": readings[2], "BPXDI2": readings[3],
                         "BPXSY3": readings[4], "BPXDI3": readings[5],
                         "BPXOSY1": readings[0], "BPXODI1": readings[1],
                         "BPXOSY2": readings[2], "BPXODI2": readings[3],
                         "BPXOSY3": readings[4], "BPXODI3": readings[5]},
                        SPEC)
    return p


# ---------- 预注册逐条合成预期 ----------

def test_identical_three_reads_same_classification():
    """两协议复制同一组三读 -> 逐人分类相同（触发、规则、参考、漏判）。"""
    for rd in [(120, 70, 118, 72, 122, 71),     # 未触发、参考阴性
               (150, 95, 145, 92, 148, 91),     # 触发、规则阳性、参考阳性
               (150, 95, 120, 75, 118, 74),     # 触发但 2 读低、参考阴性
               (100, 60, 145, 92, 141, 91)]:    # 未触发但参考阳性(AP 侧漏判型)
        p = _cls(rd)
        for k in ["rule_positive", "ref_positive", "missed", "retested"]:
            assert p["ap"][k] == p["op"][k], (rd, k, p)


def test_ap_implanted_miss_only_ap_missed():
    """只在 AP 侧植入'首读未触发、后两读参考阳性' -> 只有 AP 漏判。"""
    ap_rd = (100, 60, 145, 92, 141, 91)   # S1=100<130 & D1=60<80 未触发；
                                        # (145+141)/2=143>=140 参考阳性
    op_rd = (100, 60, 110, 70, 112, 68)   # OP 侧参考阴性
    p = classify_person({
        "BPXSY1": ap_rd[0], "BPXDI1": ap_rd[1], "BPXSY2": ap_rd[2],
        "BPXDI2": ap_rd[3], "BPXSY3": ap_rd[4], "BPXDI3": ap_rd[5],
        "BPXOSY1": op_rd[0], "BPXODI1": op_rd[1], "BPXOSY2": op_rd[2],
        "BPXODI2": op_rd[3], "BPXOSY3": op_rd[4], "BPXODI3": op_rd[5]},
        SPEC)
    assert p["ap"]["missed"] is True
    assert p["ap"]["retested"] is False
    assert p["ap"]["ref_positive"] is True
    assert p["ap"]["rule_positive"] is False
    assert p["op"]["missed"] is False
    # 配对差 y = missed_ap - missed_op = +1
    assert int(p["ap"]["missed"]) - int(p["op"]["missed"]) == 1


def test_swapped_implant_reverses_direction():
    """交换协议后方向反转：植入放到 OP 侧时 y=-1。"""
    implanted = (100, 60, 145, 92, 141, 91)
    clean = (100, 60, 110, 70, 112, 68)
    p = classify_person({
        "BPXSY1": clean[0], "BPXDI1": clean[1], "BPXSY2": clean[2],
        "BPXDI2": clean[3], "BPXSY3": clean[4], "BPXDI3": clean[5],
        "BPXOSY1": implanted[0], "BPXODI1": implanted[1],
        "BPXOSY2": implanted[2], "BPXODI2": implanted[3],
        "BPXOSY3": implanted[4], "BPXODI3": implanted[5]}, SPEC)
    assert p["op"]["missed"] is True and p["ap"]["missed"] is False
    assert int(p["ap"]["missed"]) - int(p["op"]["missed"]) == -1


def test_exact_trigger_boundary_sbp130_triggers():
    """恰等于触发界值 S1=130 -> 触发（>=），用第 2 读。"""
    rd = (130, 70, 100, 60, 100, 60)
    p = _cls(rd)
    assert p["ap"]["retested"] is True
    assert p["ap"]["rule_positive"] is False   # 用 S2=100


def test_just_below_trigger_uses_first_reading():
    rd = (129, 70, 150, 95, 150, 95)
    p = _cls(rd)
    assert p["ap"]["retested"] is False        # 用第 1 读
    assert p["ap"]["rule_positive"] is False   # S1=129<140


def test_exact_trigger_boundary_dbp80_triggers():
    rd = (100, 80, 100, 60, 100, 60)
    p = _cls(rd)
    assert p["ap"]["retested"] is True


def test_dbp_only_trigger():
    """仅 DBP 触发（S1 低于 130）。"""
    rd = (100, 85, 100, 60, 100, 60)
    p = _cls(rd)
    assert p["ap"]["retested"] is True
    assert p["ap"]["rule_positive"] is False


def test_exact_classify_boundary_140_90_positive():
    """恰等于分类界值 -> 规则阳性（>=）。"""
    rd = (140, 70, 100, 60, 100, 60)     # 触发后用 S2? S1=140>=130 触发,
                                         # 采用 (S2,D2)=(100,60) 规则阴性!
    p = _cls(rd)
    assert p["ap"]["rule_positive"] is False  # 规则用的是所选读数非首读
    rd2 = (100, 60, 140, 90, 100, 60)    # 未触发用首读 (100,60) 阴性；
                                         # 但参考 (140+100)/2=120 阴性
    p2 = _cls(rd2)
    assert p2["ap"]["rule_positive"] is False
    rd3 = (130, 70, 140, 90, 120, 70)    # 触发后用 (140,90) -> 阳性
    p3 = _cls(rd3)
    assert p3["ap"]["rule_positive"] is True
    # 恰等于参考界值 -> 参考阳性
    rd4 = (100, 60, 140, 60, 140, 60)    # (140+140)/2 = 140 恰等 -> 阳性
    p4 = _cls(rd4)
    assert p4["ap"]["ref_positive"] is True
    assert p4["ap"]["missed"] is True


def test_half_mm_mean_no_rounding():
    """半毫米均值不取整：均值恰 139.5 低于 140 -> 参考阴性；
    139.5 vs 140 的分界验证不取整路径。"""
    rd = (100, 60, 139, 60, 140, 60)     # (139+140)/2 = 139.5 < 140
    p = _cls(rd)
    assert p["ap"]["ref_positive"] is False
    rd2 = (100, 60, 140, 60, 141, 60)    # 140.5 >= 140
    p2 = _cls(rd2)
    assert p2["ap"]["ref_positive"] is True


def test_missing_slot_makes_incomplete_not_missed():
    """缺槽 -> complete=False，分类字段为 None（不入域）。"""
    rd = (100, 60, np.nan, 70, 112, 68)
    p = _cls(rd)
    assert p["ap"]["complete"] is False
    assert p["ap"]["missed"] is None


def test_zero_dbp_is_incomplete():
    """DBP=0 按 0<值≤300 口径视为不完整（排除），不是漏判。"""
    rd = (100, 0, 145, 92, 141, 91)
    p = _cls(rd)
    assert p["ap"]["complete"] is False
    assert p["ap"]["missed"] is None


def test_value_over_300_is_incomplete():
    rd = (100, 60, 301, 92, 141, 91)
    p = _cls(rd)
    assert p["ap"]["complete"] is False


def test_zero_denominator_frame():
    """零分母：全部记录不完整 -> 域为空；下游估计报 denominator_zero。"""
    rng = np.random.default_rng(1)
    rows = [person_with_readings(900100 + i,
                                 (np.nan, 60, 110, 70, 112, 68),
                                 (np.nan, 60, 110, 70, 112, 68), rng)
            for i in range(5)]
    frames = make_frames(rows, SPEC)
    merged = frames["demo_j"]
    for r in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[r], on="SEQN", how="left")
    final, flow, masks, cls = inclusion_domain(merged, SPEC)
    assert flow["final_domain"] == 0
    assert not final.any()
