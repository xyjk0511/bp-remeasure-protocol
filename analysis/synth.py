"""合成数据生成器：只造合成 XPT / DataFrame，不接触真实数据。

按 spec.json 的列集与纳入规则构造可控的合成记录，供全部测试与
默认运行使用。写出的合成 XPT 与真实清单文件名可相同（放在隔离的
合成目录），但其清单/凭据全部是测试专用信任根，绝不进入真实放行链。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from .spec import load_spec

SEQN0 = 900000  # 合成 SEQN 基址，远离真实范围


def _base_person(seqn, rng, *, adult=True, weight=1000.0,
                 strata=None, psu=None):
    return {
        "SEQN": float(seqn),
        "RIDAGEYR": float(rng.integers(18, 80)) if adult else 10.0,
        "RIDEXPRG": np.nan,
        "WTMEC2YR": float(weight),
        "SDMVPSU": float(psu if psu is not None else rng.integers(1, 3)),
        "SDMVSTRA": float(strata if strata is not None
                          else rng.integers(126, 132)),
        "PEASCCT1": np.nan,
        "BPAOMNTS": float(rng.choice([-60, -30, 30, 60])),
        "BPQ020": 2.0, "BPQ040A": np.nan, "BPQ050A": np.nan,
    }


def person_with_readings(seqn, ap, op, rng, **kw):
    """ap/op: 6 元组 (s1,d1,s2,d2,s3,d3) 或 None（缺失用 NaN）。"""
    row = _base_person(seqn, rng, **kw)
    a = ap if ap is not None else [np.nan] * 6
    o = op if op is not None else [np.nan] * 6
    row.update({
        "BPXSY1": a[0], "BPXDI1": a[1], "BPXSY2": a[2], "BPXDI2": a[3],
        "BPXSY3": a[4], "BPXDI3": a[5],
        "BPXOSY1": o[0], "BPXODI1": o[1], "BPXOSY2": o[2], "BPXODI2": o[3],
        "BPXOSY3": o[4], "BPXODI3": o[5],
    })
    return row


def make_frames(rows, spec=None):
    """把逐人 dict 列表拆成四份角色 DataFrame（列集取自 spec）。"""
    spec = spec or load_spec()
    cols = spec["columns"]
    df = pd.DataFrame(rows)
    frames = {}
    for role in ["demo_j", "bpx_j", "bpqo_j", "bpq_j"]:
        frames[role] = df[[c for c in df.columns
                           if c.upper() in {x.upper() for x in cols[role]}
                           or c == "SEQN"]].copy()
        # 只保留 spec 列集（保证 _validate_frame 不挑多列）
        keep = [c for c in frames[role].columns
                if c.upper() in {x.upper() for x in cols[role]}]
        frames[role] = frames[role][keep]
    return frames


def write_synthetic_xpt(frames, out_dir, spec=None):
    """把合成四表写成 XPT；返回 {role: path}。"""
    spec = spec or load_spec()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = spec["inputs"]["manifest_entry_filenames"]
    paths = {}
    for role, df in frames.items():
        p = out / names[role]
        pyreadstat.write_xport(df, p, table_name=role.upper())
        paths[role] = str(p)
    return paths


def manifest_for_dir(paths, spec=None):
    """对一组合成 XPT 生成冻结输入清单（测试专用，非真实清单）。"""
    import hashlib
    spec = spec or load_spec()
    entries = []
    for role, p in paths.items():
        b = Path(p).read_bytes()
        entries.append({
            "role": role, "file": Path(p).name,
            "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest(),
        })
    return {"inputs": entries}
