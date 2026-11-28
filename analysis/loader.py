"""数据读取与合并入口（登记在入口清单）。

合同一.1：读文件的函数第一步调用放行函数——真实模式必须持 Grant；
合成模式由测试夹具直接喂 DataFrame 或合成 XPT（合成输入目录里任何
文件都不享有'真实'身份，合同一.4）。
合同一.3：读数据函数没有"默认读全部列"参数；columns 缺省/None/空列表
一律拒绝，列集只能来自 spec.json。
合同三.3：分析消费的必须是已经核对的同一份对象——真实模式下解析的
路径必须等于放行绑定的路径，路径 A 核对路径 B 解析即拒绝（G15）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadstat

from . import gate as gate_mod
from .spec import load_spec

REQUIRED_ROLES = ["demo_j", "bpx_j", "bpqo_j", "bpq_j"]


def _resolve_grant(grant, mode):
    """登记入口的统一放行检查。真实模式缺 Grant 即拒绝（G1/G2）。"""
    if mode == "synthetic":
        if grant is not None and grant.mode != "synthetic":
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                "synthetic entry called with a real grant")
        return gate_mod.synthetic_grant()
    if grant is None:
        raise gate_mod.GateRejection(
            gate_mod.E_NO_RELEASE,
            "real-mode read without a verified grant")
    if grant.mode != "real":
        raise gate_mod.GateRejection(
            gate_mod.E_PROVENANCE,
            "real-mode read with a non-real grant")
    return grant


def read_role_table(grant, *, role, path, columns=None, mode="real"):
    """按角色读取一份 XPT 的指定列。

    真实模式：path 必须是本次放行绑定路径集合中的同一份对象；
    列集缺省/None/空拒绝（合同一.3）。
    合成模式：读调用者给定的合成 XPT（仅限测试根）。
    """
    g = _resolve_grant(grant, mode)
    if not columns:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_ENTRY,
            f"read_role_table({role}): columns missing/empty "
            "(no default-read-all)")
    if g.mode == "real":
        bound = g.binding
        if bound is None:
            raise gate_mod.GateRejection(
                gate_mod.E_PATH_BINDING, "grant has no bound input set")
        want = str(Path(path).resolve())
        bound_path = bound.role_to_path.get(role)
        if bound_path != want or want not in bound.path_set:
            raise gate_mod.GateRejection(
                gate_mod.E_PATH_BINDING,
                f"{role}: parse path {want!r} is not the verified bound path "
                f"{bound_path!r}")
    df, _meta = pyreadstat.read_xport(path, usecols=list(columns))
    df.columns = [str(c).upper() for c in df.columns]
    return df


def check_unique_key(df, key, *, role):
    """每文件键唯一性验证（PREREG 纳入/排除·合并）。"""
    if key not in df.columns:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT, f"{role}: key column {key} missing")
    if df[key].isna().any():
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT, f"{role}: null key in {key}")
    dup = df[key].duplicated()
    if bool(dup.any()):
        bad = df.loc[dup, key].tolist()[:5]
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"{role}: duplicate key values {bad}")


def _validate_frame(df, role, spec):
    """解析完整性：结构有问题的包不得静默填空、截列后继续（G22）。"""
    want = set(c.upper() for c in spec["columns"][role])
    got = set(df.columns)
    missing = want - got
    extra = got - want
    if missing:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"{role}: missing columns {sorted(missing)}")
    if extra:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"{role}: unexpected columns {sorted(extra)}")
    non_numeric = [c for c in want
                   if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"{role}: non-numeric columns {sorted(non_numeric)}")
    check_unique_key(df, "SEQN", role=role)


def load_input_frames(grant, *, spec=None, mode="real", synthetic_frames=None,
                      input_root=None, manifest=None):
    """唯一合并器入口：四份输入 -> 一人一行合并表。

    真实模式：grant 已含绑定输入集合；清单逐项核对在闸门阶段完成，
    此处只准解析绑定的同一份对象。
    合成模式：synthetic_frames 为 {role: DataFrame} 或 {role: xpt路径}。
    """
    spec = spec or load_spec()
    g = _resolve_grant(grant, mode)
    frames = {}
    if g.mode == "real":
        man = manifest
        if man is None:
            raise gate_mod.GateRejection(
                gate_mod.E_NO_MANIFEST,
                "real mode needs the verified manifest object")
        bound = g.binding
        if bound is None:
            # 调用方只过了凭据预检还没做输入核对时，这里补做：
            # 同一函数内先逐项核对再解析，绝不消费未核对对象。
            g = gate_mod.bind_inputs(g, man, input_root, REQUIRED_ROLES)
            grant.binding = g.binding
            bound = g.binding
        for role in REQUIRED_ROLES:
            path = bound.path_for(role)
            df = read_role_table(grant, role=role, path=path,
                                 columns=spec["columns"][role], mode="real")
            _validate_frame(df, role, spec)
            frames[role] = df
    else:
        if not isinstance(synthetic_frames, dict) or not synthetic_frames:
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                "synthetic mode needs caller-supplied synthetic frames")
        if set(synthetic_frames) != set(REQUIRED_ROLES):
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                f"synthetic roles {sorted(synthetic_frames)} != "
                f"{sorted(REQUIRED_ROLES)}")
        for role in REQUIRED_ROLES:
            obj = synthetic_frames[role]
            if isinstance(obj, pd.DataFrame):
                df = obj.copy()
            else:
                df = read_role_table(None, role=role, path=obj,
                                     columns=spec["columns"][role],
                                     mode="synthetic")
            df.columns = [str(c).upper() for c in df.columns]
            _validate_frame(df, role, spec)
            frames[role] = df

    merged = frames["demo_j"]
    for role in ["bpx_j", "bpqo_j", "bpq_j"]:
        merged = merged.merge(frames[role], on="SEQN", how="left",
                              validate="one_to_one")
    merged.attrs["provenance"] = g.mode
    merged.attrs["run_id"] = g.run_id
    return merged
