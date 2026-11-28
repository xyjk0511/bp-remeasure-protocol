# 已知限制（KNOWN_LIMITATIONS）

以下条目按 `TASK_FINAL.md` 的“不修”清单登记，仅作透明记录，本轮收尾返工不改动相关代码。

| 编号 | 问题 | 触发条件 | 为什么正常单人单次运行不受影响 |
|---|---|---|---|
| L1 | 变异记录器（`analysis/tests/test_mutation.py`）使用目标测试名子串匹配且不区分目标测试体内的非断言异常：若目标测试通过而同前缀的另一条测试失败，或目标测试抛 `ValueError` 被 pytest 编码为 `<failure>`，会被记录器计为检出（第 5 条剩余问题） | 仅在测试变异辅助框架中构造同前缀额外失败测试或人为向测试体注入异常时触发 | 变异记录器不属于生产分析管道（`cli.py` / `design.py` / `reliability.py` / `estimate.py` / `reporting.py`），正常单人单次执行分析与既有全量测试不受其影响；6 份既有变异均实测命中其指定目标测试 |

## 封存后修复第 1 次登记的"不修"项（VERIFY_REPORT.md 第 5、7 条）

以下两条在正确用法下不触发，按任务书只登记、不改代码。

| 编号 | 问题 | 触发条件 | 正确用法 |
|---|---|---|---|
| L2 | `--manifest` 清单与放行记录绑定的冻结清单没有逐边绑定：预检核对的是放行记录登记的清单摘要，CLI 却另读 `--manifest` 参数；两者是同一文件时正常，只有传一份"与放行记录摘要一致但指向另一套输入"的清单才可能按错误输入计算（VERIFY_REPORT 第 5 条） | 传入的 `--manifest` 与放行记录 `input_manifest_sha256` 对应的不是同一份清单对象，且该清单内容与另一套输入恰好相符时 | `--manifest` 必须指向放行记录 `input_manifest_file` + `input_manifest_sha256` 绑定的那份冻结清单；正常单人单次传正确清单不触发。缺失 `--input-root` 时 `Path(None)` 抛 `TypeError`、清单路径不存在时抛 `FileNotFoundError`（未结构化），不影响授权判定。 |
| L3 | 阶段按"请求名"放行、实际按累计范围计算：`--stage sensitivity` 会连带计算 primary+secondary 的全部表，预检只核对请求阶段获准、不逐项核对被累计进来的前置阶段授权（VERIFY_REPORT 第 7 条） | 请求的后续阶段已获准，而它实际会计算的前置阶段缺授权或有 pending 阻塞时，可能越权产生前置阶段结果 | 三个阶段全部获准且均无阻塞时正常；只放行 primary 并只请求 primary 也正常。不要在未获准 primary/secondary 的情况下请求 sensitivity。 |

