# 环境与许可（analysis/ 锁定环境记录）

日期：2026-11-24。本目录是隔离副本，不含真实数据；下列版本为本机实测。

## 重跑全部测试的一条命令

```powershell
cd D:/agy-iso/p08-bp
python -I -m pytest analysis/tests -q
```

按任务书，另需在 `python -I -X utf8` 下重跑（`analysis/TEST_OUTPUT_utf8.txt`）：

```powershell
python -I -X utf8 -m pytest analysis/tests -q
```

`-I` 排除脚本目录：`-m pytest` 能跑（pytest 在 site-packages），但
`python -I -m analysis.cli` / `python -I -m analysis.acceptance` 找不到
本地 `analysis` 包（实测退出 1，`No module named 'analysis'`）。本包入口
一律用下面的 bootstrap 形式，把仓库根显式放进 sys.path。

默认合成运行（唯一入口的合成路径）：

```powershell
python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,r'D:/agy-iso/p08-bp');runpy.run_module('analysis.cli',run_name='__main__')" --synthetic --out analysis/results
```

验收记录签发（同一 bootstrap，模块换 analysis.acceptance）：

```powershell
python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,r'D:/agy-iso/p08-bp');runpy.run_module('analysis.acceptance',run_name='__main__')" --required-tests <清单.json> --junitxml <junit.xml> --out <acceptance.json>
```

非 `-I` 方式也可直接 `python -m analysis.cli --synthetic --out analysis/results`
（仓库根在 sys.path 上时）。

## 解释器

| 组件 | 版本 | 许可 |
|---|---|---|
| Python | 3.12.10 (MSC v.1943, Windows x64) | PSF License（许可兼容商用） |

## 依赖（pip 已安装版本与许可）

| 包 | 版本 | 许可 |
|---|---|---|
| numpy | 2.3.5 | BSD-3-Clause |
| pandas | 2.3.3 | BSD-3-Clause |
| scipy | 1.17.1 | BSD-3-Clause |
| pyreadstat | 1.3.5 | Apache-2.0 |
| pytest | 9.1.1 | MIT |

间接依赖随上述包带入（python-dateutil、pytz、tzdata、iniconfig、packaging、pluggy、pygments 等），均为 OSI 许可；未在本环境安装的新包不得引入（任务书：不装新软件包）。

## 许可用途说明

本项目仅作统计分析及汇总发表，不向第三方分发这些包本身；BSD/Apache/MIT/PSF 许可均允许此类使用。NCHS 数据使用协议按 PREREG"数据与工具许可"节遵守。

## 文件构成（正式代码，登记在 spec.json required_code_files）

- `analysis/gate.py` — 放行闸门：引用链六边核验、清单逐项核对、结构化错误码。
- `analysis/spec.json` / `analysis/spec.py` — 唯一权威规格（字段映射、纳排、阈值、门槛，均注明 PREREG 章节）。
- `analysis/loader.py` — 登记读入口与一人一行合并器。
- `analysis/classify.py` — 冻结规则与参考的逐人分类、主域与敏感性域掩码。
- `analysis/design.py` — 全设计构建与 Taylor 线性化比率均值（单 PSU 层按不可判定处理）。
- `analysis/reliability.py` — Korn–Graubard 95% 区间与 NCHS Series 2 No. 175 比例呈现判定。
- `analysis/estimate.py` — Δ 估计、区间、三档判定、次要量、可靠性评估与敏感性。
- `analysis/reporting.py` — 登记写入口（暂存+验证+原子提交）、空白模板。
- `analysis/synth.py` — 合成数据生成器。
- `analysis/acceptance.py` — 验收记录签发器（对照独立冻结必需测试清单）。
- `analysis/cli.py` — 唯一正式入口。
- `analysis/entry_points.json` — 入口清单闭集。
- `analysis/make_required_tests.py` — 必需测试清单生成器（清单交作者放修复目录之外）。

代码文件集合还包括 `analysis/spec.json`、`analysis/spec.py`、
`analysis/entry_points.json`、`analysis/make_required_tests.py` 与全部测试
及辅助文件（合同二.5：执行文件集合须与获准集合精确相等；见 spec.json
required_code_files，共 28 项）。正式入口与验收签发共用这一份清单
（单一来源）。

测试：`analysis/tests/`（13 个测试文件，含 conftest；用例数见当次收集；
必需测试清单冻结在项目外的信任根）。2026-11-26 封存前在锁定环境（基于 Python 3.12.10 的独立虚拟环境，上表五个包同版本）下默认与 `-X utf8` 两种模式各 128 项全部通过，输出见 `analysis/TEST_OUTPUT_seal_default_20261126.txt`、`analysis/TEST_OUTPUT_seal_utf8_20261126.txt`。变异证据：`analysis/mutation/*.json`（6 份自动产生）。测试输出：`analysis/TEST_OUTPUT_default.txt`、`analysis/TEST_OUTPUT_utf8.txt`。
