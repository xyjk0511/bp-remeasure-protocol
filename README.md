# NHANES 2017–2018 blood-pressure remeasurement rule: auscultatory vs oscillometric protocol

In the same NHANES 2017–2018 adults measured under both blood-pressure
protocols, how many more (or fewer) people per 100 screened are missed by a
frozen simplified remeasurement rule under the auscultatory protocol (AP:
physician, mercury sphygmomanometer) than under the oscillometric protocol (OP:
Omron HEM-907XL)? "Missed" is defined within each protocol against that
protocol's own reference (mean of its 2nd and 3rd readings). This repository
contains the registered analysis code and tests.

OSF registration: `msbe2` (submitted 2026-11-26, embargoed until 2030-11-24).
The sealed preregistration (Chinese original, governs; English translation) is
in `preregistration/`.

## Environment

- Python 3.12.10
- numpy 2.3.5, pandas 2.3.3, scipy 1.17.1, pyreadstat 1.3.5, pytest 9.1.1
  (versions registered in `release.json`; see `ENVIRONMENT.md`)

## Input data (not included — public download)

NHANES 2017–2018 (cycle J) SAS transport files from CDC/NCHS, subject to the
NCHS data use agreement:

| File | URL | Bytes | SHA-256 |
|---|---|---|---|
| `DEMO_J.XPT` | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT | 3,412,720 | `c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec` |
| `BPX_J.XPT` | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.XPT | 1,466,000 | `f98f1d9a4c18173e715c749b4294f6f1525140d5ad5751316bb17cc038fb3423` |
| `BPXO_J.XPT` | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPXO_J.XPT | 694,400 | `9a7f4b6d0e327282b0032c94ab85936c9b1027e5e4d410bcda6af23f188665c4` |
| `BPQ_J.XPT` | https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPQ_J.XPT | 544,560 | `63cfe1c331a1e7d3534328ac86312a21ffee3e01aa189bc1f74d06855239e5aa` |

Place the four `.XPT` files in a directory and pass it as `--input-root`.
`data/input_manifest.json` (frozen) registers each file's role, byte count and
SHA-256.

## Reproducing

The pipeline entry point is `analysis.cli`. The `-I` isolated mode cannot
resolve the local `analysis` package on its own, so every entry point uses the
bootstrap form that puts the repository root on `sys.path`.

Synthetic run (no real data, no gate files):

```powershell
python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,r'<repo>');`
  runpy.run_module('analysis.cli',run_name='__main__')" `
  --synthetic --out analysis/results_synthetic
```

Formal run — the gate requires the release record, the frozen input manifest
and the external root digest (`root_digest.sha256`, the SHA-256 of
`release.json`). Each stage is requested separately:

```powershell
python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,r'<repo>');`
  runpy.run_module('analysis.cli',run_name='__main__')" `
  --real --root-digest <root_digest.sha256> --release release.json `
  --manifest input_manifest.json --input-root <dir with the 4 XPT> `
  --stage primary --out results_formal/primary
```

then the same form with `--stage secondary` and `--stage sensitivity`. Blank
report templates: `--emit-blank-templates --out <dir>`.

Run the test suite:

```powershell
python -I -m pytest analysis/tests -q
python -I -X utf8 -m pytest analysis/tests -q
```

## Layout

- `analysis/` — frozen analysis code and tests (per-file SHA-256 registered in
  `release.json` `approved_code_files`; `spec.json` is registered separately in
  `prereg_seal.json`).
- `preregistration/` — sealed preregistration (Chinese original + English
  translation), the seal receipt `prereg_seal.json`, and `SEAL_NOTE.md`.
- `RUN_DEVIATIONS_20261126.md` — post-registration code-revision and deviation
  record.
- `KNOWN_LIMITATIONS.md` — registered non-issues.
- `ENVIRONMENT.md` — locked environment record (with run commands).
- `input_manifest.json`, `release.json`, `acceptance.json` — the frozen input
  manifest, the release record, and the acceptance record actually used.
- `MANIFEST.sha256` — SHA-256 of every file in this repository.

## Citation

Liang, B. (2026). *Difference in missed protocol-defined blood-pressure
positives under a simplified remeasurement rule: auscultatory versus
oscillometric protocols in the same NHANES 2017–2018 adults — analysis code*.
OSF registration `msbe2` (embargoed until 2030-11-24). [DOI after release]

## License

MIT — see `LICENSE`.
