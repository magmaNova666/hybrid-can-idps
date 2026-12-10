# Hybrid Rule-Based and Machine Learning Intrusion Detection Framework for Automotive CAN Bus Security

Starter skeleton for the project. This gives you a working pipeline today
(sample data in, de-duplication, a baseline classifier, tests all passing)
plus a clear place to put each month's work as it happens.

## Project structure

```
can-ids-hybrid/
├── data/
│   ├── raw/car_hacking/     <- put the real downloaded CSVs here
│   ├── raw/ciciov2024/      <- for the de-duplication comparison, later
│   ├── processed/           <- cleaned/feature-engineered output goes here
│   └── sample/               <- tiny synthetic sample, works with no download
├── src/
│   ├── config.py             <- paths + the dataset's column schema
│   ├── data_loader.py         <- load sample, real CSVs, or normal_run_data.txt
│   ├── hybrid.py              <- Nov: cascaded Stage-1 Rule + Stage-2 ML/DL IDS
│   ├── rule_engine/
│   │   ├── rules.py           <- Aug: deterministic O(1) rule/signature checks
│   │   └── socketcan_monitor.py <- live Linux SocketCAN calibration & monitor
│   ├── ml/
│   │   ├── features.py        <- zero-skew causal batch & streaming features
│   │   ├── baseline.py        <- Sep: DT / RF / ExtraTrees / HistGB classifiers
│   │   └── deep_model.py      <- Oct: PyTorch HybridCANNet (ID embed + 1D-CNN + ResMLP)
│   └── evaluation/
│       ├── splitting.py       <- de-duplication, leakage-aware & chronological splits
│       └── metrics.py         <- Dec: per-attack metrics, latency & comparison plots
├── scripts/
│   ├── download_car_hacking.py <- how to get the real dataset
│   ├── explore_sample.py       <- run the baseline pipeline on sample data
│   ├── profile_rules.py        <- learn & save baseline RuleProfile JSON
│   ├── run_rule_engine.py      <- evaluate rule-only IDS on chronological traffic
│   ├── train_models.py         <- train & save ML + PyTorch DL models
│   ├── evaluate_hybrid.py      <- benchmark Rule vs ML vs DL vs Hybrid + plots
│   ├── live_can_ids.py         <- live SocketCAN Rule-Only IDS
│   ├── live_hybrid_ids.py      <- live SocketCAN Hybrid IDS (Rule + ML/DL)
│   ├── replay_vcan.py          <- replay CSVs or inject attacks onto vcan0
│   └── setup_vcan.sh           <- bring up Linux vcan0 virtual CAN interface
└── tests/
    ├── test_data_loader.py
    ├── test_rules.py
    ├── test_ml_and_splitting.py
    └── test_hybrid_and_eval.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Try it right now (no dataset download needed)

```bash
python scripts/explore_sample.py
```

This loads the bundled synthetic sample, de-duplicates it, splits it in a
leakage-aware way, trains a Random Forest baseline, and prints accuracy
and F1-macro. The numbers themselves don't mean anything (it's a few
thousand synthetic rows), but if this runs clean, your whole pipeline
skeleton works end to end.

Run the tests the same way:

```bash
pytest tests/
```

## Getting the real data

See `scripts/download_car_hacking.py` for two options (manual download
from the official HCRL Dropbox link, or an automated Kaggle-mirror path
via `kagglehub`). Either way, the target folder is `data/raw/car_hacking/`.

Once it's there:

```python
from src.data_loader import load_car_hacking_dir
df = load_car_hacking_dir()   # instead of load_car_hacking_sample()
```

**Dataset schema** (no header row in the raw files):
`timestamp, can_id, dlc, data0..data7, flag`
where `flag` is `R` (normal) or `T` (injected/attack). Full details and
citation requirements: https://ocslab.hksecurity.net/Datasets/car-hacking-dataset

## The de-duplication step is not optional

`src/evaluation/splitting.py` implements the lesson from Le & Alsmadi
(2026) in your literature survey: CAN traffic repeats so much that a
plain random split leaks near-duplicate frames across train and test,
inflating accuracy without the model actually learning anything. Always
`deduplicate_frames()` before `leakage_aware_split()` -- `explore_sample.py`
shows the intended order. When you write up results, report **F1-macro
alongside accuracy**, since accuracy alone is exactly what that paper
showed can be misleading.

## Roadmap

| Month | Milestone | Status / Where it lives |
|---|---|---|
| Aug | Rule-based engine | Done (`src/rule_engine/rules.py`, `socketcan_monitor.py`) |
| Sep | Data pipeline + baseline ML (DT/RF/HGB) | Done (`src/evaluation/splitting.py`, `src/ml/features.py`, `src/ml/baseline.py`) |
| Oct | PyTorch Deep Learning model | Done (`src/ml/deep_model.py`, `scripts/train_models.py`) |
| Nov | Hybrid integration (Stage-1 Rule + Stage-2 ML/DL) | Done (`src/hybrid.py`, `scripts/live_hybrid_ids.py`) |
| Dec | Evaluation (hybrid vs. rule-only vs. ML-only + latency & plots) | Done (`src/evaluation/metrics.py`, `scripts/evaluate_hybrid.py`) |
| Jan | Report + paper draft | outside this repo |
| Feb | Polish, viva prep, submission | -- |

See [LINUX_VM_RULE_ENGINE_GUIDE.txt](LINUX_VM_RULE_ENGINE_GUIDE.txt) for step-by-step setup, testing, training, evaluation, and `vcan0` live demo instructions.

## Citing the dataset

If you use the Car-Hacking dataset in your report, cite:

Song, H. M., Woo, J., & Kim, H. K. (2020). In-vehicle network intrusion
detection using deep convolutional neural network. *Vehicular
Communications*, 21, 100198.
