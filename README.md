<h1 align="center"><img src="pic/vehicle-maintenance.png" alt="" width="65" height="65" align="absmiddle"> ECST: Empirically Calibrated Semantic Transitions for Sparse Vehicle Maintenance Event Prediction</h1>

## 💡 Highlights

<p align="center">
  <img src="pic/2.png" alt="ECST workflow for calibrating semantic transitions and fusing two transition priors for prediction" width="950">
</p>

- Empirical calibration of LLM semantics extends relations beyond historical data.
- Adaptive prior fusion enhances representations of heterogeneous service histories.
- Offline semantic priors reduce online inference costs by avoiding LLM calls.
- Outperforms baselines on 4,000 vehicles, improving long-tailed event prediction.
- Cross-backbone and public retail experiments support framework generalizability.

## 🛠 Preparation

Run the commands from the repository root.

```bash
conda create -n ecst python=3.10 -y
conda activate ecst
python -m pip install -r requirements.txt
```

Download the base [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) model and place the tokenizer, configuration, and weights in `models/Qwen2.5-7B/`. If you store the model elsewhere, pass that directory to `--model-path`.

For **vehicle maintenance**, contact the authors for data access and place these files in `data/raw/`. The loader uses the legacy field names shown below.

| File | Required fields |
| --- | --- |
| `ADMISSIONS.csv` | `SUBJECT_ID` identifies the vehicle, `HADM_ID` identifies the visit, and `ADMITTIME` gives its timestamp. |
| `DIAGNOSES_ICD.csv` | `HADM_ID` links an event to its visit, and `ICD9_CODE` contains the maintenance-event code. |
| `code_description_map.json` | `code_to_part` maps maintenance-event codes to component or event descriptions. |

For **Online Retail II**, download `online_retail_II.xlsx` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) and place it in `data/raw/`.

**File organization**

```text
ECST/
├── configs/
│   ├── online_retail_ii_qwen25.json
│   └── vehicle_qwen25.json
├── models/
│   ├── __init__.py
│   ├── layers.py
│   └── model.py
├── preprocess/
│   ├── build_data_prior.py
│   ├── build_dataset.py
│   ├── build_online_retail_ii.py
│   └── build_semantic_prior_qwen25.py
├── pic/
│   ├── 2.png
│   └── vehicle-maintenance.png
├── LICENSE
├── metrics.py
├── README.md
├── requirements.txt
├── train.py
└── utils.py
```

## 🚀 Quick Start

Choose a dataset and run its preprocessing commands in order. Each block builds the train, validation, and test splits, followed by the empirical prior (`transition_T_decay_multi.npz`) and calibrated semantic prior (`transition_T_llm.npz`).

**Vehicle maintenance**

```bash
python preprocess/build_dataset.py --raw data/raw --output data/vehicle
python preprocess/build_data_prior.py --data-root data/vehicle --config configs/vehicle_qwen25.json
python preprocess/build_semantic_prior_qwen25.py --data-root data/vehicle --config configs/vehicle_qwen25.json --model-path models/Qwen2.5-7B --device cuda:0
```

**Online Retail II**

```bash
python preprocess/build_online_retail_ii.py --raw data/raw/online_retail_II.xlsx --output data/online_retail_ii --config configs/online_retail_ii_qwen25.json
python preprocess/build_data_prior.py --data-root data/online_retail_ii --config configs/online_retail_ii_qwen25.json
python preprocess/build_semantic_prior_qwen25.py --data-root data/online_retail_ii --config configs/online_retail_ii_qwen25.json --model-path models/Qwen2.5-7B --device cuda:0
```

## 🎯 Training

Run the command for your prepared dataset. Each run requires a new output directory.

```bash
# Vehicle maintenance
python train.py --config configs/vehicle_qwen25.json --data-root data/vehicle --device cuda:0 --output outputs/vehicle_seed50

# Online Retail II
python train.py --config configs/online_retail_ii_qwen25.json --data-root data/online_retail_ii --device cuda:0 --output outputs/online_retail_ii_seed50
```

Training saves `best_checkpoint.pt` based on validation weighted F1 and evaluates that checkpoint on the test split. The output directory contains `validation.json`, `test_metrics.json`, and `test_predictions.npz`.

To evaluate a saved vehicle checkpoint separately, use the same data and configuration with a fresh output directory.

```bash
python train.py --mode eval --config configs/vehicle_qwen25.json --data-root data/vehicle --device cuda:0 --checkpoint outputs/vehicle_seed50/best_checkpoint.pt --output outputs/vehicle_eval
```

## 🔑 License

This project is released under the [Apache 2.0 license](LICENSE).
