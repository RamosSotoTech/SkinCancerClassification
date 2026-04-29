# Skin Lesion Classification with Hyperparameter Optimization

A master’s capstone project focused on multi-class skin lesion classification using TensorFlow and Optuna.

This repository contains:
- a data pipeline for loading and transforming dermoscopic images,
- model architecture and training utilities,
- hyperparameter optimization experiments,
- reporting scripts for comparative and optimization analysis.

---

## Project Status

This is a **research/experimentation project** rather than a production package.

Some artifacts (especially notebooks) are exploratory and may not exactly match the current training scripts. The core training and reporting modules are in `src/`.

---

## Repository Structure

```text
.
├── main.py                  # Entry script (CLI)
├── src/
│   ├── main.py              # Optuna trial orchestration script
│   ├── data/                # Dataset loading and preprocessing
│   ├── models/              # Model architectures, training, evaluation
│   ├── training/            # Callbacks and training helpers
│   └── reporting/           # Report generation and analysis scripts
├── Datasets/                # Dataset helper scripts
├── experiments/             # Optuna study databases (generated locally)
├── reports/                 # Generated reports/plots (generated locally)
└── notebooks/               # Research notebooks
```

---

## Prerequisites

- Python 3.10+ recommended
- TensorFlow 2.x
- Optuna
- NumPy, Pandas, Matplotlib, scikit-learn
- Hugging Face `datasets`

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Setup

1. Clone the repository:

```bash
git clone https://github.com/RamosSotoTech/SkinCancerClassification.git
cd SkinCancerClassification
```

2. Create and configure `.env` in the project root:

```env
PROJECT_ROOT=.
```

3. Prepare dataset access:
   - Default configuration expects the `marmal88/skin_cancer` dataset from Hugging Face.
   - You can also adapt the scripts for HAM10000 or other compatible datasets.

---

## Quick Start

Run the top-level training flow:

```bash
python main.py \
  --study-name skin_lesion_classification_with_HAM10000_dataset \
  --database-config sqlite:///experiments/skin_lesion_classification_with_HAM10000_dataset.db \
  --output-dir output
```

Key CLI options:
- `--dataset-path` (default: `marmal88/skin_cancer`)
- `--image-size` (default: `256`)
- `--batch-size` (default: `32`)
- `--study-name`
- `--database-config`
- `--output-dir`

---

## Outputs

During and after training, artifacts are produced in:
- `models/` for trained model files,
- `experiments/` for Optuna study databases,
- `reports/` for generated analysis and visualizations,
- `output/` (or your selected output directory) for run-specific files.

---

## Notes and Limitations

- The project currently assumes a skin-lesion dataset schema compatible with the existing preprocessing/training pipeline.
- GPU configuration is tuned for experimentation and may require changes depending on your environment.
- Notebook files in `notebooks/` are useful references but may need updates before reuse.

---

## Suggested Next Cleanup Steps

If you want to keep polishing this repo, good next steps are:
- add an `examples/` folder with one reproducible minimal run,
- freeze and document exact package versions used in the capstone,
- add unit tests for dataset transforms and reporting utilities,
- add experiment tracking metadata (e.g., seed, commit hash, dataset revision).

---

## License

Distributed under the MIT License. See `LICENSE` for details.
