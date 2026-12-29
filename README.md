# opdrift-bench

Benchmark for **operating-point drift** in detectors of AI-generated text under Web sharing and evasion.

This repository accompanies the paper:

> **Measuring Operating-Point Drift for Trustworthy Detection of AI-Generated Web Content under Sharing and Evasion.**

## What it does

A detector is deployed with a threshold fixed once on clean human text. This benchmark measures how its error rates change at that fixed threshold when Web text is shared or attacked.

- **Transformations:** 31 incidental (truncation, threads, reposts, mixed authorship, translation, screenshot + OCR, …), deliberate (invisible characters, homoglyphs, typos, language-model rewriting, …) and chained conditions, plus position and format controls.
- **Detectors:** Binoculars, Fast-DetectGPT, log-likelihood, log-rank, LRR (Qwen2.5 1.5B and 3B), two RoBERTa classifiers trained here, RADAR and the OpenAI RoBERTa detector.
- **Repairs:** recalibration, Unicode normalisation, confusable-character folding and training-time augmentation.
- **Measures:** AUROC, paired ΔAUROC, and human-text false-positive rate and detection rate at the fixed threshold.

## Repository layout

```
wst/                 pipeline code (data, transformations, detectors, evaluation)
configs/             full.yaml (main run), extend.yaml (extra detectors and seeds), ablate.yaml (controls)
analysis/            scripts that rebuild every table, figure and number in the paper
tests/               smoke tests on synthetic data (no downloads)
setup_mac.sh         one-time setup
run_full.sh          main run
run_extend.sh        extension run
run_ablate.sh        control run
Start_TWEB_*.command double-click launchers for macOS
```

The runs create two more folders: `data/` (downloaded datasets, the sample and the transformed texts) and `results/` (per-item scores, thresholds and metrics).

## Data

Both datasets are open source. They are not stored in this repository.

| Dataset | Part used | Licence | Source |
|---|---|---|---|
| RAID | Non-adversarial training release (`train_none.csv`) | MIT | https://github.com/liamdugan/raid |
| MAGE | Test split (`test.csv`) | Apache-2.0 / CC BY 4.0 | https://huggingface.co/datasets/yaful/MAGE |

**Automatic download.** You do not need to download anything by hand. On the first run, `run_full.sh` downloads both files into `data/raw/`:

- RAID from `https://dataset.raid-bench.xyz/train_none.csv` → `data/raw/raid_train_none.csv` (about 800 MB)
- MAGE `test.csv` from the Hugging Face dataset `yaful/MAGE` → `data/raw/mage/test.csv` (about 70 MB)

**Manual download** (optional, for example behind a firewall). Place the files at the same paths, and the run will use them:

```bash
mkdir -p data/raw/mage
curl -L -o data/raw/raid_train_none.csv https://dataset.raid-bench.xyz/train_none.csv
curl -L -o data/raw/mage/test.csv https://huggingface.co/datasets/yaful/MAGE/resolve/main/test.csv
```

**Same sample as the paper.** The train/validation/test split and the sample are drawn from these files with a fixed seed (2027, set in `configs/full.yaml`). A rerun therefore selects the same texts, as long as the source files are unchanged. The split is made by source item, so a human text and all its machine versions fall in the same split.

The run also downloads the Unicode confusables file (`confusables.txt`) from unicode.org for the folding repair.

## Setup

Tested on an Apple Silicon Mac (M1 Max, 32 GB) with Python 3.11.

```bash
bash setup_mac.sh
```

This creates a Python environment in `.env`, installs `requirements.txt` and installs Tesseract (for the OCR condition).

The language-model humanisers need [Ollama](https://ollama.com) with `qwen2.5:3b` and `llama3.2:3b`.

On other systems, create an environment with Python 3.10+ and run `pip install -r requirements.txt`. The code uses a CUDA or Apple GPU if one is available, and the CPU otherwise.

## Running

Each run can be stopped and started again. Finished steps are skipped.

```bash
bash run_full.sh     # main run: prepare, transform, score, train RoBERTa, evaluate
bash run_extend.sh   # Llama humaniser, RADAR, OpenAI detector, RoBERTa seeds
bash run_ablate.sh   # position and format controls, confusable folding
```

On a Mac you can instead double-click `Start_TWEB_full.command`, `Start_TWEB_extend.command` and `Start_TWEB_ablate.command`, in that order.

Models are downloaded from Hugging Face on first use. RADAR (`TrustSafeAI/RADAR-Vicuna-7B`) has a non-commercial licence. It is downloaded at run time and not redistributed here.

## Rebuilding the paper's results

After the three runs, rebuild every table, figure and number in the paper from `results/full/`:

```bash
bash analysis/run_analysis.sh
```

The output goes to `analysis/output/`.

## Smoke test

```bash
.env/bin/python tests/smoke_test.py
```

This runs the pipeline on synthetic data with tiny random models. It needs no downloads.

## Licence

The code is released under the MIT licence (see `LICENSE`). The eight lightweight RAID attacks in `wst/transforms/raid_attacks/` come from the RAID repository (MIT). The datasets and models keep their own licences.

## Citation

If you use this benchmark, please cite the paper above. Full citation details will be added on publication.
