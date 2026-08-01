# ACC: Contrastive Answer Calibration for Medical Visual Question Answering

Official implementation of **Answer Contrastive Calibration (ACC)**, accepted at **ELAMI 2026** (International Workshop on Emerging LLM/LMM Applications in Medical Imaging), held in conjunction with **MICCAI 2026**.

Alireza Kheyrkhah, Amir Hossein Saleknia, Reza Azad, Ulas Bagci, Alaa Sulaiman<br>
*Abdora Research Group*

> Generative medical VQA models are **trained** to maximise the likelihood of a single gold answer, but at test time they are **deployed as rankers** that score a fixed candidate answer list by conditional generation likelihood. Maximum likelihood pushes the gold score up and says nothing about confusable competitors, so a fluent decoder can rank a clinically wrong answer first. ACC closes this training–inference gap directly in the ranking score space: for every question in a mini-batch, all batch answers are scored with the *same* summed token log-likelihood used by the inference ranker, and an InfoNCE loss drives the gold answer above its in-batch competitors, which act as semantically meaningful hard negatives.

ACC adds **no data, no parameters, and no external answer bank**. It is strictly additive and weight-gated: `--contrastive_weight 0` recovers the unmodified backbone exactly (numerically and computationally), so every reported gain is a controlled effect of the objective alone.

<div align="center">
  <img src="fig/acc_overview.png" width="100%">
  <p><em>Overview of Answer Contrastive Calibration (ACC).</em></p>
</div>

## Relation to MUMC (baseline)

This repository is **built on top of [MUMC](https://github.com/pengfeiliHEU/MUMC)** (Li et al., *Masked Vision and Language Pre-training with Unimodal and Multimodal Contrastive Losses for Medical Visual Question Answering*, MICCAI 2023), which in turn builds on [M2I2](https://github.com/pengfeiliHEU/M2I2) and [ALBEF](https://github.com/salesforce/ALBEF). We sincerely thank the authors for releasing their code and weights.

We keep the MUMC backbone, pre-trained checkpoint, data splits, optimizer, schedule, seed and evaluation protocol **fixed**, and change only the fine-tuning loss. Concretely, our contribution is confined to:

| File | Change |
| --- | --- |
| `models/model_vqa.py` | `MUMC_VQA.forward` gained the ACC branch (skipped when the weight is 0); new methods `_answer_contrastive` (in-batch ACC, default), `_global_neg_contrastive` and `_confusion_contrastive` (ablation variants), `set_answer_pool` |
| `train_vqa.py` | ACC CLI flags, answer-pool registration for the ablations, `loss_con` logging, `--evaluate`-only mode, final checkpoint dump |
| `configs/VQA.yaml` | dataset paths turned into relative placeholders |
| `models/xbert.py` | compatibility fix only (removed the deprecated `tokenizer_class` docstring argument for newer `transformers`) |

Pre-training (`pretrain.py`, `configs/Pretrain.yaml`) is unchanged and **we never re-run it**: the released MUMC checkpoint is loaded as-is with no missing parameters.

This repository retains the upstream commit history, so `git diff 27b544d..HEAD --stat` lists every change relative to MUMC at [commit 27b544d](https://github.com/pengfeiliHEU/MUMC/commit/27b544d).

## Method in one screen

The decoder defines the sequence log-likelihood used at inference:

```
log p(a | q, v) = Σ_t log p_θ(a_t | a_<t, H_qv)
```

The baseline fine-tuning loss is the negative log-likelihood of the gold answer, `L_gen`. ACC additionally builds the `B × B` score matrix `s_ij = log p(a*_j | q_i, v_i)` by teacher-forcing every batch answer against every batch question, then applies a temperature-scaled cross entropy with the diagonal as the target:

```
L_acc = -1/B Σ_i log [ exp(s_ii / τ) / Σ_{j ∈ V_i} exp(s_ij / τ) ]
L     = L_gen + λ · L_acc
```

`V_i` masks off-diagonal entries whose answer string equals the gold answer (e.g. two `yes` questions in the same batch), so a correct answer is never penalised as its own negative. Scores are the **unnormalised** summed log-likelihood, matching the inference ranker rather than a length-normalised surrogate. Only the `B × B` decoder pass is added; the image encoder still runs once per image.

## Requirements

```bash
pip install -r requirements.txt
```

All experiments were run on a single GPU with the pinned versions above (ViT-B/16 at 384², batch size 8). Newer `transformers` releases also work thanks to the `models/xbert.py` compatibility fix included here.

## Data preparation

Download [VQA-RAD](https://osf.io/89kps/), [SLAKE](https://www.med-vqa.com/slake/) and [PathVQA](https://github.com/UCSD-AI4H/PathVQA) and arrange them as below (the JSON files follow the MUMC format):

```
data
├── data_RAD
│   ├── images/            # synpic100132.jpg, ...
│   ├── trainset.json
│   ├── testset.json
│   └── answer_list.json
├── data_Slake
│   ├── imgs/              # xmlab0/source.jpg, ...
│   ├── slake_train.json
│   ├── slake_val.json
│   ├── slake_test.json
│   └── answer_list.json
└── data_PathVQA
    ├── images/train, images/val, images/test
    ├── pathvqa_train.json
    ├── pathvqa_val.json
    ├── pathvqa_test.json
    └── answer_trainval_list.json
```

Then point `configs/VQA.yaml` at your copy. The shipped config uses relative paths under `./data/`, so the layout above works out of the box.

## Pre-trained checkpoint

We use the MUMC pre-trained weights **unmodified**: download `med_pretrain_29.pth` from the [MUMC release link](https://drive.google.com/file/d/1ZxwjfDeBYTMpw4mN_R9-gAcR9UOJiAFb/view?usp=sharing) and place it under `./pretrain/`.

Re-running pre-training yourself is optional and not needed to reproduce our results:

```bash
python pretrain.py --output_dir ./pretrain
```

## Fine-tuning with ACC

```bash
# ACC (paper setting: λ = 0.5, τ = 0.5, in-batch negatives) — same for all three datasets
python train_vqa.py --dataset_use rad     --checkpoint ./pretrain/med_pretrain_29.pth \
                    --contrastive_weight 0.5 --contrastive_temp 0.5 \
                    --output_dir ./output/rad_acc

python train_vqa.py --dataset_use slake   --checkpoint ./pretrain/med_pretrain_29.pth \
                    --contrastive_weight 0.5 --contrastive_temp 0.5 \
                    --output_dir ./output/slake_acc

python train_vqa.py --dataset_use pathvqa --checkpoint ./pretrain/med_pretrain_29.pth \
                    --contrastive_weight 0.5 --contrastive_temp 0.5 \
                    --output_dir ./output/pathvqa_acc
```

Baseline (MUMC reproduction) — identical command with the objective switched off:

```bash
python train_vqa.py --dataset_use rad --checkpoint ./pretrain/med_pretrain_29.pth \
                    --contrastive_weight 0.0 --output_dir ./output/rad_baseline
```

Evaluation runs automatically after every epoch and per-epoch accuracies are written to `<output_dir>/result/`, with the summary in `<output_dir>/result/all_acc.json` and the full log in `<output_dir>/log.txt`. To score a saved model without retraining:

```bash
python train_vqa.py --dataset_use rad --checkpoint ./output/rad_acc/finetuned.pth \
                    --evaluate --output_dir ./output/rad_acc_eval
```

### ACC options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--contrastive_weight` | `0.0` | λ in `L = L_gen + λ·L_acc`. `0.0` is the exact MUMC baseline; **`0.5` is the paper setting** |
| `--contrastive_temp` | `0.5` | τ, the InfoNCE temperature |
| `--neg_source` | `batch` | `batch` = in-batch negatives (ours); `global` = random negatives from the full answer list (ablation) |
| `--hard_neg` | `0` | > 0 mines that many hard negatives per question from the answer list by first-token probability (ablation) |
| `--dataset_use` | `rad` | `rad`, `slake` or `pathvqa` |
| `--seed` | `42` | all reported runs share this seed |

Training-time hyperparameters (40 epochs, AdamW, lr 2e-5, weight decay 0.05, cosine schedule, batch size 8, momentum distillation, image resolution 384²) live in `configs/VQA.yaml` and are inherited from MUMC.

## Results

Accuracy (%) on the three standard benchmarks. † is our faithful reproduction of the backbone under identical code, checkpoint, data and training settings; published numbers are given for external context.

| Method | VQA-RAD Open | VQA-RAD Closed | VQA-RAD Overall | PathVQA Open | PathVQA Closed | PathVQA Overall | SLAKE Overall |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| MEVF | 43.9 | 75.1 | 62.6 | 8.1 | 81.4 | 44.8 | 78.6 |
| MMQ | 52.0 | 72.4 | 64.3 | 11.8 | 82.1 | 47.1 | – |
| VQAMix | 56.6 | 79.6 | 70.4 | 13.4 | 83.5 | 48.6 | – |
| AMAM | **63.8** | 80.3 | 73.3 | 18.2 | 84.4 | 50.4 | – |
| CPRD | 61.1 | 80.4 | 72.7 | – | – | – | 82.1 |
| PubMedCLIP | 60.1 | 80.0 | 72.1 | – | – | – | 80.1 |
| MUMC† (baseline, λ=0) | 62.0 | 82.0 | 74.06 | 38.31 | 90.10 | 64.22 | **86.15** |
| **Ours (ACC)** | 62.6 | **83.5** | **75.17** | **38.32** | **90.51** | **64.44** | 86.05 |

ACC gains most on **VQA-RAD** (+1.11 overall), the smallest training set with a large, confusable answer space, improves modestly on **PathVQA**, and stays at parity on **SLAKE**, where the backbone is already well calibrated (open-ended accuracy there still improves, 82.48 → 82.95). This matches the hypothesis: the objective helps exactly where ranking calibration is the bottleneck and is neutral otherwise.

Medical test sets are small (VQA-RAD has 451 test questions), so single-run accuracies carry non-trivial variance. We therefore emphasise the controlled, identical-seed comparison against the `λ=0` run, which recovers the backbone exactly.

To reproduce the baseline yourself, run the `--contrastive_weight 0.0` command from the section above; it skips the ACC branch entirely.

<div align="center">
  <img src="fig/qualitative.png" width="100%">
  <p><em>VQA-RAD examples where ACC corrects baseline ranking errors.</em></p>
</div>

## Ablations

**Weight λ (VQA-RAD).** Single-peaked, as expected from a calibration effect: too little contrastive signal leaves the ranking unchanged, too much sharpens rankings at the cost of generative likelihood.

| λ | 0 (baseline) | 0.25 | **0.5** | 1.0 |
| --- | :-: | :-: | :-: | :-: |
| Overall | 74.06 | 74.06 | **75.17** | 73.84 |

**Negative source (VQA-RAD).** In-batch negatives give the largest overall gain, driven mainly by closed questions; sampling negatives from the full 509-answer pool helps open questions marginally more but needs pool pre-encoding and external storage. We therefore keep in-batch negatives as the default. (This analysis is a separately trained run from the main table with the same seed and hyperparameters, so absolute values differ slightly due to run-to-run variance.)

<div align="center">
  <img src="fig/ablation_lambda.png" width="49%">
  <img src="fig/convergence.png" width="49%">
  <p><em>Left: VQA-RAD accuracy vs. λ by answer type. Right: training curves over 40 epochs — ACC reaches a higher plateau on overall, open and closed accuracy.</em></p>
  <img src="fig/ablation_negsource.png" width="65%">
  <p><em>Negative source on VQA-RAD: gain (Δ%) over the baseline.</em></p>
</div>

## Repository layout

```
configs/            VQA.yaml (fine-tuning + dataset paths), Pretrain.yaml, config_bert.json
dataset/            VQA / pre-training datasets, answer normalisation, augmentation
models/
├── model_vqa.py    MUMC_VQA + the ACC objective
├── model_pretrain.py, model.py
├── xbert.py        BERT encoder/decoder with cross-attention
└── vision/         ViT and MAE image encoders
train_vqa.py        fine-tuning / evaluation entry point
pretrain.py         MUMC pre-training (unchanged, optional)
vqaEvaluate.py, vqaTools/   exact-match accuracy, overall and per answer type
fig/                figures used in this README
```

## Citation

If you find this work useful, please cite our paper and the MUMC baseline:

```bibtex
@inproceedings{kheyrkhah2026acc,
  title     = {Contrastive Answer Calibration for Medical Visual Question Answering},
  author    = {Kheyrkhah, Alireza and Saleknia, Amir Hossein and Azad, Reza and
               Bagci, Ulas and Sulaiman, Alaa},
  booktitle = {Emerging LLM/LMM Applications in Medical Imaging (ELAMI),
               held in conjunction with MICCAI},
  year      = {2026}
}

@inproceedings{li2023masked,
  title     = {Masked Vision and Language Pre-training with Unimodal and Multimodal
               Contrastive Losses for Medical Visual Question Answering},
  author    = {Li, Pengfei and Liu, Gang and He, Jinlong and Zhao, Zixu and Zhong, Shenjun},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  pages     = {374--383},
  year      = {2023},
  publisher = {Springer Nature Switzerland}
}
```

## Acknowledgements

Code adapted from [MUMC](https://github.com/pengfeiliHEU/MUMC), [M2I2](https://github.com/pengfeiliHEU/M2I2) and [ALBEF](https://github.com/salesforce/ALBEF). Datasets courtesy of the VQA-RAD, SLAKE and PathVQA authors.

## License

Released under the [MIT License](LICENSE), following the upstream MUMC repository.
