# JoPMol

A PyTorch implementation of **"Gene Expression-Informed Jointly Controlled Generative Modeling for Precision Molecular Design"**. The paper has been accepted by ACM MM2026.

![Overview of JoPMol](assets/overview.png)

## Objectives

JoPMol jointly controls molecular generation with:

- gene-expression profiles describing biological states;
- textual descriptions specifying structural design intentions; and
- numerical properties (LogP, SA, and QED) defining optimization targets.

## Environment Installation

```bash
conda create -n jopmol python=3.8
conda activate jopmol
pip install -r requirements.txt
pip install -e .
```

Install a CUDA-compatible PyTorch build separately when necessary. `mpi4py` also requires a local MPI runtime.

## File Description

- `data/Train/`: training data.
- `data/Ligands/`: genetic-perturbation transfer datasets for AKT1, AKT2, AURKB, CTSK, EGFR, HDAC1, MTOR, PIK3CA, SMAD3, and TP53.
- `data/Disease/`: breast and gastric cancer case-study datasets.
- `improved_diffusion/`: JoPMol model, diffusion process, and training utilities.
- `process_text.py`: precomputes BioLinkBERT representations of structural descriptions.
- `train.py`: trains JoPMol.
- `text_sample.py`: generates molecules from joint conditions.
- `evaluate.py`: evaluates generated molecules.
- `scripts/`: auxiliary and legacy experiment scripts.

## Experimental Reproduction

Before running JoPMol, place the pretrained GeneVAE checkpoint at:

```text
models/saved_gene_vae_train_gen3.pkl
```

Alternatively, set its location with `JOPMOL_GENE_VAE_PATH`.

### Step 1: Encode structural descriptions

```bash
python process_text.py --input train
```

### Step 2: Train JoPMol

```bash
python train.py \
  --data_dir data/Train \
  --vocab_path data/selfies_vocab.txt \
  --checkpoint_path checkpoints
```

### Step 3: Generate molecules

```bash
python text_sample.py \
  --model_path checkpoints/PLAIN_ema_0.9999_160000.pt \
  --dataset_dir data/Train \
  --split train \
  --num_samples 100 \
  --output_path outputs/generated_molecules.txt
```

The selected split requires both its CSV file and a precomputed `*_desc_states_256.pt` file.

## Citation

The paper is currently under anonymous review. Citation metadata will be updated after publication.

```bibtex
@inproceedings{jopmol2026,
  title={Gene Expression-Informed Jointly Controlled Generative Modeling for Precision Molecular Design},
  booktitle={Proceedings of the ACM International Conference on Multimedia},
  year={2026}
}
```
