# PGMol

**Code repository:** [https://github.com/gouyuxin/PGMol](https://github.com/gouyuxin/PGMol)

PGMol is a pocket-conditioned molecular generation method with **ModePAFlow** sampling (affinity / site guidance, hotspot occupancy, QRG, and pose validation).

This repository contains **two code versions**:

| Path | Model | Description |
|------|--------|-------------|
| `.` (root) | `guide_bond` | Main release: simplified architecture + ModePAFlow |
| [`version0/`](version0/) | `guide_bond4` | Full bond4 interaction architecture (PCIM + pair probe, optional atom-feature writeback) + ModePAFlow |

Unless noted otherwise, commands below use the **root** (simplified) code. For `version0`, `cd version0` and set `--model_variant guide_bond4` with `configs/training_guide_bond4.yml`.

---

## 1. Installation and dependencies

### 1.1 Conda environment (recommended)

```bash
git clone https://github.com/gouyuxin/PGMol.git
cd PGMol

# Option A: recreate from the provided env file
conda env create -f environment.yml
conda activate pgmol

# Option B: use an existing PAFlow-compatible env (tested)
# conda activate paflow
```

PyTorch Geometric wheel builds depend on your CUDA / PyTorch combination. If `torch-scatter` / `torch-sparse` fail to install from pip, install matching wheels from [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for `torch==1.11.0`.

### 1.2 Core software dependencies

| Package | Typical version (tested) | Role |
|---------|--------------------------|------|
| Python | 3.9 | Runtime |
| PyTorch | 1.11.0 | Training / sampling |
| PyTorch Geometric (+ scatter/sparse/cluster) | 2.0.4 / 1.x | Graph layers |
| RDKit | ≥2022 | Molecule I/O, QED/SA |
| NumPy / SciPy / Pandas | 1.23 / 1.13 / 1.4 | Numerics |
| LMDB | 1.x | Pocket dataset storage |
| PyYAML / easydict / tqdm / networkx | — | Config and utilities |
| ProLIF | 2.0.3 | Interaction labels (training) |
| AutoDock Vina / Meeko | 1.2.2 / 0.1.dev3 | Affinity evaluation |
| PoseBusters | 0.6.5 | Physical validity checks |

Optional for some evaluation scripts: OpenBabel, BioPython.

GPU with CUDA is required for training and ModePAFlow sampling.

### 1.3 Repository layout

```text
PGMol/
  configs/           # training & sampling YAML
  models/            # generative model, VoteNet site model, interaction modules
  scripts/           # train / sample / evaluate / data preparation
  utils/             # ModePAFlow, QRG, PV, metrics helpers
  datasets/          # dataset loaders
  data/              # atom-count prior (atom_num_dataset.pkl)
  apo2mol_settings/  # Apo2Mol-specific configs and scripts
  version0/          # full guide_bond4 codebase
  environment.yml
```

---

## 2. Datasets

### 2.1 Primary benchmark: CrossDocked2020

- **Source / download:** [http://bits.csb.pitt.edu/files/crossdock2020/](http://bits.csb.pitt.edu/files/crossdock2020/)
- **Processed subset used in this work:** CrossDocked complexes with ligand RMSD ≤ 1.0 Å relative to the crystal pose (`crossdocked_v1.1_rmsd1.0`), following common SBDD practice (e.g. TargetDiff / DiffSBDD-style pocket10 processing).
- **Pocket radius:** 10 Å around the reference ligand (`pocket10`).

Please download the official CrossDocked2020 release from the link above, then run the preprocessing scripts in this repository (Section 3) or point configs to your already-processed LMDB paths.

### 2.2 Train / validation / test split

The pose split file used by default is:

```text
crossdocked_pocket10_pose_split_bond.pt
```

| Split | Size | Role |
|-------|------|------|
| `train` | 99,990 | Model training |
| `val` | 0 | Not used in the default split file |
| `test` | 100 | Held-out pockets for generation and evaluation |

Configs reference this split via `data.split` (see `configs/training_guide_bond.yml`). Sampling experiments in the paper typically use test indices `0–99` (100 pockets).

### 2.3 Ground-truth labels and supervision

| Signal | Source | How it is obtained |
|--------|--------|--------------------|
| Pocket structure | CrossDocked protein PDB | Residues within 10 Å of the reference ligand |
| Reference ligand | CrossDocked SDF | Crystal / docked pose after RMSD filtering |
| Atom / bond graphs | Preprocessed LMDB | Parsed coordinates, atom types, bonds |
| Binding affinity targets | Training annotations in LMDB | Used by the affinity head |
| Protein–ligand interaction labels | Offline ProLIF cache (LMDB) | 9 ProLIF interaction types on ligand–protein pairs within 6 Å (top-k = 5); used by the interaction prediction loss |

Interaction type vocabulary (ProLIF-style): Cationic, Anionic, XBAcceptor, XBDonor, CationPi, PiCation, PiStacking, HBAcceptor, HBDonor.

### 2.4 Auxiliary data

- `data/atom_num_dataset.pkl` — empirical atom-count prior for `sample_num_atoms: prior` / `predict`.
- ESP grids for VoteNet site guidance (path set via `--esp_dir`; not shipped in the repo).
- Optional Apo2Mol setting: see [`apo2mol_settings/README.md`](apo2mol_settings/README.md).

Update absolute paths in YAML configs (`data.path`, `data.split`, `data.interaction_lmdb`, ESP directories, checkpoints) to your local machine before training or sampling.

---

## 3. Data preprocessing (raw → model-ready)

All steps below start from the official CrossDocked2020 dump. Corresponding code lives under `scripts/data_preparation/`.

1. **Clean / filter by RMSD** (`clean_crossdocked.py`)  
   Keep poses with RMSD ≤ 1.0 Å using CrossDocked type files (`it2_tt_v1.1_completeset_train0.types`).

2. **Extract 10 Å pockets** (`extract_pockets.py`)  
   For each complex, keep protein residues within radius 10 Å of the ligand and write pocket PDB + ligand SDF.

3. **Build graph LMDB / bond features**  
   Convert pocket–ligand pairs into the LMDB consumed by training (`datasets/`). Bond-aware processing produces the `*_pocket10_bond` corpus used in configs.

4. **Train/test index split** (`split_pl_dataset.py` and related)  
   Produce `crossdocked_pocket10_pose_split_bond.pt` with `train` / `test` index lists.

5. **Interaction labels (optional but used for interaction loss)**  
   Offline ProLIF labeling into an LMDB aligned by the same keys as the pocket LMDB (`data.interaction_lmdb` in configs).

6. **Transforms at load time** (`data.transform` in YAML)  
   Example: `ligand_atom_mode: add_aromatic`, `random_rot: False`. No additional per-feature z-score normalization is applied beyond model-internal featurization.

Example (paths illustrative):

```bash
conda activate pgmol
cd /path/to/PGMol

python scripts/data_preparation/clean_crossdocked.py \
  --source /path/to/CrossDocked2020 \
  --dest /path/to/crossdocked_v1.1_rmsd1.0 \
  --rmsd_thr 1.0

python scripts/data_preparation/extract_pockets.py \
  --source /path/to/crossdocked_v1.1_rmsd1.0 \
  --dest /path/to/crossdocked_v1.1_rmsd1.0_pocket10 \
  --radius 10
```

Then point `configs/training_guide_bond.yml` to your processed LMDB and split.

---

## 4. Quick start on the test set (inputs / outputs)

This section is intended as a **minimal end-to-end check** on CrossDocked **test** pockets.

### 4.1 Inputs

| Input | Description |
|-------|-------------|
| Main checkpoint | Trained `guide_bond` (root) or `guide_bond4` (`version0`) weights |
| Site checkpoint | VoteNet checkpoint for pocket site votes |
| ESP directory | Precomputed ESP grids for the same pockets |
| Config YAML | e.g. `configs/sampling_guide_bond_site_prox_risk.yml` |
| Pocket range | `--start` / `--end` over test indices (smoke: `0 0`; full test: `0 99`) |

### 4.2 Smoke test (one pocket)

```bash
conda activate pgmol
cd /path/to/PGMol

CUDA_VISIBLE_DEVICES=0 python scripts/run_sample_guide_bond_site_prox_mode.py \
  --config configs/sampling_guide_bond_site_prox_risk.yml \
  --model_variant guide_bond \
  --main_ckpt /path/to/main.pt \
  --site_ckpt /path/to/site_votenet.pt \
  --esp_dir /path/to/esp_grids_pocket10 \
  --pos_grad_w 350 \
  --center_grad_schedule tier3 \
  --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0 \
  --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3 \
  --start 0 --end 0 \
  --result_path ./results/smoke_pocket0
```

### 4.3 Outputs

Under `--result_path` (example: `./results/smoke_pocket0`):

| Output | Meaning |
|--------|---------|
| `sdf_<idx>/` | Generated ligand SDF files for pocket `idx` |
| `result_<idx>.pt` | Per-pocket tensors / metadata from sampling |
| `sample.yml` (when copied) | Resolved sampling config snapshot |
| After evaluation | `vina*.pkl`, PoseBusters CSV, diversity / summary tables |

Default sampling uses the ModePAFlow schedule aligned with our reference runs (affinity weight 350, atom-site weight 700, tier schedule 25/15/10 with center weights 350/150/0, QRG and PV enabled on T0).

### 4.4 Full test set (100 pockets)

Use `--start 0 --end 99` and a dedicated `--result_path`. For atom count equal to the reference ligand, switch the config to `configs/sampling_guide_bond_site_prox_risk_ref.yml`.

---

## 5. Training

### 5.1 Main generative model (CrossDocked)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond.yml \
  --model_variant guide_bond
```

Resume:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond.yml \
  --model_variant guide_bond \
  --resume ./logs_paflow/<run>/checkpoints/latest.pt
```

Checkpoints are written under `logs_paflow/`. Multi-GPU: set `CUDA_VISIBLE_DEVICES=0,1,...`.

### 5.2 VoteNet site model

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_site_votenet_ddp.py \
  --config configs/training_site_votenet.yml
```

### 5.3 version0 (`guide_bond4`)

```bash
cd version0
CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond4.yml \
  --model_variant guide_bond4
```

---

## 6. Evaluation metrics

We report the following metrics on generated molecules (mean and/or median as in the paper figures). Uncertainty is summarized via **mean vs median** across molecules / pockets; per-pocket aggregates are used where noted.

| Metric | Direction | Description |
|--------|-----------|-------------|
| Vina Score | ↓ better | Autodock Vina affinity of the generated pose |
| Vina Min | ↓ better | Vina after local minimization |
| Vina Dock | ↓ better | Vina after redocking |
| QED | ↑ better | Quantitative Estimate of Drug-likeness (RDKit) |
| SA | ↑ better | Synthetic accessibility score (normalized as in our eval scripts) |
| Diversity | ↑ better | Pairwise structural diversity among samples in a pocket |
| PB-Valid (%) | ↑ better | PoseBusters physical / chemical validity rate |
| CFR (%) | ↑ better | Clash-free rate (molecule-level and pocket-mean) |

### Example evaluation commands

Protein structures for docking / PoseBusters should be the **full** pocket PDBs (e.g. `crossdocked_v1.1_rmsd1.0`), not only the truncated training graphs.

**Vina / QED / SA** (root or `version0` eval helpers):

```bash
SAMPLE=./results/smoke_pocket0
PROTEIN_ROOT=/path/to/crossdocked_v1.1_rmsd1.0

# version0 ships evaluate helpers; adjust PYTHONPATH if needed
PYTHONPATH=version0:$PYTHONPATH python version0/scripts/evaluate_pocket_parallel.py \
  --sample_path "$SAMPLE" \
  --protein_root "$PROTEIN_ROOT" \
  --pdb_idx 0 \
  --n_workers 8
```

**PoseBusters:**

```bash
PYTHONPATH=version0:$PYTHONPATH python version0/scripts/eval_posebusters.py \
  --sample_path "$SAMPLE" \
  --protein_root "$PROTEIN_ROOT" \
  --out "$SAMPLE/eval_results/posebusters.csv" \
  --workers 8
```

**Diversity / post summary:**

```bash
PYTHONPATH=version0:$PYTHONPATH python version0/scripts/evaluate_diffusion_post.py \
  --sample_path "$SAMPLE"
```

---

## 7. ModePAFlow sampling notes

ModePAFlow (default entry: `scripts/run_sample_guide_bond_site_prox_mode.py`):

- **T0:** guide/bond budget, hotspot occupancy, QRG, PV enabled as configured.
- **T2 / T3:** follow the shared site-prox schedule (atom → COM → none), without the T0-only refinements unless explicitly enabled.
- Risk-only baseline (no ModePAFlow post-refinement): `scripts/run_sample_guide_bond_site_prox_risk.py`.

---

## 8. Reproducibility checklist (software & data)

This README is written to support common journal software/data questionnaires:

1. **Open-source code link:** [https://github.com/gouyuxin/PGMol](https://github.com/gouyuxin/PGMol)
2. **Installable / documented dependencies:** `environment.yml` + Section 1
3. **Test-set instructions with clear I/O:** Section 4
4. **Dataset documentation (source, version/filter, splits, labels):** Sections 2–3  
   Primary source: [CrossDocked2020](http://bits.csb.pitt.edu/files/crossdock2020/)
5. **Preprocessing code:** `scripts/data_preparation/`
6. **Evaluation metrics:** Section 6

---

## 9. Citation

If you use this code or the associated models, please cite the PGMol paper (bibtex will be added upon publication).

```bibtex
@article{pgmol,
  title   = {PGMol},
  author  = {},
  journal = {},
  year    = {}
}
```

---

## 10. License and contact

Code is released for academic research. For questions, open a GitHub issue at [https://github.com/gouyuxin/PGMol](https://github.com/gouyuxin/PGMol).
