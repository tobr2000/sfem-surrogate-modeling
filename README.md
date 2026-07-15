# SFEM Surrogate Modeling

Graph-based and physics-informed neural surrogates for predicting stress fields
on stochastic finite-element meshes. This repository accompanies the SFEM
experiments in the OrthoSense paper and presents the work as a reproducible
engineering-ML case study.

This is one half of the OrthoSense paper companion. The linked FEBio study is
available in [`tobr2000/febio-foot-surrogate-pipeline`](https://github.com/tobr2000/febio-foot-surrogate-pipeline).

![Representative SFEM meshes](results/figures/fig00a_sfem_meshes.png)

## What this project demonstrates

- variable-size 3D mesh learning with graph neural operators;
- FFN, GNO, hybrid PINN, and phased specialist/refiner architectures;
- mechanics-aware preprocessing and boundary-field verification;
- raw- and normalized-stress evaluation with regression baselines;
- reproducible experiment selection from exported W&B histories.

## Dataset provenance and credit

This project builds on the **SFEM Dataset** created by **Jessica Ezemba,
Christopher McComb, and Conrad Tucker** at Carnegie Mellon University's Design
Research Collective. We did not create or relicense their source dataset.

- Dataset: [`cmudrc/SFEM` on Hugging Face](https://huggingface.co/datasets/cmudrc/SFEM)
- Generation code: [`cmudrc/SFEM` on GitHub](https://github.com/cmudrc/SFEM)
- Original paper: [*Neural Network Surrogate Modeling for Stochastic FEM Using
  3D Graph Representations: A Comparative Study*](https://doi.org/10.1115/1.4069278)

The source work provides random 3D geometries, FEniCSx simulations, stochastic
point-load classes, mesh/boundary features, and von Mises stress targets. This
repository adds an independently developed preprocessing, evaluation, and
FFN/GNO/PINN comparison pipeline for the OrthoSense study.

## Data availability

The project-ready source and augmented data are archived together in the
**OrthoSense SFEM Source and Augmented Dataset** on Zenodo:
[doi:10.5281/zenodo.21372257](https://doi.org/10.5281/zenodo.21372257).
The archive preserves `sfem_dataset/` and `sfem_dataset_augmented/` as separate
trees and includes a SHA-256 manifest. The DOI is reserved and will resolve
after the Zenodo record is published.

## Repository map

- `src/`: active preprocessing, models, training, evaluation, and orchestration;
- `configs/`: experiment configurations (copy and adapt paths locally);
- `slurm/`: cluster job examples;
- `data/`: dataset documentation and manifests, not the full dataset;
- `results/paper_runs/`: the four W&B exports needed to reproduce the paper selections;
- `results/tables/`: selected checkpoints and regression baselines;
- `results/figures/`: compact paper-facing visual evidence.

## Paper-selected runs

| Method | Raw von Mises | Normalized von Mises |
|---|---|---|
| FFN | `arbg0vl9` | `arbg0vl9` |
| GNO | `1ld0ql0c` | `1ld0ql0c` |
| PINN | `rerywmsg` | `6e5ft6k5` |

Selections are recorded in `results/tables/selected_runs_*.csv`. Each run folder
contains the exported configuration, summary, compressed metric history, and
available source snapshot. Raw W&B binary stores and checkpoints are excluded.

## Getting started

Create a Python 3.11+ environment and install the packages in `requirements.txt`.
Download the SFEM data as described in `data/README.md`, then adapt the paths in
`configs/sfem_config.yaml`.

```bash
python src/build_sfem_cache.py
python src/sfem_orchestrator.py --help
python src/analyze_sfem_regression.py --help
```

Large-scale training requires PyTorch/PyTorch Geometric versions compatible
with the target CPU/GPU environment. The Slurm files are examples and should be
adapted to the local cluster rather than submitted unchanged.

## Scope and limitations

The models learn simulation outputs for the represented geometry, loading,
mesh, and material distributions. They are research surrogates—not validated
solvers for safety-critical engineering decisions.

![Surrogate architecture](results/figures/fig00_model_schematic.png)

## Citation and licence

See `CITATION.cff` for citing this software and `data/README.md` for the upstream
SFEM dataset citation. Code is released under the MIT licence unless a file
states otherwise. Dataset files remain governed by their source licence.
