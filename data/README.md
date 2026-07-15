# SFEM data

The complete dataset is intentionally not stored in Git. Obtain it from the
original [`cmudrc/SFEM` Hugging Face dataset](https://huggingface.co/datasets/cmudrc/SFEM)
and consult the [generation repository](https://github.com/cmudrc/SFEM), subject
to the source licence. Credit belongs to Jessica Ezemba, Christopher McComb,
and Conrad Tucker; cite their [Journal of Mechanical Design paper](https://doi.org/10.1115/1.4069278).

Expected layout:

```text
sfem_dataset/
  Pytorch_Geometric_Files/
    processed/train_data.pt
    processed/val_data.pt
    raw_train_data.tar.gz
    raw_val_data.tar.gz
```

The cluster inventory measured approximately 10.1 GB and 1.79 GB for the
processed train/validation files and 3.21 GB and 570 MB for the raw archives.
`manifests/dataset_manifest.json` records the four required objects and their
SHA-256 checksums. Stable public download URLs must be added before release.
