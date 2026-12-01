# Dataset layout

The preparation scripts accept complete XYZ point clouds in `.txt`, `.xyz`, `.pts`, or `.npy` format. Text files must be whitespace-separated numeric rows. Only the first three columns are used. Put one source object in each file, with one directory per class. Nested directories within each class are supported.

```text
data/raw/
├── Airplane/
│   ├── object_001.xyz
│   └── ...
└── Chair/
    ├── object_001.xyz
    └── ...
```

Generate a source-object split before generating crops. The preparation script normalizes each complete cloud, samples a complete reference, crops the normalized source directionally, and resamples the visible points. The structural cloud is sampled from the prepared partial cloud using FPS; it never uses hidden target points. The missing ratio refers to the source points removed before resampling, not to the number of rows in the saved partial file.

The output contains `remove_25`, `remove_50`, and `remove_75` directories, each with the nonempty split/class directories and matched `partial`, `structure`, and `full` subdirectories. `manifest.csv` records the generated samples and `dataset_metadata.json` records settings and the manifest fingerprint. Choose a fresh output directory for each preparation run.

No datasets or original experiment split lists are distributed here. Use data you have permission to access and redistribute. Generated manifests may contain local source paths; inspect them before sharing.
