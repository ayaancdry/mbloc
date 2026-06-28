# MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes

**Authors:** Ayaan Choudhury, Preet Savalia, Anirudh Pydah, Avinash Sharma · IIT Jodhpur

Paper: [arXiv:2606.08744](https://arxiv.org/abs/2606.08744) · Code: [github.com/ayaancdry/MBLoc](https://github.com/ayaancdry/MBLoc)

Supports two datasets with dataset-specific dataloaders and scripts:


| Dataset         | Dataloader                          | Train                 | Test                 |
| --------------- | ----------------------------------- | --------------------- | -------------------- |
| NCLT            | `data_loaders/dataloader_nclt.py`   | `src/train_nclt.py`   | `src/test_nclt.py`   |
| Oxford RobotCar | `data_loaders/dataloader_oxford.py` | `src/train_oxford.py` | `src/test_oxford.py` |




## Setup

Tested with conda environment `3d_vision` (Python 3.10, PyTorch 2.10 + CUDA 12.8).

```bash
# Install PyTorch first (CUDA 12.8 — match your driver/CUDA if different)
pip install torch==2.10.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# Remaining dependencies (pinned to 3d_vision versions)
pip install -r requirements.txt
```

Update dataset paths in `config_files/config_nclt.json` and `config_files/config_oxford.json` before training.

## NCLT dataset

Download the [NCLT dataset](https://robots.engin.umich.edu/nclt/) from the University of Michigan. For each sequence you use, download:

- **Velodyne** — `vel.tar.gz` for that session date
- **Ground Truth Pose** — `groundtruth.csv` for that session date

Extract `vel.tar.gz` inside a folder named after the session date (e.g. `2012-02-18/`). This creates a `velodyne_sync/` directory of raw Velodyne `.bin` scans. Place the ground-truth file in the same sequence folder and rename it to `groundtruth_<date>.csv` (e.g. `groundtruth_2012-02-18.csv`).

Convert `velodyne_sync/` → `velodyne_left/` using `nclt_process.py`:

```bash
python nclt_process.py --nclt_root /path/to/NCLT --sequences 2012-02-18 2012-02-02 2012-05-11 2012-01-22 2012-02-12
```

**Sequences used in** `config_nclt.json`**:**


| Split | Sequences                                              |
| ----- | ------------------------------------------------------ |
| Train | `2012-01-22`, `2012-02-02`, `2012-02-18`, `2012-05-11` |
| Test  | `2012-02-12`, `2012-02-19`, `2012-03-31`, `2012-05-26` |


Set `data.nclt_root` in `config_files/config_nclt.json` to your dataset root. On first run, `NCLT_pose_stats.txt` is created automatically at the root for pose normalization.

### Expected directory layout

```
/path/to/NCLT/                          ← nclt_root (set in config)
├── NCLT_pose_stats.txt                 ← auto-generated on first train/val load
├── 2012-01-22/
│   ├── groundtruth_2012-01-22.csv
│   ├── velodyne_sync/                  ← from vel.tar.gz (optional after conversion)
│   └── velodyne_left/                  ← required: float32 .bin scans
│       ├── 1329600087811531.bin
│       └── ...
├── 2012-02-02/
│   ├── groundtruth_2012-02-02.csv
│   └── velodyne_left/
│       └── *.bin
├── 2012-02-12/
│   ├── groundtruth_2012-02-12.csv
│   └── velodyne_left/
│       └── *.bin
└── ... (one folder per sequence date)
```

Each `.bin` filename is the scan timestamp (microseconds). The dataloader may also cache interpolated poses as `velodyne_left_False.h5` inside each sequence folder.

## Oxford Radar RobotCar dataset

For this project, the **subsampled Oxford Radar RobotCar dataset** was used. You can download the preprocessed dataset from the [HypLiLoc repository](https://github.com/sijieaaa/HypLiLoc) (see their README for the Google Drive link).

After downloading and extracting, point `data.oxford_root` in `config_files/config_oxford.json` to the dataset root.

**Sequences used in** `config_oxford.json`**:**


| Split | Sequences                                                                                  |
| ----- | ------------------------------------------------------------------------------------------ |
| Train | `2019-01-11-14-02-26`, `2019-01-14-12-05-52`, `2019-01-14-14-48-55`, `2019-01-18-15-20-12` |
| Test  | `2019-01-15-13-06-37`, `2019-01-17-14-03-00`, `2019-01-18-14-14-42`                        |




### Expected directory layout

```
/path/to/Radar_RobotCar/                ← oxford_root (set in config)
├── Oxford_pose_stats.txt               ← auto-generated on first train/val load
├── train_split.txt                     ← optional split files
├── valid_split.txt
├── 2019-01-11-14-02-26-radar-oxford-10k/
│   ├── velodyne_left.timestamps
│   ├── velodyne_left_fps_4096_3_float32_npy/
│   │   ├── 1547215350181028.npy
│   │   └── ...
│   └── gps/
│       ├── ins.csv
│       └── gps.csv
├── 2019-01-14-12-05-52-radar-oxford-10k/
│   ├── velodyne_left.timestamps
│   ├── velodyne_left_fps_4096_3_float32_npy/
│   └── gps/
└── ... (one folder per sequence, named <sequence-id>-radar-oxford-10k)
```

Each sequence folder must contain subsampled `.npy` point clouds (`velodyne_left_fps_4096_3_float32_npy/`), LiDAR timestamps (`velodyne_left.timestamps`), and INS poses (`gps/ins.csv`). Sensor extrinsics for pose interpolation are bundled in `data/robotcar_sdk/extrinsics/`. The dataloader may cache interpolated poses as `velodyne_left_False.h5` per sequence.

## Training

Training writes to `training.output_dir` from the config (`outputs_nclt/` or `outputs_oxford/`). **Only two checkpoint files are kept:**


| File                        | Description                                                    |
| --------------------------- | -------------------------------------------------------------- |
| `mbloc_last_checkpoint.pth` | Latest epoch (overwritten every epoch; use to resume training) |
| `mbloc_best_model.pth`      | Best validation loss (updated only when val loss improves)     |


TensorBoard logs are saved under `logs/` inside the same output directory.

```bash
# NCLT
python src/train_nclt.py --config config_files/config_nclt.json

# Oxford RobotCar
python src/train_oxford.py --config config_files/config_oxford.json
```

## Testing

```bash
# NCLT
python src/test_nclt.py \
  --config config_files/config_nclt.json \
  --checkpoint outputs_nclt/mbloc_best_model.pth

# Oxford
python src/test_oxford.py \
  --config config_files/config_oxford.json \
  --checkpoint outputs_oxford/mbloc_best_model.pth
```

## Repository layout

```
MBLoc/
├── nclt_process.py       # NCLT velodyne_sync → velodyne_left conversion
├── pose_util.py          # Pose processing helpers
├── utils.py              # Training/eval utilities
├── launch_tensorboard.py
├── src/                  # Model, loss, train/test entry points
├── data_loaders/         # Plane projection + NCLT/Oxford dataloaders
├── config_files/         # config_nclt.json, config_oxford.json
├── visualisation_trajectory/  # Trajectory plots (NCLT + Oxford)
├── extras/               # Optional analysis / viz scripts
└── data/robotcar_sdk/
```

## Citation

If you use MB-Loc, please cite:

```bibtex
@article{choudhury2026mb,
  title={MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes},
  author={Choudhury, Ayaan and Savalia, Preet and Pydah, Anirudh and Sharma, Avinash},
  journal={arXiv preprint arXiv:2606.08744},
  year={2026}
}
```

## Acknowledgments

We thank the authors of [DiffLoc](https://github.com/liw95/DiffLoc) and [SGLoc](https://github.com/liw95/SGLoc/tree/main) for providing their code open source.