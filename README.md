# Navigation-Memory

Toward Reliable Object Navigation: Finite-State Executive Control for Action Consistency

## Introduction

This project addresses the **action consistency gap** in zero-shot object navigation: despite strong perception from vision-language models (VLMs), existing methods suffer from unstable decision-making, leading to three failure modes -- subgoal thrashing, rotational stagnation, and commitment failure.

We propose a **Finite-State Executive (FSE)** decision layer that sits between the perception frontend and the low-level planner. FSE is a deterministic six-state machine (SEARCH, SUSPECT, APPROACH, VERIFY, FAILOVER, SUCCESS) equipped with:

- **Sequential belief maintenance** -- confidence and negative evidence updates for object candidates
- **Goal commitment** -- temporal and spatial guards that prevent premature subgoal switching
- **Anti-spin constraint** -- cumulative translation tracking to detect and break rotational stagnation
- **Deterministic fallback** -- structured recovery from unreachable or failed subgoals

The perception pipeline (GroundingDINO, BLIP-2, YOLOv7, MobileSAM) and low-level planner (FLAM) remain unchanged. FSE is inference-only and requires no additional training.

Built on top of [ApexNav](https://github.com/Robotics-STAR-Lab/ApexNav).

## Installation

Tested on Ubuntu 20.04, ROS Noetic, Python 3.9.

### 1. System Dependencies

```bash
sudo apt update
sudo apt-get install libarmadillo-dev libompl-dev
```

### 2. Clone Repository

```bash
git clone git@github.com:Lagrangeli/navigation-memory.git
cd navigation-memory
```

### 3. External Code Dependencies

```bash
git clone git@github.com:WongKinYiu/yolov7.git
git clone https://github.com/IDEA-Research/GroundingDINO.git
```

### 4. Model Weights

Download and place in `data/`:

```bash
wget -O data/groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
wget -O data/yolov7-e6e.pt https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt
```

`mobile_sam.pt` -- download from [MobileSAM weights](https://github.com/ChaoningZhang/MobileSAM/tree/master/weights/mobile_sam.pt) and place in `data/`.

### 5. Conda Environment

```bash
conda env create -f apexnav_environment.yaml -y
conda activate apexnav
```

### 6. PyTorch

```bash
# Check your CUDA version with: nvcc --version
# CUDA 11.8
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu121
# CUDA 12.4
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu124
```

### 7. Habitat Simulator

```bash
git clone https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab && git checkout tags/v0.3.1
pip install -e habitat-lab
pip install -e habitat-baselines
cd ..
```

Ensure `numpy==1.23.5` and `numba==0.60.0` are installed. Numpy-related warnings during installation can be ignored.

### 8. Remaining Dependencies

```bash
pip install salesforce-lavis==1.0.2
pip install -e .
```

## Datasets

Refer to the [official Habitat datasets documentation](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md). Both HM3D and MP3D scene datasets require applying for access.

<details>
<summary>Expected data/ directory structure</summary>

```
data
├── datasets
│   └── objectnav
│       ├── hm3d
│       │   ├── v1
│       │   │   └── val
│       │   └── v2
│       │       └── val
│       └── mp3d
│           └── v1
│               └── val
├── scene_datasets
│   ├── hm3d
│   │   └── val
│   │       ├── 00800-TEEsavR23oF
│   │       └── ...
│   ├── hm3d_v0.2 -> hm3d
│   └── mp3d
│       ├── 17DRP5sb8fy
│       └── ...
├── groundingdino_swint_ogc.pth
├── mobile_sam.pt
└── yolov7-e6e.pt
```
</details>

## Usage

All commands require the `apexnav` conda environment to be activated.

### 1. ROS Compilation

```bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### 2. Start VLM Servers

Each command runs in a separate terminal (or tmux pane):

```bash
python -m vlm.detector.grounding_dino --port 12181
python -m vlm.itm.blip2itm --port 12182
python -m vlm.segmentor.sam --port 12183
python -m vlm.detector.yolov7 --port 12184
```

### 3. Launch ROS Nodes

```bash
source ./devel/setup.bash && roslaunch exploration_manager rviz.launch
source ./devel/setup.bash && roslaunch exploration_manager exploration.launch
```

### 4. Run Evaluation

```bash
source ./devel/setup.bash

# Full dataset evaluation
python habitat_evaluation.py --dataset hm3dv2

# Single episode
python habitat_evaluation.py --dataset hm3dv2 test_epi_num=10

# With video recording
python habitat_evaluation.py --dataset hm3dv2 need_video=true
```

Supported datasets: `hm3dv1`, `hm3dv2` (default), `mp3d`.

### Output

Evaluation results are saved to the `outputs/` directory:

- `record.txt` -- cumulative metrics (SR, SPL, Soft-SPL, DtG)
- `episode_metrics.csv` -- per-episode detailed metrics
- `videos/` -- episode videos (when `need_video=true`), organized by result type (success/fail)

## Key Modified Files

| File | Description |
|------|-------------|
| `src/planner/exploration_manager/include/exploration_manager/exploration_fsm.h` | FSE states, constants, and memory structures |
| `src/planner/exploration_manager/src/exploration_fsm.cpp` | FSE state machine implementation |
| `habitat_evaluation.py` | Enhanced evaluation with per-episode CSV logging and missing-scene handling |
| `config/habitat_eval_hm3dv2.yaml` | Evaluation configuration |

## Acknowledgment

- [ApexNav](https://github.com/Robotics-STAR-Lab/ApexNav) -- base navigation framework
- [VLFM](https://github.com/bdaiinstitute/vlfm) -- vision-language frontier maps
- [FUEL](https://github.com/HKUST-Aerial-Robotics/FUEL) -- frontier exploration framework
