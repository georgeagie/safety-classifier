# Safety Classifier

A research project that labels the control of a simulated 2D agent as nominal or safety-critical. A neural network then learns to predict that label from the agent position, the control, and the position of the agent relative to the obstacle.

![Animation of one simulated run with two obstacles](output/GIFs/static_obs.gif)

*One simulated run. The agent (green dot) moves to the goal (red star) and goes around two obstacles (red circles).*

## How it works

1. **Simulate.** An agent moves in a 2D area toward a goal. A finite-horizon LQR controller gives the nominal control. A control barrier function (CBF) filter then changes that control to keep the agent away from circular obstacles. The filter solves a quadratic program (QP) with `qpax` at each time step.
2. **Label.** Each time step gets a label: 1 (safety-critical) or 0 (nominal).
   - Single-integrator scripts: when the slack of the first CBF constraint in the QP is at or below a threshold, the label is 1. The first constraint is for the first obstacle.
   - Double-integrator scripts: when the CBF changes the control by more than 1.0, the label is 1. The change is the norm of the filtered control minus the LQR control.
3. **Train.** The notebook `safety_classifier.ipynb` trains a multi-layer perceptron (MLP) on the tabular dataset from `data_point_generator.py`.

## Features

- Two agent models from `dynamaxsys`: a 2D single integrator (the control is a velocity) and a 2D double integrator (the control is an acceleration).
- Static and moving obstacles. `di2d_image_generation.py` puts up to 3 obstacles in each run, and each obstacle moves with a probability of 0.5.
- A tabular dataset. Each sample has six features: the agent position, the filtered control, and the agent position minus the obstacle position.
- Image datasets. Each image shows the agent (a blue dot with a blue arrow) and the obstacles (red circles). In the single-integrator images, the arrow shows the control. In the double-integrator images, the arrow shows the agent velocity. A red arrow at each moving obstacle shows its velocity.
- A PyTorch MLP classifier (input, then 128, 64 and 32 units with ReLU, then 1 output). The training uses a 70/30 stratified split, `BCEWithLogitsLoss` with a positive-class weight, Adam (learning rate 0.001), a batch size of 64 and 30 epochs.
- Evaluation on the test split. The notebook calculates accuracy, precision, recall and F1, and prints the accuracy. It also plots the training loss and a confusion matrix.

## Tech stack

- Simulation: Python, JAX, `dynamaxsys`, `qpax`, NumPy, Matplotlib and Pillow. The scripts also import `cbfax`, but they build the CBF constraint by hand.
- Notebook: PyTorch, scikit-learn, seaborn and Matplotlib. The notebook was written for Google Colab.

## Getting started

### Prerequisites

- Python 3 with `venv` and `pip`.
- A desktop session for `single_sim_playground.py` and `single_sim_double_integrator.py`. These scripts open a Qt plot window.

### Install

```bash
git clone https://github.com/georgeagie/safety-classifier.git
cd safety-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the scripts from the repository root. The scripts use relative paths to `data/` and `output/`.

CAUTION: The scripts write over committed files in `data/` and `output/`. To keep the committed files, run the scripts in a copy of the repository.

| Command | What it simulates | What it writes |
|---|---|---|
| `python data_point_generator.py` | 200 single-integrator runs, 30 time steps each, 1 obstacle per run | `data/master_sim_data_filtered_augmented.npz`, `output/run_*_trajectory.png` |
| `python sim_with_images.py` | 1 single-integrator run, 1 obstacle | `output/si2d_sim_images/`, `data/binary_classification_image_data.npz` |
| `python sim_with_images_double_int.py` | 1 double-integrator run, 2 obstacles (1 moves) | `output/di2d_sim_images/`, `data/di2d_binary_classification_image_data.npz` |
| `python di2d_image_generation.py` | 240 double-integrator runs, up to 3 obstacles per run | `output/di2d_sim_images_hierarchical/critical_unsafe/` and `.../nominal_safe/` |
| `python single_sim_playground.py` | 1 single-integrator run, 2 obstacles, with a plot window | `data/safe_profile.npz` |
| `python single_sim_double_integrator.py` | 1 double-integrator run, 2 static obstacles, with a plot window | `output/frames_static_obs/`, `data/safe_profile.npz` |
| `python generate_gif.py` | No simulation | Reads `output/to_gif/*.png` and writes `output/GIFs/demo_1.gif` |

To make a GIF:

1. Make the folder `output/to_gif/`.
2. Copy the PNG frames into `output/to_gif/`.
3. Run `python generate_gif.py`.
4. Close the animation window. The script writes the GIF after the window closes.

### Notebook

The notebook mounts Google Drive and reads the dataset from a path in Drive. The data cell sets this path in `file_path`.

To run the notebook in Google Colab:

1. Upload `data/master_sim_data_filtered_augmented.npz` to your Google Drive.
2. Open `safety_classifier.ipynb` in Colab.
3. In the data cell, set `file_path` to the path of the uploaded file.
4. Run all cells.

To run the notebook locally:

1. Install Jupyter with `pip install notebook`.
2. Run `jupyter notebook safety_classifier.ipynb`.
3. Do not run the `drive.mount` cell.
4. In the data cell, set `file_path = "data/master_sim_data_filtered_augmented.npz"`.
5. Run the other cells.

## Results

The saved output of the notebook shows a test accuracy of 99.77% on 2,584 test samples. That run used a dataset of 8,611 samples with 8 features. This dataset is not the committed dataset (see [Known limits](#known-limits)).

The notebook summary also says that the simulated data has little or no noise.

## Project structure

```text
safety-classifier/
├── safety_classifier.ipynb           # trains and evaluates the MLP classifier
├── data_point_generator.py           # tabular dataset from 200 single-integrator runs
├── sim_with_images.py                # labeled images from 1 single-integrator run
├── sim_with_images_double_int.py     # labeled images from 1 double-integrator run
├── di2d_image_generation.py          # labeled images from 240 double-integrator runs
├── single_sim_playground.py          # 1 single-integrator run with plots
├── single_sim_double_integrator.py   # 1 double-integrator run with plots and frames
├── generate_gif.py                   # makes a GIF from PNG frames
├── requirements.txt
├── data/
│   ├── master_sim_data_filtered_augmented.npz   # tabular dataset for the notebook
│   ├── binary_classification_image_data.npz     # image paths and labels
│   ├── di2d_binary_classification_image_data.npz
│   ├── safe_profile.npz
│   └── safe_profile_full.npz
└── output/
    ├── GIFs/                         # dynamic_obs.gif, static_obs.gif, traj_only.gif
    ├── frames_static_obs/, frames_dynamic_obs/, si2d_sim_images/, di2d_sim_images/   # 163 simulation frames (PNG)
    ├── di2d_hierarchical_image_data.npz
    ├── run_*_trajectory.png          # 5 trajectory plots from data_point_generator.py
    └── cbf.png, prop_LQR.png, prop_controller.png
```

## Known limits

- The committed data and the saved notebook output do not match the current code:
  - `data_point_generator.py` now writes 6,000 samples with 6 features.
  - The committed `data/master_sim_data_filtered_augmented.npz` has 8,018 samples with 6 features.
  - The saved notebook output shows 8,611 samples with 8 features.
- `di2d_image_generation.py` prints that it saved `output/di2d_hierarchical_image_data.npz`, but the script has no code that writes this file. The committed file lists 6,258 images, and these images are not in the repository.
- `data/binary_classification_image_data.npz` lists images in `output/sim_images/`. This folder is not in the repository. `sim_with_images.py` now writes to `output/si2d_sim_images/`.
- No code in this repository trains a model on the image datasets.
