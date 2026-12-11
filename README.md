<div align="center">

# DebrisBench

### Evaluating and Improving Robotic Grasping and<br>Sorting of Construction and Demolition Waste

**Jiuyi Xu**<sup>1</sup>, **Meida Chen**<sup>2</sup>, **Yuhai Wang**<sup>3</sup>, **Yang Ye**<sup>3</sup>, **Yangming Shi**<sup>1</sup>

<sup>1</sup>Colorado School of Mines &nbsp;&nbsp; <sup>2</sup>USC Institute for Creative Technologies &nbsp;&nbsp; <sup>3</sup>Northeastern University

<a href="https://arxiv.org/abs/2612.16100"><img src="https://img.shields.io/badge/arXiv-2612.16100-b31b1b.svg" alt="arXiv:2612.16100"></a>
<img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT">
<img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+">

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of DebrisBench">
</p>

<p align="center"><em><b>DebrisBench.</b> Grasping in simulation, recognition on real photographs, and sorting.</em></p>

**The benchmark** has 1,400 held-out simulated scenes with debris of six material classes, an oracle that measures how much
of each pile the gripper can clear, material recognition on photographs of real debris, and sorting, where the measured
recognition errors are injected into the simulation.

**The method** clears a pile from depth images alone. A geometric planner (TD-D) proposes grasps, and a small network
trained on simulated trials predicts which of them will succeed (TD-D+F). The planner infers its pad friction and its
hand-eye calibration error from its own grasps.

<p align="center">
  <img src="assets/approach.png" width="100%" alt="The proposed method on a real heap">
</p>

<p align="center"><em>The proposed method on a real heap, from candidate grasps to execution and feedback.</em></p>

## Results

<p align="center">
  <img src="assets/sim_heap.gif" width="49%" alt="TD-D+F clears a simulated heap of thirty pieces">
  <img src="assets/real_heap.gif" width="49%" alt="TD-D+F clears a real heap of eight pieces on a Franka Research 3">
</p>

<p align="center"><em>TD-D+F clears a simulated heap of 30 pieces (left) and a real heap of 8 on a Franka Research 3 (right,
45x speed).</em></p>

### Simulation

Clearance rate (%) with two attempts per object. *Debris* is the mean over the four debris tiers S10 to H30 and GSR the
grasp success rate on them. Every set has 100 test scenes and is described [below](#scenes).

| Planner | Debris | GSR | S10 | P10 | P20 | H30 | N20 | B20 | R20 | D20 | CH10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle, top-down | 96.8 | | 96 | 96 | 98 | 97 | 97 | 96 | 97 | 92 | 100 |
| Oracle, tilted | 98.3 | | 98 | 98 | 99 | 98 | 99 | 99 | 99 | 97 | 100 |
| Full-state planner | 87.8 | 54 | 90 | 89 | 90 | 83 | 88 | 86 | 91 | 76 | 99 |
| TD-M (masks) | 88.1 | 85 | 92 | 87 | 88 | 86 | 84 | 83 | 83 | 79 | 99 |
| TD-D (depth only) | 84.8 | 49 | 89 | 84 | 85 | 81 | 81 | 82 | 79 | 65 | 96 |
| TD-D+M (memory) | 94.3 | 59 | 95 | 93 | 96 | 94 | 95 | 92 | 83 | 86 | 96 |
| **TD-D+F (predictor)** | **95.6** | **66** | **95** | **95** | **97** | **96** | **96** | **95** | **95** | **91** | **98** |
| &nbsp;&nbsp; reject option | 90.9 | 98 | 93 | 89 | 90 | 91 | 91 | 88 | 88 | 80 | 97 |
| CGN+CF | 59.4 | 32 | 64 | 70 | 56 | 47 | 62 | 51 | 49 | 37 | 84 |
| VGN+CF | 59.2 | 39 | 61 | 65 | 59 | 52 | 65 | 55 | 59 | 41 | 82 |
| &nbsp;&nbsp; tuned | 69.6 | 34 | 72 | 73 | 69 | 65 | 73 | 66 | 63 | 46 | 91 |
| &nbsp;&nbsp; and fine-tuned | 88.5 | 62 | 88 | 88 | 90 | 88 | 89 | 85 | 81 | 79 | 93 |

CGN is Contact-GraspNet, VGN the Volumetric Grasping Network, CF a collision filter. VGN+CF was also tuned and then
fine-tuned on simulated debris. On the regular blocks and cans of C10 and CP10 every planner clears at least 97%.

What inferring the hidden parameters brings to TD-D+F with the reject option, cleared / GSR (%):

| Hidden parameter | Nominal | Dusty pads<br>D20 | Dust per piece<br>V20 | Friction<br>x 0.25 | Calibration error<br>E20 | Combined<br>X20 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| not inferred | 88 / 98 | 83 / 81 | 85 / 84 | 83 / 62 | 77 / 72 | 82 / 65 |
| **inferred** | **91 / 98** | **80 / 93** | **83 / 92** | **79 / 86** | **90 / 97** | **86 / 92** |
| given | 92 / 98 | 80 / 96 | 83 / 92 | 77 / 89 | 92 / 99 | 87 / 95 |

### Real robot

Clusters of six and heaps of eight real pieces (timber, plastic pipe, concrete) on a Franka Research 3, each laid out once
per planner, next to the results in a simulated twin.

| Planner | Pieces cleared | Successful grasps | Twin: cleared | Twin: GSR |
|---|---:|---:|---:|---:|
| TD-D | 41 / 42 | 41 / 45 | 99% | 95% |
| TD-D+M | 42 / 42 | 44 / 48 | 99% | 96% |
| TD-D+F, reject option | 41 / 42 | 42 / 46 | 98% | 98% |

## Install

```bash
git clone https://github.com/jiuyixu25/DebrisBench.git && cd DebrisBench
pip install -e ".[test]"
python -m pytest -q tests        # about a minute
```

The simulator is MuJoCo. It renders the depth images off screen through EGL. On a machine without a GPU set
`MUJOCO_GL=osmesa`. Tested with Python 3.12, MuJoCo 4.0 and PyTorch 2.10.

## Run the planners

```bash
python scripts/evaluate.py --planner TD-D+F                  # with the predictor
python scripts/evaluate.py --planner TD-D+F --reject 0.5     # with the reject option
python scripts/evaluate.py --planner TD-D+M                  # with the memory
python scripts/evaluate.py --planner TD-D                    # depth only
python scripts/evaluate.py --planner TD-M                    # with ground-truth masks

# with touch-based calibration, on the sets that have a calibration error
python scripts/evaluate.py --planner TD-D+F --reject 0.5 --calibrate --sets E20 X20
```

The default is the four debris tiers, 400 scenes, which take TD-D+F about 15 minutes with `--workers 12`. `--sets` chooses
other sets and `--n 5` the first five scenes of each. The script prints the clearance rate, the GSR and the attempts per
cleared object, and writes every attempt to `outputs/`. Episodes repeat exactly on one machine. On another, rounding in the
contact solver changes single episodes but hardly the averages.

```bash
python scripts/run_oracle.py --mode top-down --sets P20      # or tilted, or full-state

pip install -e ".[video]"
python scripts/record_episode.py --scene data/scenes/test/H30/0020.json --out outputs/h30.mp4
```

## Evaluate your own planner

A planner is a class with the camera views it needs and a method that returns grasps, best first.

```python
from debrisbench.env import Grasp

class MyPlanner:
    cameras = ("top",)  # or "side0" to "side3" (oblique), "scan0" to "scan5" (a ring of six)

    def plan(self, obs):
        view = obs["views"][0]
        depth, K, T_wc = view["depth"], view["K"], view["T_wc"]  # meters, intrinsics, camera pose
        masks = view["seg"]  # ground truth, if the planner is to use it
        ...
        return [Grasp.top_down(xy, z, yaw, width), ...]  # or Grasp(pos, R, width), in any direction
```

```bash
python scripts/evaluate.py --planner my_planner.py:MyPlanner --workers 12
```

[`examples/highest_point.py`](examples/highest_point.py) is a complete one. The memory (`--memory 0.05`) works with any
planner, and touch-based calibration (`--calibrate`) with any planner of vertical grasps.

## Plan on your own depth images

<img align="right" src="assets/plan_from_depth.jpg" width="38%" alt="Grasps planned on a depth image of a real heap">

```bash
python examples/plan_from_depth.py \
    examples/real_heap.npz --image examples/real_heap.jpg
```

The input is a depth image, the camera intrinsics and the pose of the camera over the workspace. The example is the heap
in the figure above, seen by the wrist camera of our robot. The best grasp is red.

On a robot, pass the outcome of every grasp to `planner.feedback`, which updates the belief over the pad friction.
[`debrisbench/calibration.py`](debrisbench/calibration.py) wraps a planner for touch-based calibration. It needs the height
at which each guarded approach stopped.

<br clear="right">

## Scenes

| Set | Scenes |
|---|---|
| S10 | ten pieces of debris, flat and without overlap |
| P10, P20 | piles of ten and twenty |
| H30 | a heap of thirty with long pieces leaning on it |
| C10, CP10 | ten regular blocks and cans, singulated or piled |
| CH10 | piles of ten household objects, the test objects of VGN |
| N20 | P20 with rigid compounds: bent bars, pipes with an elbow or a tee, nailed timber, concrete with protruding rebar |
| B20 | P20 with laser-scanned ballast stones in place of the concrete pieces. B20g has the generated pieces |
| R20 | P20 on an uneven floor with 120 fixed lumps |
| D20, V20 | P20 with dusty pads: the friction is scaled by 0.25 to 1, per scene or per piece, unknown to the planner |
| E20 | P20 with a calibration error of up to 10 mm in the plane, 6 mm in height and 1.5° in yaw, for twenty sites of five piles |
| X20 | the pieces of N20 on the floor of R20, with one dust factor and one calibration error per site |

The test scenes are in `data/scenes/test`, one JSON file each. [`debrisbench/benchmark.py`](debrisbench/benchmark.py)
defines the sets, and `scripts/make_scenes.py` generates new ones:

```bash
python scripts/make_scenes.py --split train --sets P20 N20 --n 100 --workers 16
```

```python
from debrisbench.pile import PileConfig, generate_pile

spec = generate_pile(PileConfig(n_objects=15, arrangement="heap", mix="nonconvex", seed=1))
spec.save("data/scenes/mine/heaps/0000.json")  # --scenes data/scenes/mine --sets heaps
```

The simulation itself is changed with the fields of `SceneConfig` and `ExecConfig`:

```bash
python scripts/evaluate.py --planner TD-D --scene-kwargs '{"gripper": {"stroke": 0.06}}'
python scripts/evaluate.py --planner TD-D --exec-kwargs '{"depth_noise_scale": 3}'
```

## Train the predictor

```bash
bash scripts/train.sh 16        # 16 worker processes
python scripts/evaluate.py --planner TD-D+F --predictor outputs/predictor_r4.pt
```

The script generates development scenes and runs five rounds of two steps. `scripts/collect_trials.py` executes twelve
candidate grasps on every state of a pile, each undone by restoring the simulator, with randomized friction and depth noise.
`scripts/train_predictor.py` trains on all trials so far, and the result guides the next round. A trial takes about half a
second on one core, the training about ten minutes on a GPU. The released weights, `data/models/predictor.pt`, come from
868,372 trials and 174,721 for validation.

## Material recognition and sorting

```bash
pip install -e ".[recognition]"
bash scripts/download_images.sh codd conveyor        # and lcdw (8 GB) for piles

python scripts/recognize.py --data pieces            # SigLIP 2, zero-shot
python scripts/recognize.py --data pieces --shots 20 # linear probe, 20 labeled crops per class
python scripts/recognize.py --data pieces --model Qwen/Qwen3.5-9B --generative

python scripts/sort.py --episodes outputs/TD-D+F.jsonl \
    --recognition outputs/recognition/pieces_*.json
```

`pieces` and `piles` have the six classes of the benchmark, as single pieces and in photographs of piles. `codd`, `lcdw` and
`conveyor` are the original datasets with their own classes. `sort.py` pairs every lift with a test crop of the same class
and reports recovery and purity, also for a recognizer that abstains when it is unsure.

| Six classes | Accuracy, pieces | Accuracy, piles | Recovery / purity, pieces | Recovery / purity, piles |
|---|---:|---:|---:|---:|
| SigLIP 2, zero-shot | 77.5% | 59.3% | 74 / 77% | 64 / 67% |
| SigLIP 2, 20 labeled crops per class | 92% | 74% | 88 / 92% | 71 / 74% |
| &nbsp;&nbsp; abstaining, 75% coverage | | | 66 / 99% | 57 / 84% |

## Learned grasp planners

VGN and Contact-GraspNet run from their own repositories with the released weights.

```bash
pip install -e ".[baselines]"
git clone -b corl2020 https://github.com/ethz-asl/vgn third_party/vgn
git clone https://github.com/elchun/contact_graspnet_pytorch third_party/contact_graspnet_pytorch

python scripts/evaluate.py --planner VGN+CF                  # or VGN, without the filter
python scripts/evaluate.py --planner CGN+CF --workers 2      # about 3 GB of GPU memory per worker
```

Unpack the data archive that the README of VGN links to in `third_party/vgn`. We used commit `d7af062` of VGN and `2d71da4`
of the PyTorch port of Contact-GraspNet.

## Hyperparameters

| | |
|---|---|
| **Episode** | two attempts per object, guarded approach with a threshold of 25 N, lift by 25 cm, then a sideways motion |
| **Gripper** | 80 mm stroke, 70 N, 18 mm pads (Franka Hand) |
| **Height map** | 3 mm cells |
| **TD-D** | 12 closing directions, centers every 12 mm, fingertips 45, 30, 20, 12 or 6 mm below the local top and at most 6 mm below the support surface, opening 10 mm wider than the ridge on each side, 40 proposed grasps at least 25 mm apart |
| **Memory (TD-D+M)** | radius 5 cm |
| **Candidates (TD-D+F)** | every ridge that fits, at every depth, at most 2,000 |
| **Predictor input** | two 32 x 32 crops of the height map in the gripper frame, 4 mm and 8 mm per cell, seven scalars and the friction factor |
| **Predictor** | three convolutional stages (24, 48 and 96 channels) and two fully connected layers (96 units), 62,811 parameters, three outcomes (success, slip, miss), averaged over four mirrored copies |
| **Reject option** | predicted success below 0.5 |
| **Friction belief** | nine factors from 0.2 to 1, half of the prior on the nominal one, likelihood mixed with 5% of a uniform distribution |
| **Calibration belief** | 2 mm grid up to 12 mm in the plane and 10 mm in height, yaw up to 2° in steps of 0.5°, prior standard deviations 5 mm, 4 mm and 1°, likelihood with a standard deviation of 1.5 mm and 15% uniform outliers |
| **Trials** | 12 per state of a pile, five rounds, friction scaled by 0.15 to 1.2, depth noise by up to 2 in half of the scenes |
| **Training** | 40 epochs, batch size 512, AdamW with learning rate 1e-3 (one-cycle schedule) and weight decay 1e-4, dropout 0.1, random mirroring, epoch with the lowest validation loss |
| **Recognition** | crops with a margin of 8%, four prompts per class, logistic regression with C = 10 on 20 crops per class, five draws, abstaining by the margin between the two most probable classes |

## Repository

```
debrisbench/
  materials.py  shapes.py  pile.py    debris of six classes, piles, scene files
  scene.py  env.py                    simulator, cameras, gripper, grasp execution, episodes
  planners/topdown.py                 TD-M
  planners/heightmap.py               TD-D, and TD-D+F with predictor.py
  planners/vgn.py  cgn.py             VGN and Contact-GraspNet
  calibration.py                      touch-based calibration
  oracle.py                           oracle and full-state planner
  recognition.py  sorting.py          recognition on photographs, injection of its errors
  benchmark.py                        scene sets, parallel evaluation, metrics
scripts/                              evaluation, oracle, scenes, training, recognition, sorting
examples/                             a minimal planner, planning on a real depth image
data/                                 test scenes and the trained predictor
```

## Citation

```bibtex
@misc{xu2026debrisbench,
  title         = {DebrisBench: Evaluating and Improving Robotic Grasping and Sorting of Construction and Demolition Waste},
  author        = {Xu, Jiuyi and Chen, Meida and Wang, Yuhai and Ye, Yang and Shi, Yangming},
  year          = {2026},
  eprint        = {2612.16100},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.16100}
}
```

Released under the MIT License. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) names the scene data that derive from the
work of others.
