# LeKiwi Robot Learning: ACT + Selective Residual RL for Cube Stacking

**Haowen Zheng** · NYU Tandon School of Engineering · ROB-GY 6003 extra-credit project (December 2026)

**Project page:** https://howie556.github.io/lekiwi-robot-learning/ ·
**Report (4-page IEEE format):** [`report/report.pdf`](report/report.pdf) ·
**Real-robot video:** [`docs/assets/real_stacking_h264.mp4`](docs/assets/real_stacking_h264.mp4)

This repository covers two research directions on the same SO-101 / LeKiwi platform:

1. **Agent-Driven Robot Learning (collaborative):** a ROB-GY 6003 team project with S. Katti and Hongtian, in which I contributed to the AI-agent-driven robot learning component. The project page includes a summary, and the original site is [here](https://sudamankatti.github.io/learning-on-the-robot/).
2. **ACT + Selective Residual RL (independent follow-up, the focus of this repository):** described below.

Direction 2 is a two-cube stacking system for a low-cost SO-101 arm on a LeKiwi base, built with a Real-to-Sim-to-Real workflow:

- new real teleoperation data,
- a calibrated MuJoCo simulator,
- a goal-conditioned ACT policy,
- phase-gated IK skills with wrist-camera visual servoing,
- a **selective residual PPO** that corrects the IK target only during a short hover window.

## Results at a glance

Real-robot results and simulation results are reported separately. The residual-PPO gain was measured **only in simulation**.

| Setting | What was run | Result |
|---|---|---|
| **Real robot** | 16 logged autonomous trials on Dec 16, 2026, using ACT-GC and IK skills (no RL residual) | 2 stacks (trials 14 and 15). Both left the top cube visibly rotated, and in both the retreat stalled. This is not a success rate. |
| **Simulation** | 150 held-out scenes, all arms on the same scenes | A: ACT only, 2.0%. B: ACT + IK skills, 39.3%. **C: B + selective residual PPO, 60.7%**. D: scripted expert (reference), 70.7%. |

- C vs B: +21.3 percentage points.
  - Paired by scene: 40 wins, 8 losses, 102 ties.
  - Exact McNemar test: p = 3.3e-6.
- C did not reach the 70% target, and it remains below the scripted expert.
- The residual PPO was trained in a one-step surrogate environment.
- Its wrist-offset input is synthesized from simulator state, with noise and occlusion fitted on real logs.

## Repository layout

| Path | Contents |
|---|---|
| `stage08/` | Main source code. `stack_env.py` is the calibrated MuJoCo stacking environment, with FK/IK. `policies.py` holds ACT-GC, the gated IK skills, the wrist servo, regrasp and the scripted experts. `residual.py` is the selective residual wrapper. `train.py` and `train_act_selective.py` are training scripts. `evaluate.py` is the paired evaluator. `deploy_adapter.py` is the real-robot adapter. |
| `evaluation/` | Frozen evaluation harness: paired four-arm runs, success judge, surrogate PPO, stress tests. `protocol.json` holds the selection protocol fixed before testing. |
| `configs/` | ACT-GC training config and pinned package versions. |
| `results/` | Held-out test metrics (`test_metrics.csv`) and development-set comparisons (`dev80.csv`). |
| `weights/` | Final residual PPO policy (`residual_ppo_C.zip`, 57 KB) and the SHA-256 checksums of all final weights. |
| `report/` | Report PDF and HTML source, figures, and the scripts that generate figures and video. |
| `docs/` | GitHub Pages project site. |

## Reproduction

Pinned versions are in `configs/versions.txt`: Python 3.12, torch 2.7.1, lerobot 0.6.1, mujoco 3.15, stable-baselines3 2.7.1. Evaluation runs offline on the CPU. The conditions are:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:STAGE08_ADAPT = "pose,gripper,visual,camera,servo,jaw,recorder,estimator"
$env:STAGE08_LEFT_SOURCE = "1"; $env:STAGE08_ACT_QUERY = "50"
$env:STAGE08_SPEED_SCALE = "0.5"; $env:STAGE08_ACT_LATENCY_STEPS = "13"
python -m stage08.evaluate --split dev --base "act_assist:<path>/act_gc_r1@4000" --policies base zero weights/residual_ppo_C.zip --residual-mode cart --query-every 50 --out outputs/dev
```

**Not included in this repository:**

| Item | Why it is not here |
|---|---|
| Raw real-robot recordings | Images and encoder logs, too large to publish. |
| ACT-GC weights | 206 MB, over GitHub's 100 MB file limit. Its SHA-256 is in `weights/SHA256SUMS.txt`. |
| LeKiwi / SO-101 MuJoCo scene builder | Comes from the ROB-GY 6003 course materials, so it is not redistributed here. |

The scripts therefore document the method, and the full pipeline is not runnable from a fresh clone. Several scripts still contain the original local paths (`D:/RL-Practice/...`).

## Sources and attribution

- **ACT:** T. Z. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware," RSS 2023. The policy network uses the implementation in [Hugging Face LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0).
- **PPO:** [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT). The simulator is [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0).
- **Hardware:** SO-101 / SO-ARM100 arm by [TheRobotStudio](https://github.com/TheRobotStudio/SO-ARM100) and LeKiwi mobile base by [SIGRobotics-UIUC](https://github.com/SIGRobotics-UIUC/LeKiwi).
- **Prior team project:** this independent extra-credit project builds on experience from the earlier ROB-GY 6003 team project ["Learning on the Robot"](https://sudamankatti.github.io/learning-on-the-robot/). That project's repository is not modified or included here.
- **Earlier handoff:** this repository's first commit and the `handoff-2026-12-10` tag hold an earlier handoff package. They are kept unchanged.

Fiducial markers are ArUco (OpenCV).
