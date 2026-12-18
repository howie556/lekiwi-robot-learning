# LeKiwi Robot Learning: ACT + Selective Residual RL for Cube Stacking

**Haowen Zheng** · NYU Tandon School of Engineering · ROB-GY 6003 extra-credit project (December 2026)

**Project page:** https://howie556.github.io/lekiwi-robot-learning/ ·
**Report (4-page IEEE format):** [`report/report.pdf`](report/report.pdf) ·
**Real-robot video:** [`docs/assets/real_stacking_v2_h264.mp4`](docs/assets/real_stacking_v2_h264.mp4) ·
**Code:** [lekiwi-act-residual-rl](https://github.com/howie556/lekiwi-act-residual-rl)

This repository covers two research directions on the same SO-101 / LeKiwi platform:

1. **Agent-Driven Robot Learning (collaborative):** a ROB-GY 6003 team project with S. Katti and Hongtian, in which I contributed to the AI-agent-driven robot learning component. The project page summarises it with the team's media, which is reproduced with the co-authors' permission. The original site is [here](https://sudamankatti.github.io/learning-on-the-robot/).
2. **ACT + Selective Residual RL (independent follow-up, the featured direction):** described below; code in [lekiwi-act-residual-rl](https://github.com/howie556/lekiwi-act-residual-rl).

Direction 2 is a two-cube stacking system for a low-cost SO-101 arm on a LeKiwi base, built with a Real-to-Sim-to-Real workflow:

- new real teleoperation data,
- a calibrated MuJoCo simulator,
- a goal-conditioned ACT policy,
- phase-gated IK skills with wrist-camera visual servoing,
- a **selective residual PPO** that corrects the IK target only during a short hover window.

## Results at a glance

Real-robot results and simulation results are reported separately. The 60.7% residual-C gain was measured in simulation.

| Setting | What was run | Result |
|---|---|---|
| **Real robot, Dec 16** | 16 logged autonomous development trials, ACT-GC + IK skills | 2 stacks (trials 14 and 15). |
| **Real robot, Dec 18** | 8 logged validation runs: ACT-GC + IK skills, a vision-verified base approach, and the IK-target residual PPO in the control loop | 4 stacks, including one with the residual PPO active during placement (y correction up to 2.6 mm, roll up to 1.7&deg;). Counts, not success rates. |
| **Simulation** | 150 held-out scenes, all arms on the same scenes | A: ACT only, 2.0%. B: ACT + IK skills, 39.3%. **C: B + selective residual PPO, 60.7%**. D: scripted expert (reference), 70.7%. |

- C vs B: +21.3 percentage points.
  - Paired by scene: 40 wins, 8 losses, 102 ties.
  - Exact McNemar test: p = 3.3e-6.
- C did not reach the 70% target, and it remains below the scripted expert.
- The residual PPO was trained in a one-step surrogate environment.
- Its wrist-offset input is synthesized from simulator state, with noise and occlusion fitted on real logs.

## Code

**All research code, training scripts, the simulator, the deployment interface and the reproduction
instructions are in [howie556/lekiwi-act-residual-rl](https://github.com/howie556/lekiwi-act-residual-rl).** Model weights are in its
[Releases](https://github.com/howie556/lekiwi-act-residual-rl/releases).

This repository holds the project website and the written material:

| Path | Contents |
|---|---|
| `docs/` | GitHub Pages site (two research directions, method, results, real-robot video, team-project media) |
| `report/` | 4-page IEEE-format report (PDF and HTML source), figures and the scripts that generate the figures and video |
| `results/` | Summary metrics of the held-out simulation test (`test_metrics.csv`) and development comparisons (`dev80.csv`) |

## Sources and attribution

- **ACT:** T. Z. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware," RSS 2023. The policy network uses the implementation in [Hugging Face LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0).
- **PPO:** [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT). The simulator is [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0).
- **Hardware:** SO-101 / SO-ARM100 arm by [TheRobotStudio](https://github.com/TheRobotStudio/SO-ARM100) and LeKiwi mobile base by [SIGRobotics-UIUC](https://github.com/SIGRobotics-UIUC/LeKiwi).
- **Prior team project:** this independent extra-credit project builds on experience from the earlier ROB-GY 6003 team project ["Learning on the Robot"](https://sudamankatti.github.io/learning-on-the-robot/). That project's repository is not modified or included here.
- **Earlier handoff:** this repository's first commit and the `handoff-2026-12-10` tag hold an earlier handoff package. They are kept unchanged.

Fiducial markers are ArUco (OpenCV).
