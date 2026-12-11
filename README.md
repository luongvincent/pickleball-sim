# pickleball-sim

A 2D pickleball simulator in NVIDIA Warp, fitted to tracked ball footage, used to train a PPO agent
to return serves. The question it answers: **does calibrating the sim's physics change what a
policy learns, and does that matter when the physics are different?**

![3D render: a policy trained on calibrated physics returns serves in; one trained on uncalibrated physics hits the net](results/videos/pickleball_3d.gif)

*Two PPO policies return the same serves on the calibrated sim. Trained on calibrated physics: in.
Trained on uncalibrated physics: net. ([Results](#results), [full video](results/videos/pickleball_3d.mp4))*

**Results in brief**
- **Calibration:** fitting drag and restitution with Warp autodiff cut trajectory error 93%
  (163 → 11.2 mm) on a synthetic tracked clip ([Phase 4](#phase-4-calibration)).
- **Transfer:** on the calibrated sim, all 5 calibrated-trained PPO seeds return 100% of serves;
  4 of 5 uncalibrated-trained seeds return 0% (Mann-Whitney p = 0.008, the minimum with 5 vs 5)
  ([Phase 5](#phase-5-learning-to-return-serves)).
- **Speed:** moving the RL env into one Warp kernel made env steps ~190× faster and cut PPO
  training from ~39 to 12 min per 1M steps ([Phase 6](#phase-6-batched-env-and-benchmarks)).
- **Imitation + fine-tuning:** a clone of the PPO expert matches it in closed loop (100%) from
  as few as 3 demo episodes. PPO fine-tuned from the clone starts at 100%, where PPO from scratch
  needs 295k–541k steps to reach 99% (5 seeds each, p = 0.008)
  ([Phase 7](#phase-7-imitation-learning-then-rl-fine-tuning)).

The sim is a 2D side view; the 3D video is a render of it, with the ball on the court's center line.

## Phases

| Phase | What | Code | Output |
|---|---|---|---|
| 1 | Batched 2D physics in Warp: quadratic drag, court bounce, net, paddle contact (one GPU thread per env) | `sim/physics.py`, `sim/demo.py` | `results/phase1_physics/demo.gif` |
| 2 | Physics tests: analytic free fall, bounce height = e²·h, no tunnelling through the net at up to 100 m/s | `tests/test_physics.py` | |
| 3 | OpenCV ball tracking: HSV threshold → pixel → world (m) using a 1 m reference stick | `tracking/track.py` | `results/phase3_tracking/tracks/*.csv` |
| 4 | Calibrate drag Cd and restitution e against the tracks: Warp autodiff + Adam, checked against scipy least squares | `calibration/calibrate.py` | `results/phase4_calibration/calibration.json` |
| 5 | PPO (Stable-Baselines3) serve returns, trained on the calibrated vs uncalibrated sim | `rl/` | `results/phase5_rl/rl.json` |
| 6 | Batched RL env (one Warp kernel per step) + CPU/GPU benchmarks + GPU step profile | `rl/batch_env.py`, `sim/benchmark.py`, `sim/profile_env.py` | `results/phase6_batched/benchmarks.json`, `results/phase6_batched/rl_batched.json`, `results/phase6_batched/profile_env.json` |
| 7 | Behavioral cloning from the PPO expert (open-loop vs closed-loop eval), then PPO fine-tuning vs scratch | `rl/imitate.py` | `results/phase7_imitation/bc.json`, `results/phase7_imitation/bc_finetune.json` |

All constants (court geometry, ball spec, reward weights, PPO settings, benchmark sizes) live in
`config.py`.

## Phase 1: physics

Batched 2D physics in Warp: quadratic drag, court bounce, net and paddle contact, one GPU thread
per env. Side-view demo:

![Phase 1 demo](results/phase1_physics/demo.gif)

## Phase 4: calibration

The tracked clip is **synthetic**: `tracking/make_synthetic.py` renders a ball whose motion comes
from a separate "reality" model with effects the Warp sim does not have (backspin lift, a
restitution that drops with impact speed, bounce friction, perspective). So the fit cannot be
perfect, as with real footage. The clip is [`results/phase3_tracking/synthetic.mp4`](results/phase3_tracking/synthetic.mp4); the
tracker's output on it:

![tracked trajectory](results/phase3_tracking/tracks/synthetic.png)

| | Cd | e | trajectory RMSE |
|---|---|---|---|
| uncalibrated (textbook smooth sphere, round guess) | 0.47 | 0.75 | 163 mm |
| calibrated (Warp autodiff + Adam, 2000 iters, 84 s) | **0.678** | **0.650** | **11.2 mm** (−93%) |
| scipy `least_squares`, same loss (8 s) | 0.653 | 0.648 | 11.4 mm |

![calibration](results/phase4_calibration/calibration.png)

Left: the uncalibrated sim (dashed) bounces too high; the calibrated sim (orange) sits on the
tracked points. Right: trajectory error over the Adam iterations.

The fitted Cd (0.68) is well above the reality model's 0.40. Cd and e absorb the effects the sim
lacks: lift, bounce friction (reality keeps 90% of the horizontal speed at each bounce, the sim
100%) and an e that changes with impact speed. These push the fit in different directions, and
which one dominates wasn't isolated. So 0.678 / 0.650 are the best fit *for this sim*, not the
physical values.

## Phase 5: learning to return serves

**Task.** The opponent serves from their baseline (14.5–16 m/s, 14–20°; every serve lands past the
kitchen under both parameter sets). The agent controls the paddle's velocity and spin (3 actions in
[−1, 1]) from a 9-number observation: ball and paddle state plus a has-bounced flag. It must let
the serve bounce once (two-bounce rule), then hit it.

**Episode outcomes:** `in` (lands in the opponent's half: success), `long`, `net`, `volley` (hit
before the bounce), `miss`, `timeout`.

**Reward.**
- Before contact: −3e-4 × paddle-to-ball distance per step.
- On a legal hit: +1, plus +1 if the ball lands in court, minus 0.1 per metre from the opponent's
  court centre.
- Failures (miss, volley, timeout): −1.
- `tests/test_rl.py` checks the order: every in-court landing beats every long or net landing,
  which beats every failure.

**Bounce and hit detection runs every 1 ms**, not every 10 ms control step. The paddle meets the
ball near the bottom of its bounce, so a bounce and a hit often fall in the same 10 ms.

### Results

Each model was evaluated on 1,000 seeded serves (the same serves for every cell), with a
deterministic policy. Success = % of returns landing in the opponent's half.

**Setup A: 6 single-env processes, 2048 steps each** (`results/phase5_rl/rl.json`)

| trained on ↓ / evaluated on → | calibrated sim | uncalibrated sim |
|---|---|---|
| calibrated | **100.0%** (landing err 0.20 m) | 91.9% (6.7% long, 1.4% net) |
| uncalibrated | **81.2%** (18.8% net) | 100.0% (landing err 0.46 m) |

**Setup B: batched env, 96 envs × 128 steps, 5 training seeds per condition** (same 12,288-step
rollout, same PPO otherwise; `results/phase6_batched/rl_batched.json`). Success % per seed (0–4):

| trained on ↓ / evaluated on → | calibrated sim | uncalibrated sim |
|---|---|---|
| calibrated | **100, 100, 100, 100, 100** | 37.2, 87.3, 21.8, 1.2, 0.0 |
| uncalibrated | **0, 0, 93.7, 0, 0** (failures: 100% net) | 100, 100, 100, 100, 100 |

On the calibrated sim, every calibrated-trained seed beats every uncalibrated-trained seed: mean
gap 81.3 points, Mann-Whitney U = 25, two-sided exact p = 0.008. That p is the smallest possible
with 5 vs 5, so more seeds would be needed to show a stronger effect.

What the seeds show:
- **Every policy masters the sim it trained on:** all 10 runs score 100%.
- **On the other sim, success is close to a coin flip, and the runs split into two groups.** A
  policy either happens to cope with the other physics or mostly fails (per-seed values range from
  0 to 94%). A mean ± t-interval would mislead here, because "18.7 ± 52%" runs past 0–100%. That's
  why the comparison uses a rank test and lists the per-seed values.
- **The failures go the way the physics predicts.** The uncalibrated sim has less drag and a
  livelier bounce. Its policies hit short (into the net) when the calibrated-sim ball slows down
  faster. The calibrated policies, facing a livelier ball, mostly hit too early (volley) or miss.
- **Setup A's single 81.2% now looks like the lucky case:** compare seed 2's 93.7% in setup B.
  It's probably not an effect of rollout shape, though 5 seeds can't rule that out.

So the useful claim isn't "calibration buys X points of robustness". It's that **a policy trained
on mis-calibrated physics usually fails on the calibrated physics, and whether it copes is luck of
the run.** Matching the physics is what makes the result reliable. Domain randomization is the
natural next comparison.

The 3D render at the top shows this: the seed-0 policies from setup B return the same three
serves on the calibrated sim. The calibrated-trained policy lands all three in; the
uncalibrated-trained one puts all three into the net. The sim is 2D, so the 3D view keeps the ball
and paddle on the court's center line. Full-resolution video:
[`results/videos/pickleball_3d.mp4`](results/videos/pickleball_3d.mp4).

### A reward bug the eval caught

The first reward paid the "cleared the net" bonus to any ball past the net, including balls landing
long. A ball 2 m out then scored ~1.45 against ~1.7–2.0 for one in court, close enough that one run
learned to hit every return long. It scored 0% even on its own sim, which would have read as
"calibration takes success from 0% to 100%" without the own-sim control. The fix pays the bonus
only for landing in. A test now checks that every in-court landing beats every out landing, and
the eval always reports every model on every sim. The runs with the old reward are kept as a record:
`results/phase5_rl/rl_v1.json` and `results/models/ppo_*_v1.*`. They are the `_v1` entries in the training
section of `results/phase6_batched/benchmarks.json`. Like the Phase 5 runs, they predate the `backend` field
and used the subproc setup.

## Phase 6: batched env and benchmarks

`rl/env.py` is the readable one-env reference. It reads ball state back to the host after every
1 ms physics step: 10 launches plus ~30 small copies per control step, **~1,400 steps/s**.
`rl/batch_env.py` runs the same rules for N envs inside one Warp kernel: the physics substeps, the
bounce and hit checks, and the flight to the landing point after a hit. Rewards and resets stay on
the host and reuse `env.py`'s functions, so there is one definition of the reward.

The two are checked against each other. `tests/test_rl.py` drives both with the same serves and
actions through auto-resets, on CPU and GPU, and asserts identical outcomes and matching rewards,
landing points and observations. Re-evaluating the Phase 5 models with the batched evaluator
reproduced every outcome percentage exactly, in 7 s against >10 min before.

The physics step itself is one shared `wp.func` used by the RL kernel and by the calibration
kernel. After the refactor, the calibration trajectory and gradients were bit-identical on CPU and
GPU.

![benchmarks](results/phase6_batched/benchmarks.png)

| | N = 1 | 64 | 512 | 4096 |
|---|---|---|---|---|
| physics kernel, CPU (1 ms steps/s) | 24 k | 1.46 M | 8.7 M | 23.4 M |
| physics kernel, GPU | 21 k | 1.32 M | 10.5 M | **83.1 M** |
| RL env step, CPU (control steps/s) | 5.3 k | 250 k | 983 k | 2.00 M |
| RL env step, GPU | 1.2 k | 66 k | 398 k | 1.90 M |
| one-env reference (`rl/env.py`, CPU) | 1.3 k | | | |

GTX 1060 6 GB vs Ryzen 5 2600 (6 cores), Warp 1.19. Full numbers: `results/phase6_batched/benchmarks.json`.

- **GPU wins on raw physics at large N** (3.6× the CPU at N=4096). Below N≈512 the two tie,
  because launch overhead dominates.
- **For the RL env, the CPU wins below N=4096; at 4096 they roughly tie.** This run measured
  2.00 M (CPU) vs 1.90 M (GPU); an earlier run had them within 1%, and an informal one had the GPU
  slightly ahead. Each step copies observations back to the host
  for the policy, and that GPU→host sync costs more than the kernel. So training uses the CPU
  backend with N=96.
- **End to end, PPO training dropped from ~39 to 12 minutes per 1M steps** (both setups ran two
  trainings in parallel on the same machine). The env step is ~190× faster than the reference already at N=64 (250 k vs 1.3 k/s), so PPO's own
  gradient updates are the bottleneck (SB3 defaults: 1,920 minibatches of 64 per rollout).
  A larger `batch_size` is the next lever; it was left at the default to keep the comparison with
  Phase 5 fair.

### Profile: where a GPU env step spends its time

`sim/profile_env.py` times every kernel and host↔device copy in 200 GPU env steps with Warp's CUDA
activity timing (`wp.timing_begin`, CUDA events). "Host" is wall time minus kernel and copy time:
Python, the numpy reward code, launch calls and waiting on syncs. Two runs, ranges below:

| N | ms per step | kernel | copies (per step) | host | copies ÷ kernel |
|---|---|---|---|---|---|
| 64 | 1.16–1.30 | 3% | 23–26% (10) | 72–74% | 7.7–9.5× |
| 512 | 1.46–1.50 | 8% | 27% (12) | 65% | 3.5–3.6× |
| 4096 | 2.11–2.23 | 9% | 32% (12) | 60% | 3.4–3.7× |

- **The kernel is never the bottleneck** (3–9% of the step). The copies cost 3–10× the kernel,
  which confirms the sync claim above, but **host-side Python is the biggest cost** (60–74%).
- The next lever on the GPU path is moving the reward and done logic into the kernel, so each step
  needs fewer than the current 10–12 copies.
- Event timing adds overhead, so these wall times sit a little above `results/phase6_batched/benchmarks.json`.
- Nsight Systems 2022.4 was tried first and recorded no kernels with this driver (13.0), so its
  output isn't used.

Last run: `results/phase6_batched/profile_env.json`.

## Phase 7: imitation learning, then RL fine-tuning

The recipe: clone an expert from demonstrations (behavioral cloning, BC), check the clone open-loop
and closed-loop, then fine-tune it with PPO and compare against PPO from scratch. Here the
"expert" is our own calibrated-sim PPO policy (training seed 0), not human play, and everything
runs on the calibrated sim.

**Method** (`rl/imitate.py`, settings in `config.py`)
- **Demos:** the expert's deterministic actions on 1,200 seeded serves, one episode each (every
  return landed in). The first 1,000 episodes are the training pool and the last 200 are held
  out, split by episode, since neighbouring steps are near-duplicates. A second set of 1,000
  episodes uses only *narrow* serves: the slowest third of serve speeds and the lowest third of
  angles.
- **Clone:** a fresh SB3 `PPO("MlpPolicy")`. The action mean is fit by MSE on the expert's
  actions, and the value head by MSE on the demos' discounted returns, with 5,000 Adam steps for
  every dataset size.
- **Exploration noise:** MSE leaves `log_std` untouched, and PPO's fresh std of 1 would bury the
  clone in exploration noise during fine-tuning. So every clone gets `log_std` = −1 (the experts
  end between −0.7 and −1.6).
- **Datasets:** sizes were fixed before any run: the first 3, 10, 30, 100 and 1,000 pool
  episodes, plus the narrow set, with 3 clone seeds each.
- **Open-loop:** action MSE against the expert on the 200 held-out episodes (21,477 states).
  Actions lie in [−1, 1]. Predicting the mean action scores 0.193.
- **On clone states:** run the clone, then ask the expert what it would have done in the states
  the clone actually visits. This measures compounding error directly. If small mistakes led the
  clone into unfamiliar states, this error would grow well past the open-loop error.
- **Closed-loop:** success % on the same 1,000 eval serves as Phase 5.

**BC results** (`results/phase7_imitation/bc.json`)

| demos | open-loop MSE | MSE on clone states | closed-loop success | landing err (m) |
|---|---|---|---|---|
| 3 episodes (334 steps) | 2.3–3.4e-5 | 3.4–4.7e-5 | 100, 100, 100 | 0.53–0.61 |
| 10–1,000 episodes | 1.2–2.2e-5 | 1.3–2.7e-5 | 100 for all 12 clones | 0.53–0.67 |
| 1,000 narrow-serve episodes | 1.2–1.4e-4 | 1.4e-4 | 100, 99.0, 99.8 | 0.95–1.07 |
| expert (seed 0) | | | 100 | 0.65 |

- **Cloning didn't break.** All 15 clones trained on the full serve range return 100% of serves,
  even with 3 demo episodes, and land as accurately as the expert. We expected low open-loop
  error but worse closed-loop. That didn't happen at any dataset size we tried.
- **Compounding error is measurable but tiny.** With 3 demo episodes, the error on the clone's
  own states is 1.4–1.5× its open-loop error. With 1,000 episodes it's 1.03–1.12×. Both are
  about 4 orders of magnitude below the mean-action baseline.
- **Narrow demos hurt more than few demos.** Training only on slow, low serves gives 10× the
  open-loop error on the full serve range, a few returns into the net (99.0% and 99.8% for two
  of the three seeds), and 0.3–0.4 m worse landing. That's coverage (the train and test serves
  differ), not compounding.
- **Why it's easy:** the sim is deterministic, an episode is about 100 control steps, the expert
  is a smooth MLP, and one episode already sweeps a wide range of ball states. A harder test
  would need stochastic physics or a noisier, multi-modal expert, such as human demos.

**Fine-tuning vs scratch** (`results/phase7_imitation/bc_finetune.json`; curves in `results/models/ppo_ft_*.json`)

Both arms ran 1M PPO steps on seeds 0–4, with the same settings as Phase 6. Each was evaluated
on the 1,000 eval serves every 49,152 steps (4 rollouts). The fine-tuned runs all start from the
1,000-episode clone (BC seed 0), chosen before the BC results came in.

| | steps to ≥ 99% | lowest success after first reaching 99% | final success | final landing err (m) |
|---|---|---|---|---|
| BC + PPO | 0, 0, 0, 0, 0 | 100, 96.2, 99.8, 100, 78.9 | 100 × 5 | 0.20, 0.27, 0.26, 0.24, 0.65 (start 0.53) |
| PPO from scratch | 344k, 393k, 541k, 295k, 442k | 40.7, 100, 0.0, 0.0, 100 | 100 × 5 | 0.55, 0.31, 1.16, 0.17, 0.56 |

- **BC skips the 295k–541k steps scratch PPO needs** to reach expert level (Mann-Whitney U = 0,
  p = 0.008, the minimum with 5 vs 5). On training wall time, that's 3.3–6.3 min per scratch run,
  measured with 3 runs in parallel. This doesn't count the 1M-step (~12 min) PPO run that made
  the expert in the first place. The saving only holds when an expert or demos already exist.
- **Fine-tuning kept the cloned behaviour.** No BC run collapsed. The worst dip was seed 4's
  78.9% at one eval, and all 5 recovered to 100%. With SB3's default learning rate, no lower-rate
  retry was needed.
- **Scratch runs are less stable after reaching 99%.** Three of five fell back afterwards, two
  of them to 0% at a later eval. They all ended at 100%, but a run stopped at an unlucky moment
  would not have.
- **Fine-tuning improved accuracy.** Landing error went from 0.53 m (clone) to 0.20–0.27 m in 4
  of 5 seeds. Seed 4 ended at 0.65 m, the same level as the expert, which isn't a clear
  improvement.
- **Confound:** the clone starts with std e^−1 ≈ 0.37 and scratch with PPO's default of 1. Some
  of the stability gap may come from the exploration noise rather than the cloned weights. This
  wasn't separated.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate        # Python 3.11
pip install -r requirements.txt
pytest                                                 # 26 tests, ~60 s
```

`requirements.txt` pins Warp's CUDA 12 build for Windows, because the default wheel needs a Turing+
GPU and this was built on a GTX 1060 (Pascal). See the comments in that file for other platforms.
torch is the CPU build: PPO's policy is a small MLP, and the training loop runs on the CPU.

## Reproduce

```bash
python -m sim.demo                                   # Phase 1 demo GIF
python -m tracking.make_synthetic                    # synthetic clip + ground truth
python -m tracking.track results/phase3_tracking/synthetic.mp4       # tracked positions
python -m calibration.calibrate                      # Cd, e -> results/phase4_calibration/calibration.json
python -m rl.train --params calibrated --seed 0      # batched backend, ~12 min on CPU;
python -m rl.train --params uncalibrated --seed 0    # repeat for seeds 1-4 (config.RL_SEEDS)
python -m rl.evaluate                                # all seeds -> results/phase6_batched/rl_batched.json
python -m rl.train --params calibrated --backend subproc     # Phase 5 setup A, ~40 min
python -m rl.evaluate --backend subproc                      # -> results/phase5_rl/rl.json
python -m sim.benchmark                              # -> results/phase6_batched/benchmarks.json / .png
python -m sim.profile_env                            # GPU step profile -> results/phase6_batched/profile_env.json
python -m rl.render3d                                # 3D video -> results/videos/pickleball_3d.mp4 / .gif
python -m rl.imitate bc                              # demos + 18 clones -> results/phase7_imitation/bc.json, ~5 min
python -m rl.imitate finetune --init bc --seed 0     # ~12 min each; also --init scratch, seeds 0-4
python -m rl.imitate summary                         # -> results/phase7_imitation/bc_finetune.json
```

## Limits

- **2D side view.** No spin on the ball, no sideways motion, square-ended net segment.
- **Calibrated against a synthetic clip, not real footage.** The RL comparison measures what a
  drag/restitution mismatch costs a policy, not transfer to a real court.
- **5 training seeds per condition (setup B), 1 in setup A.** The other-sim results are bimodal,
  so the share of runs that cope with the other physics (1 of 5 here) is only roughly known.
- **Phase 7's demos come from our own PPO policy on a deterministic sim.** That's an easy setting
  for cloning: no compounding error showed up beyond a 1.0–1.5× rise in action error. The
  fine-tuning speedup excludes the cost of training the expert.
