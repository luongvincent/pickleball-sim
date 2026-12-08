# pickleball-sim

A 2D pickleball simulator in NVIDIA Warp, fitted to tracked ball footage, used to train a PPO agent
to return serves. The question it answers: **does calibrating the sim's physics change what a
policy learns, and does that matter when the physics are different?**

![3D render: a policy trained on calibrated physics returns serves in; one trained on uncalibrated physics hits the net](results/pickleball_3d.gif)

*Two PPO policies return the same serves on the calibrated sim. Trained on calibrated physics: in.
Trained on uncalibrated physics: net. ([Results](#results), [full video](results/pickleball_3d.mp4))*

**Results in brief**
- **Calibration:** fitting drag and restitution with Warp autodiff cut trajectory error 93%
  (163 → 11.2 mm) on a synthetic tracked clip ([Phase 4](#phase-4-calibration)).
- **Transfer:** on the calibrated sim, all 5 calibrated-trained PPO seeds return 100% of serves;
  4 of 5 uncalibrated-trained seeds return 0% (Mann-Whitney p = 0.008, the minimum with 5 vs 5)
  ([Phase 5](#phase-5-learning-to-return-serves)).
- **Speed:** moving the RL env into one Warp kernel made env steps ~190× faster and cut PPO
  training from ~39 to 12 min per 1M steps ([Phase 6](#phase-6-batched-env-and-benchmarks)).

The sim is a 2D side view; the 3D video is a render of it, with the ball on the court's center line.

## Phases

| Phase | What | Code | Output |
|---|---|---|---|
| 1 | Batched 2D physics in Warp: quadratic drag, court bounce, net, paddle contact (one GPU thread per env) | `sim/physics.py`, `sim/demo.py` | `results/phase1_demo.gif` |
| 2 | Physics tests: analytic free fall, bounce height = e²·h, no tunnelling through the net at up to 100 m/s | `tests/test_physics.py` | |
| 3 | OpenCV ball tracking: HSV threshold → pixel → world (m) using a 1 m reference stick | `tracking/track.py` | `results/tracks/*.csv` |
| 4 | Calibrate drag Cd and restitution e against the tracks: Warp autodiff + Adam, checked against scipy least squares | `calibration/calibrate.py` | `results/calibration.json` |
| 5 | PPO (Stable-Baselines3) serve returns, trained on the calibrated vs uncalibrated sim | `rl/` | `results/rl.json` |
| 6 | Batched RL env (one Warp kernel per step) + CPU/GPU benchmarks + GPU step profile | `rl/batch_env.py`, `sim/benchmark.py`, `sim/profile_env.py` | `results/benchmarks.json`, `results/rl_batched.json`, `results/profile_env.json` |

All constants (court geometry, ball spec, reward weights, PPO settings, benchmark sizes) live in
`config.py`.

## Phase 1: physics

Batched 2D physics in Warp: quadratic drag, court bounce, net and paddle contact, one GPU thread
per env. Side-view demo:

![Phase 1 demo](results/phase1_demo.gif)

## Phase 4: calibration

The tracked clip is **synthetic**: `tracking/make_synthetic.py` renders a ball whose motion comes
from a separate "reality" model with effects the Warp sim does not have (backspin lift, a
restitution that drops with impact speed, bounce friction, perspective). So the fit cannot be
perfect, as with real footage. The clip is [`results/synthetic.mp4`](results/synthetic.mp4); the
tracker's output on it:

![tracked trajectory](results/tracks/synthetic.png)

| | Cd | e | trajectory RMSE |
|---|---|---|---|
| uncalibrated (textbook smooth sphere, round guess) | 0.47 | 0.75 | 163 mm |
| calibrated (Warp autodiff + Adam, 2000 iters, 84 s) | **0.678** | **0.650** | **11.2 mm** (−93%) |
| scipy `least_squares`, same loss (8 s) | 0.653 | 0.648 | 11.4 mm |

![calibration](results/calibration.png)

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

**Setup A: 6 single-env processes, 2048 steps each** (`results/rl.json`)

| trained on ↓ / evaluated on → | calibrated sim | uncalibrated sim |
|---|---|---|
| calibrated | **100.0%** (landing err 0.20 m) | 91.9% (6.7% long, 1.4% net) |
| uncalibrated | **81.2%** (18.8% net) | 100.0% (landing err 0.46 m) |

**Setup B: batched env, 96 envs × 128 steps, 5 training seeds per condition** (same 12,288-step
rollout, same PPO otherwise; `results/rl_batched.json`). Success % per seed (0–4):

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
[`results/pickleball_3d.mp4`](results/pickleball_3d.mp4).

### A reward bug the eval caught

The first reward paid the "cleared the net" bonus to any ball past the net, including balls landing
long. A ball 2 m out then scored ~1.45 against ~1.7–2.0 for one in court, close enough that one run
learned to hit every return long. It scored 0% even on its own sim, which would have read as
"calibration takes success from 0% to 100%" without the own-sim control. The fix pays the bonus
only for landing in. A test now checks that every in-court landing beats every out landing, and
the eval always reports every model on every sim. The runs with the old reward are kept as a record:
`results/rl_v1.json` and `results/models/ppo_*_v1.*`. They are the `_v1` entries in the training
section of `results/benchmarks.json`. Like the Phase 5 runs, they predate the `backend` field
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

![benchmarks](results/benchmarks.png)

| | N = 1 | 64 | 512 | 4096 |
|---|---|---|---|---|
| physics kernel, CPU (1 ms steps/s) | 24 k | 1.46 M | 8.7 M | 23.4 M |
| physics kernel, GPU | 21 k | 1.32 M | 10.5 M | **83.1 M** |
| RL env step, CPU (control steps/s) | 5.3 k | 250 k | 983 k | 2.00 M |
| RL env step, GPU | 1.2 k | 66 k | 398 k | 1.90 M |
| one-env reference (`rl/env.py`, CPU) | 1.3 k | | | |

GTX 1060 6 GB vs Ryzen 5 2600 (6 cores), Warp 1.19. Full numbers: `results/benchmarks.json`.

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
- Event timing adds overhead, so these wall times sit a little above `results/benchmarks.json`.
- Nsight Systems 2022.4 was tried first and recorded no kernels with this driver (13.0), so its
  output isn't used.

Last run: `results/profile_env.json`.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate        # Python 3.11
pip install -r requirements.txt
pytest                                                 # 24 tests, ~50 s
```

`requirements.txt` pins Warp's CUDA 12 build for Windows, because the default wheel needs a Turing+
GPU and this was built on a GTX 1060 (Pascal). See the comments in that file for other platforms.
torch is the CPU build: PPO's policy is a small MLP, and the training loop runs on the CPU.

## Reproduce

```bash
python -m sim.demo                                   # Phase 1 demo GIF
python -m tracking.make_synthetic                    # synthetic clip + ground truth
python -m tracking.track results/synthetic.mp4       # tracked positions
python -m calibration.calibrate                      # Cd, e -> results/calibration.json
python -m rl.train --params calibrated --seed 0      # batched backend, ~12 min on CPU;
python -m rl.train --params uncalibrated --seed 0    # repeat for seeds 1-4 (config.RL_SEEDS)
python -m rl.evaluate                                # all seeds -> results/rl_batched.json
python -m rl.train --params calibrated --backend subproc     # Phase 5 setup A, ~40 min
python -m rl.evaluate --backend subproc                      # -> results/rl.json
python -m sim.benchmark                              # -> results/benchmarks.json / .png
python -m sim.profile_env                            # GPU step profile -> results/profile_env.json
python -m rl.render3d                                # 3D video -> results/pickleball_3d.mp4 / .gif
```

## Limits

- **2D side view.** No spin on the ball, no sideways motion, square-ended net segment.
- **Calibrated against a synthetic clip, not real footage.** The RL comparison measures what a
  drag/restitution mismatch costs a policy, not transfer to a real court.
- **5 training seeds per condition (setup B), 1 in setup A.** The other-sim results are bimodal,
  so the share of runs that cope with the other physics (1 of 5 here) is only roughly known.
