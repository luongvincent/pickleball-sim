"""All physical constants, court geometry, and initial guesses in one place. SI units (m, s, kg).

Frame: 2D side view. x runs along the court (0 = opponent's baseline, COURT_LENGTH = agent's
baseline), y is height above the court surface.
"""
import math

FT = 0.3048
INCH = 0.0254

# --- World ---
GRAVITY = 9.81            # m/s^2
AIR_DENSITY = 1.204       # kg/m^3, sea level at 20 C

# --- Court (USA Pickleball rulebook) ---
COURT_LENGTH = 44 * FT    # 13.41 m baseline to baseline
NET_X = COURT_LENGTH / 2  # net at mid-court
NET_HEIGHT = 34 * INCH    # 0.864 m at center (36 in at the posts; side view uses center)
KITCHEN = 7 * FT          # non-volley zone depth on each side of the net

# --- Ball ---
BALL_MASS = 0.0245        # kg (spec: 22.1-26.5 g)
BALL_RADIUS = 0.074 / 2   # m (spec diameter: 2.87-2.97 in)
BALL_AREA = math.pi * BALL_RADIUS**2

# --- Parameters we calibrate in Phase 4 (these are the uncalibrated starting guesses) ---
# Drag: smooth-sphere textbook value. A holed pickleball is different; calibration finds out how.
DRAG_CD_INIT = 0.47
# Restitution: USA Pickleball drop test is 78 in onto granite -> 30-34 in bounce,
# so e = sqrt(h_bounce / h_drop) ~ 0.62-0.66. Start from a round guess instead.
RESTITUTION_INIT = 0.75

# --- Other contacts (not calibrated) ---
NET_RESTITUTION = 0.1     # the net is soft and absorbs most of the impact
PADDLE_RESTITUTION = 0.8  # paddle face, relative to the paddle's own velocity

# --- Paddle (flat segment, controlled by velocity commands) ---
PADDLE_HALF_LENGTH = 0.20      # m; a real face is ~16 in long incl. handle, hitting area ~0.4 m
PADDLE_MAX_SPEED = 8.0         # m/s per axis
PADDLE_MAX_OMEGA = 10.0        # rad/s
PADDLE_X_MIN = NET_X + KITCHEN # stay out of the kitchen (and on the agent's side)
PADDLE_X_MAX = COURT_LENGTH + 2.0
PADDLE_Y_MIN = 0.10
PADDLE_Y_MAX = 2.50
PADDLE_START = (COURT_LENGTH - 1.0, 0.8)
PADDLE_START_ANGLE = math.pi   # angle of the face normal; pi = facing the net (-x)

# --- Time stepping ---
DT = 0.001          # physics step (s). 1 ms keeps a 20 m/s ball moving < radius per step.
SUBSTEPS = 10       # physics steps per control step -> 100 Hz control

# --- Serve distribution (opponent serves from their baseline toward the agent) ---
SERVE_X = 0.3
SERVE_Y = 0.9
# Chosen by a speed x angle sweep so every serve clears the net and lands past the kitchen line
# with BOTH the calibrated and the initial params (drag is strong: terminal velocity ~12-14 m/s).
# With calibrated Cd 0.678 the shortest serve (14.5 m/s, 14 deg) lands at x = 9.06 m, 22 cm past
# the kitchen line; the old 14.0 m/s floor put ~0.4% of serves in the kitchen.
SERVE_SPEED = (14.5, 16.0)     # m/s, uniform
SERVE_ANGLE_DEG = (14.0, 20.0) # launch angle above horizontal, uniform

# --- Tracking (Phase 3) ---
# OpenCV HSV ranges: H is 0-179 (degrees / 2), S and V are 0-255. Pickleball yellow sits around
# H = 25-40. Widen S/V lows for dim gyms; tune hue if the ball reads greener or more orange.
TRACK_HSV_LOW = (20, 80, 80)
TRACK_HSV_HIGH = (45, 255, 255)
TRACK_MIN_AREA_PX = 15         # ignore yellow blobs smaller than this (noise, specks)

# --- Synthetic test video ---
# The ball's motion comes from a separate "reality" model with effects our Warp sim does NOT
# have, so calibration can't fit it perfectly (like real footage). See tracking/make_synthetic.py.
SYNTH_FPS = 240                # typical phone slow-mo
SYNTH_SIZE = (1280, 720)       # width, height in pixels
SYNTH_PX_PER_M = 300.0
SYNTH_ORIGIN_PX = (60, 660)    # pixel location of world (0, 0); a 1 m stick is drawn from here
SYNTH_TRUE_CD = 0.40           # drag coefficient of the "reality" model
SYNTH_E0 = 0.70                # restitution at zero impact speed ...
SYNTH_E_SLOPE = 0.012          # ... minus this per m/s of impact speed (harder hits bounce less)
SYNTH_LIFT_CL = 0.08           # backspin Magnus lift coefficient (lift = CL * 0.5 rho A v^2)
SYNTH_BOUNCE_VX_KEEP = 0.90    # bounce friction: fraction of horizontal speed kept
SYNTH_PERSPECTIVE = 1.02       # ball flies ~10 cm nearer the camera than the stick (camera ~5 m away)
SYNTH_X0 = (0.3, 1.5)          # ball start position (m)
SYNTH_V0 = (2.5, 2.0)          # ball start velocity (m/s): a lob that bounces twice in view
SYNTH_DURATION = 1.6           # seconds

# --- Calibration (Phase 4) ---
# Adam iterations. Many are needed: Cd, start position and start speed all shift the trajectory
# in similar ways, making a long narrow valley that gradient steps zig-zag along
# (300 iterations stalled at Cd 0.53 on the synthetic clip; 2000 reach the truth).
CALIB_ITERS = 2000
CALIB_LR = (0.02, 0.0005)      # learning rate, decayed exponentially from first to second value
CALIB_INIT_SAMPLES = 12        # samples used to estimate each track's start position/velocity
# Phase 4 result (Warp + Adam on the synthetic clip), copied from results/phase4_calibration/calibration.json.
DRAG_CD_CALIB = 0.6775862339989698
RESTITUTION_CALIB = 0.6502935072555154

# --- RL (Phase 5): return the serve with PPO ---
# Episode: a serve comes over; the agent moves the paddle. It must let the ball bounce once
# (two-bounce rule), then hit it. After a legal hit the ball is flown out (zero paddle command)
# to its first court bounce, and the episode ends with the terminal reward below.
RL_EPISODE_TIME = 3.0          # s before contact; serve bounce ~0.8 s, ball reaches paddle ~1.2 s
RL_FLIGHT_TIME = 4.0           # s max flight after the hit (a high lob takes ~2.5 s)
RL_BOUNCE_MARGIN = 0.05        # m above contact height in which a vy -/+ flip counts as a court bounce
# Reward order must be: in-court return > hit that fails (net/long) > miss/volley/timeout.
RL_R_DIST = 3e-4               # per control step, times paddle-to-ball distance (m), before contact.
                               # Worst case 13 m x 300 steps ~ -1.2; typical ~ -0.2.
RL_R_HIT = 1.0                 # any legal hit
RL_R_NET_CLEAR = 1.0           # the return clears the net AND lands in: 0 <= x < NET_X (not long)
RL_R_LAND = 0.1                # per m from landing x to the opponent's court center (NET_X / 2) ...
RL_LAND_ERR_CAP = COURT_LENGTH / 2  # ... capped here, so a legal hit always scores >= 0.33
RL_R_FAIL = -1.0               # miss (second bounce / ball gets past), volley, timeout
RL_OBS_POS_SCALE = 0.1         # obs = position * this (m -> ~0..1.5)
RL_OBS_VEL_SCALE = 0.05        # obs = velocity * this (m/s -> ~-1..1)
# PPO (SB3 defaults otherwise). The MLP policy is tiny, so it runs on the CPU.
RL_N_ENVS = 6                  # subproc backend: one worker process each (6 cores here)
# Batched backend (rl/batch_env.py, the default). Same 12,288-step rollout as 6 x 2048, so PPO sees
# the same amount of data per update. CPU beats GPU here up to N ~ 4096: at small N the GPU's
# per-step sync + host copies cost more than the kernel (see results/phase6_batched/benchmarks.json).
RL_BATCH_N_ENVS = 96
RL_BATCH_N_STEPS = 128
RL_BATCH_DEVICE = "cpu"
RL_TIMESTEPS = 1_000_000
RL_SEED = 0
RL_SEEDS = (0, 1, 2, 3, 4)     # batched backend: one PPO run per seed per condition, for CIs
RL_EVAL_SERVES = 1000
RL_EVAL_SEED = 12345           # same 1000 serves for every model

# --- Benchmarks (Phase 6) ---
BENCH_NS = (1, 64, 512, 4096)  # parallel envs
BENCH_DEVICES = ("cpu", "cuda:0")
BENCH_STEPS = 200              # timed control steps per (device, N), after BENCH_WARMUP untimed ones
BENCH_WARMUP = 20              # includes the first launch, which loads/compiles the kernel

# --- 3D video (rl/render3d.py) ---
# The sim is 2D (side view), so the 3D render puts the ball's plane on the court's center line.
COURT_WIDTH = 20 * FT          # 6.10 m sideline to sideline (render only)
RENDER_FPS = 60
RENDER_SLOWMO = 0.5            # video plays at half speed
RENDER_SIZE = (1280, 720)      # px
RENDER_MODEL_SEED = 0          # training seed of the two policies shown
RENDER_SERVE_SEEDS = (0, 1, 2) # same serves for both policies
RENDER_HOLD_S = 1.0            # s of video held on each clip's final frame
