"""Batched 2D pickleball physics in NVIDIA Warp.

One GPU thread = one environment. Each env holds a ball (position, velocity) and a paddle
(center position, face angle). `step_kernel` advances every env by one physics step DT.

The kernel reads state from input arrays and writes to *separate* output arrays (never in place).
That has two uses:
  - BatchSim below ping-pongs between two buffers (cheap, for RL/benchmarks).
  - Calibration (Phase 4) keeps one array per timestep, which wp.Tape needs for autodiff
    because the backward pass must see every intermediate state.
"""
import numpy as np
import warp as wp

import config as cfg

# Fixed quantities become compile-time constants in the kernel.
GRAVITY = wp.constant(cfg.GRAVITY)
DT = wp.constant(cfg.DT)
BALL_RADIUS = wp.constant(cfg.BALL_RADIUS)
# Quadratic drag: F = 0.5 * rho * Cd * A * |v|^2, opposing v. Dividing by m gives the
# acceleration a = -Cd * K * |v| * v with K = 0.5 * rho * A / m. Cd is a runtime input (we fit it).
DRAG_K = wp.constant(0.5 * cfg.AIR_DENSITY * cfg.BALL_AREA / cfg.BALL_MASS)
NET_X = wp.constant(cfg.NET_X)
NET_HEIGHT = wp.constant(cfg.NET_HEIGHT)
NET_E = wp.constant(cfg.NET_RESTITUTION)
PADDLE_E = wp.constant(cfg.PADDLE_RESTITUTION)
PADDLE_HALF = wp.constant(cfg.PADDLE_HALF_LENGTH)
PADDLE_MAX_SPEED = wp.constant(cfg.PADDLE_MAX_SPEED)
PADDLE_MAX_OMEGA = wp.constant(cfg.PADDLE_MAX_OMEGA)
PADDLE_X_MIN = wp.constant(cfg.PADDLE_X_MIN)
PADDLE_X_MAX = wp.constant(cfg.PADDLE_X_MAX)
PADDLE_Y_MIN = wp.constant(cfg.PADDLE_Y_MIN)
PADDLE_Y_MAX = wp.constant(cfg.PADDLE_Y_MAX)
# Spin (Phase 8). Magnus: a = lift_k * LIFT_C * omega * perp(v), from C_L = lift_k * r*omega/|v|.
LIFT_C = wp.constant(0.5 * cfg.AIR_DENSITY * cfg.BALL_AREA * cfg.BALL_RADIUS / cfg.BALL_MASS)
SPIN_DECAY = wp.constant(float(np.exp(-cfg.DT / cfg.SPIN_DECAY_TAU)))
INERTIA_K = wp.constant(cfg.BALL_INERTIA_K)


@wp.func
def collide_segment(x_old: wp.vec2, x: wp.vec2, v: wp.vec2,
                    c_old: wp.vec2, c: wp.vec2, n: wp.vec2, half_len: float,
                    v_seg: wp.vec2, e: float):
    """Ball vs. a thin flat segment (used for both the net and the paddle).

    Segment: center c, unit normal n, half-length half_len, moving with velocity v_seg.
    A hit is either "touching" (center within one radius of the line) or "crossed" (the signed
    distance changed sign this step). Checking the crossing is what stops a fast ball from
    tunneling through a zero-thickness segment between two steps.
    Response: in the segment's frame, flip the normal velocity and scale by e; keep the
    tangential part (no friction, no spin).
    Returns new position, new velocity, and 1 if a hit happened.
    shortcut: segment ends are square, so a ball clearing the net top by < 1 radius passes over
    (no rounded tape); add an endpoint-circle check if close net-cord balls matter.
    shortcut: d_old uses the paddle's post-rotation normal (rotation per 1 ms step is tiny);
    pass the old normal too if fast paddle spins ever matter.
    """
    tangent = wp.vec2(-n[1], n[0])
    d_old = wp.dot(x_old - c_old, n)  # signed distance before the step
    d = wp.dot(x - c, n)              # signed distance after the step
    along = wp.dot(x - c, tangent)    # position along the segment
    side = 1.0
    if d_old < 0.0:
        side = -1.0                   # which side the ball came from

    x_new = x
    v_new = v
    hit = int(0)
    crossed = d_old * d < 0.0
    touching = wp.abs(d) < BALL_RADIUS
    if (crossed or touching) and wp.abs(along) <= half_len:
        vn = wp.dot(v - v_seg, n)     # normal component of relative velocity
        if vn * side < 0.0:           # moving into the segment
            x_new = x + (side * BALL_RADIUS - d) * n   # put the ball back on its own side
            v_new = v - (1.0 + e) * vn * n             # v_seg + reflected relative velocity
            hit = 1
    return x_new, v_new, hit


@wp.func
def paddle_kinematics(p_old: wp.vec2, ang_old: float, c: wp.vec3, x_min: float):
    """Integrate the clamped velocity command and keep the paddle inside bounds.
    Returns position, actual velocity after clamping (used in the contact), angle, face normal."""
    p = p_old + wp.vec2(wp.clamp(c[0], -PADDLE_MAX_SPEED, PADDLE_MAX_SPEED),
                        wp.clamp(c[1], -PADDLE_MAX_SPEED, PADDLE_MAX_SPEED)) * DT
    p = wp.vec2(wp.clamp(p[0], x_min, PADDLE_X_MAX), wp.clamp(p[1], PADDLE_Y_MIN, PADDLE_Y_MAX))
    p_vel = (p - p_old) / DT
    ang = ang_old + wp.clamp(c[2], -PADDLE_MAX_OMEGA, PADDLE_MAX_OMEGA) * DT
    return p, p_vel, ang, wp.vec2(wp.cos(ang), wp.sin(ang))


@wp.func
def friction_impulse(v: wp.vec2, w: float, n: wp.vec2, u_surf: wp.vec2, jn: float, mu: float):
    """Coulomb friction at a contact with unit normal n (surface -> ball), surface velocity u_surf
    and normal impulse jn (per unit mass). Returns the ball's new velocity and spin.

    Slip of the contact point along t = (-n_y, n_x): s = (v - u_surf).t - r*omega. The impulse
    that would make it roll is -s*k/(1+k) (k = I / m r^2); Coulomb caps it at mu*jn. Rolling is
    the cap, so friction shrinks the slip but never reverses it.
    """
    t = wp.vec2(-n[1], n[0])
    s = wp.dot(v - u_surf, t) - BALL_RADIUS * w
    cap = mu * jn
    j = wp.clamp(-s * INERTIA_K / (1.0 + INERTIA_K), -cap, cap)
    return v + j * t, w - j / (INERTIA_K * BALL_RADIUS)


@wp.func
def physics_step(x: wp.vec2, v: wp.vec2, p_old: wp.vec2, ang_old: float, c: wp.vec3,
                 drag_cd: float, restitution: float):
    """Advance one env by DT. Shared by step_kernel (sim, calibration) and the RL kernel (rl/).

    c is the paddle command (vx, vy, omega). Returns new ball position/velocity, paddle
    position/angle, and 1 if the paddle touched the ball this step.
    """
    # --- Ball flight: gravity + quadratic drag ---
    # sqrt(|v|^2 + eps) instead of length(v): same value, but its gradient is finite at v = 0
    # (a dropped ball starts at rest, and length() has an undefined derivative there).
    speed = wp.sqrt(wp.dot(v, v) + 1.0e-8)
    a = wp.vec2(0.0, -GRAVITY) - drag_cd * DRAG_K * speed * v
    v_new = v + a * DT
    # Trapezoid position update: exact for constant acceleration, so drag-free flight matches
    # the analytic parabola up to float error (plain Euler would be off by O(DT)).
    x_new = x + 0.5 * (v + v_new) * DT

    p, p_vel, ang, n_pad = paddle_kinematics(p_old, ang_old, c, PADDLE_X_MIN)

    # --- Court bounce: flip and scale vertical velocity by e (no friction, so vx is kept) ---
    # The ball overshot to `depth` below contact height during this step. It really hit
    # depth/|vy| ago and has been rising at e*|vy| since, so mirror it to r + e*depth.
    # (Snapping to y = r would make the height a constant, and autodiff would lose how the
    # bounce timing depends on the parameters.)
    if x_new[1] < BALL_RADIUS and v_new[1] < 0.0:
        x_new = wp.vec2(x_new[0], BALL_RADIUS + restitution * (BALL_RADIUS - x_new[1]))
        v_new = wp.vec2(v_new[0], -restitution * v_new[1])

    # --- Net: vertical segment from the ground to NET_HEIGHT at x = NET_X ---
    net_c = wp.vec2(NET_X, 0.5 * NET_HEIGHT)
    x_new, v_new, net_hit = collide_segment(x, x_new, v_new, net_c, net_c, wp.vec2(1.0, 0.0),
                                            0.5 * NET_HEIGHT, wp.vec2(0.0, 0.0), NET_E)

    # --- Paddle ---
    x_new, v_new, pad_hit = collide_segment(x, x_new, v_new, p_old, p, n_pad,
                                            PADDLE_HALF, p_vel, PADDLE_E)
    return x_new, v_new, p, ang, pad_hit


@wp.func
def physics_step_spin(x: wp.vec2, v: wp.vec2, w: float, p_old: wp.vec2, ang_old: float, c: wp.vec3,
                      drag_cd: float, restitution: float, lift_k: float, court_mu: float,
                      paddle_mu: float, pad_x_min: float):
    """physics_step plus spin w (Phase 8): Magnus lift, spin decay, friction at the court bounce
    and at paddle contact. With lift_k = court_mu = paddle_mu = 0 and w = 0 it moves the ball
    and paddle exactly like physics_step (tests/test_spin.py). The net stays frictionless.
    Returns new ball position/velocity/spin, paddle position/angle, and 1 on paddle contact.
    """
    speed = wp.sqrt(wp.dot(v, v) + 1.0e-8)
    a = wp.vec2(0.0, -GRAVITY) - drag_cd * DRAG_K * speed * v + lift_k * LIFT_C * w * wp.vec2(-v[1], v[0])
    v_new = v + a * DT
    x_new = x + 0.5 * (v + v_new) * DT
    w_new = w * SPIN_DECAY

    p, p_vel, ang, n_pad = paddle_kinematics(p_old, ang_old, c, pad_x_min)

    # Court bounce (as physics_step) with friction on the slip, from the normal impulse (1+e)|vy|.
    if x_new[1] < BALL_RADIUS and v_new[1] < 0.0:
        v_new, w_new = friction_impulse(v_new, w_new, wp.vec2(0.0, 1.0), wp.vec2(0.0, 0.0),
                                        (1.0 + restitution) * (-v_new[1]), court_mu)
        x_new = wp.vec2(x_new[0], BALL_RADIUS + restitution * (BALL_RADIUS - x_new[1]))
        v_new = wp.vec2(v_new[0], -restitution * v_new[1])

    net_c = wp.vec2(NET_X, 0.5 * NET_HEIGHT)
    x_new, v_new, net_hit = collide_segment(x, x_new, v_new, net_c, net_c, wp.vec2(1.0, 0.0),
                                            0.5 * NET_HEIGHT, wp.vec2(0.0, 0.0), NET_E)

    v_pre = v_new
    x_new, v_new, pad_hit = collide_segment(x, x_new, v_new, p_old, p, n_pad,
                                            PADDLE_HALF, p_vel, PADDLE_E)
    if pad_hit == 1:
        # The normal impulse points from the paddle into the ball: its direction is the contact
        # normal and its size the normal impulse. The paddle's own spin adds no slip along a flat face.
        dv = v_new - v_pre
        jn = wp.length(dv)
        if jn > 1.0e-9:
            v_new, w_new = friction_impulse(v_new, w_new, dv / jn, p_vel, jn, paddle_mu)
    return x_new, v_new, w_new, p, ang, pad_hit


@wp.kernel
def spin_step_kernel(ball_x: wp.array(dtype=wp.vec2), ball_v: wp.array(dtype=wp.vec2),
                     ball_w: wp.array(dtype=float), pad_x: wp.array(dtype=wp.vec2),
                     pad_angle: wp.array(dtype=float), cmd: wp.array(dtype=wp.vec3),
                     drag_cd: float, restitution: float, lift_k: float, court_mu: float,
                     paddle_mu: float, pad_x_min: float,
                     ball_x_out: wp.array(dtype=wp.vec2), ball_v_out: wp.array(dtype=wp.vec2),
                     ball_w_out: wp.array(dtype=float), pad_x_out: wp.array(dtype=wp.vec2),
                     pad_angle_out: wp.array(dtype=float), hits: wp.array(dtype=int)):
    i = wp.tid()
    x, v, w, p, ang, pad_hit = physics_step_spin(ball_x[i], ball_v[i], ball_w[i], pad_x[i], pad_angle[i],
                                                 cmd[i], drag_cd, restitution, lift_k, court_mu,
                                                 paddle_mu, pad_x_min)
    ball_x_out[i] = x
    ball_v_out[i] = v
    ball_w_out[i] = w
    pad_x_out[i] = p
    pad_angle_out[i] = ang
    hits[i] = hits[i] + pad_hit


@wp.kernel
def step_kernel(
    ball_x: wp.array(dtype=wp.vec2),
    ball_v: wp.array(dtype=wp.vec2),
    pad_x: wp.array(dtype=wp.vec2),
    pad_angle: wp.array(dtype=float),
    cmd: wp.array(dtype=wp.vec3),          # paddle command per env: (vx, vy, omega)
    drag_cd: wp.array(dtype=float),        # shape [1], shared by all envs (differentiable)
    restitution: wp.array(dtype=float),    # shape [1], ball-court restitution (differentiable)
    ball_x_out: wp.array(dtype=wp.vec2),
    ball_v_out: wp.array(dtype=wp.vec2),
    pad_x_out: wp.array(dtype=wp.vec2),
    pad_angle_out: wp.array(dtype=float),
    hits: wp.array(dtype=int),             # paddle-contact counter per env (not differentiated)
):
    i = wp.tid()
    x, v, p, ang, pad_hit = physics_step(ball_x[i], ball_v[i], pad_x[i], pad_angle[i], cmd[i],
                                         drag_cd[0], restitution[0])
    ball_x_out[i] = x
    ball_v_out[i] = v
    pad_x_out[i] = p
    pad_angle_out[i] = ang
    hits[i] = hits[i] + pad_hit


def sample_serves(n, rng, speed=cfg.SERVE_SPEED, angle_deg=cfg.SERVE_ANGLE_DEG):
    """Random serves from the opponent's baseline. Returns (ball_x, ball_v) as (n, 2) arrays.
    speed / angle_deg: uniform ranges (narrower ones give the Phase 7 narrow-serve demos)."""
    speed = rng.uniform(*speed, n)
    angle = np.radians(rng.uniform(*angle_deg, n))
    x = np.tile([cfg.SERVE_X, cfg.SERVE_Y], (n, 1))
    v = np.stack([speed * np.cos(angle), speed * np.sin(angle)], axis=1)
    return x.astype(np.float32), v.astype(np.float32)


class BatchSim:
    """N parallel envs on one device, ping-ponging between two state buffers."""

    def __init__(self, n, device=None, drag_cd=cfg.DRAG_CD_INIT, restitution=cfg.RESTITUTION_INIT):
        self.n = n
        self.device = wp.get_device(device)

        def buffers():
            return [wp.zeros(n, dtype=wp.vec2, device=self.device),   # ball position
                    wp.zeros(n, dtype=wp.vec2, device=self.device),   # ball velocity
                    wp.zeros(n, dtype=wp.vec2, device=self.device),   # paddle position
                    wp.zeros(n, dtype=float, device=self.device)]     # paddle angle

        self.cur, self.nxt = buffers(), buffers()
        self.cmd = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.hits = wp.zeros(n, dtype=int, device=self.device)
        self.drag_cd = wp.array([drag_cd], dtype=float, device=self.device)
        self.restitution = wp.array([restitution], dtype=float, device=self.device)

    def reset(self, ball_x, ball_v, pad_x=None, pad_angle=None):
        pad_x = np.tile(cfg.PADDLE_START, (self.n, 1)) if pad_x is None else pad_x
        pad_angle = np.full(self.n, cfg.PADDLE_START_ANGLE) if pad_angle is None else pad_angle
        for arr, val in zip(self.cur, (ball_x, ball_v, pad_x, pad_angle)):
            arr.assign(np.asarray(val, dtype=np.float32))
        self.hits.zero_()

    def step(self, cmd=None, substeps=cfg.SUBSTEPS):
        """One control step = `substeps` physics steps with the same paddle command."""
        if cmd is not None:
            self.cmd.assign(np.asarray(cmd, dtype=np.float32))
        for _ in range(substeps):
            wp.launch(step_kernel, dim=self.n, device=self.device,
                      inputs=[*self.cur, self.cmd, self.drag_cd, self.restitution],
                      outputs=[*self.nxt, self.hits])
            self.cur, self.nxt = self.nxt, self.cur

    # numpy views of the current state (copies back from the GPU)
    def ball_x(self): return self.cur[0].numpy()
    def ball_v(self): return self.cur[1].numpy()
    def pad_x(self): return self.cur[2].numpy()
    def pad_angle(self): return self.cur[3].numpy()


class SpinSim(BatchSim):
    """BatchSim with ball spin (Phase 8). Not differentiable-by-design: parameters are plain floats."""

    def __init__(self, n, device=None, drag_cd=cfg.DRAG_CD_CALIB, restitution=cfg.RESTITUTION_CALIB,
                 lift_k=cfg.SPIN_LIFT_K, court_mu=cfg.COURT_MU, paddle_mu=cfg.PADDLE_MU,
                 pad_x_min=cfg.PADDLE_X_MIN):
        super().__init__(n, device=device, drag_cd=drag_cd, restitution=restitution)
        self.w, self.w_nxt = (wp.zeros(n, dtype=float, device=self.device) for _ in range(2))
        self.params = tuple(float(p) for p in (drag_cd, restitution, lift_k, court_mu, paddle_mu, pad_x_min))

    def reset(self, ball_x, ball_v, ball_w, pad_x=None, pad_angle=None):
        super().reset(ball_x, ball_v, pad_x, pad_angle)
        self.w.assign(np.asarray(ball_w, dtype=np.float32))

    def step(self, cmd=None, substeps=cfg.SUBSTEPS):
        if cmd is not None:
            self.cmd.assign(np.asarray(cmd, dtype=np.float32))
        for _ in range(substeps):
            (bx, bv, px, pa), (bx2, bv2, px2, pa2) = self.cur, self.nxt
            wp.launch(spin_step_kernel, dim=self.n, device=self.device,
                      inputs=[bx, bv, self.w, px, pa, self.cmd, *self.params],
                      outputs=[bx2, bv2, self.w_nxt, px2, pa2, self.hits])
            self.cur, self.nxt = self.nxt, self.cur
            self.w, self.w_nxt = self.w_nxt, self.w

    def ball_w(self): return self.w.numpy()

    def first_bounce_x(self, max_steps):
        """Step 1 ms at a time (current paddle command) until every ball has had its first court
        bounce. Returns that bounce's x per ball, NaN if none within max_steps.
        shortcut: host loop with a readback per ms; fine for tables/tests, not for RL."""
        land = np.full(self.n, np.nan)
        vy_old = self.ball_v()[:, 1]
        for _ in range(max_steps):
            self.step(substeps=1)
            x, v = self.ball_x(), self.ball_v()
            new = np.isnan(land) & (vy_old < 0) & (v[:, 1] > 0) & (x[:, 1] < cfg.BALL_RADIUS + cfg.RL_BOUNCE_MARGIN)
            land[new] = x[new, 0]
            vy_old = v[:, 1]
            if not np.isnan(land).any():
                break
        return land
