"""The ownship: a point mass with a heading and a speed autopilot."""
import jax.numpy as jnp

from .sector import KT, wrap

START = jnp.array([0., -55., jnp.pi / 2, 450. * KT])
GOAL = jnp.array([0., 55.])
GOAL_R = 3.0
TURN = 1.2 * jnp.pi / 180     # rad/s
ACC = 0.4 * KT                # NM/s^2
DH_MAX = 60 * jnp.pi / 180    # largest commanded deviation from the course to the goal
V_MIN, V_MAX = 420. * KT, 480. * KT


def course(p):
    return jnp.arctan2(GOAL[1] - p[..., 1], GOAL[0] - p[..., 0])


def step(s, u, dt):
    """s = (x, y, psi, v); u = (deviation from the course to the goal, speed in NM/s)."""
    x, y, psi, v = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    dh = jnp.clip(u[..., 0], -DH_MAX, DH_MAX)
    v_des = jnp.clip(u[..., 1], V_MIN, V_MAX)
    psi = psi + jnp.clip(wrap(course(s) + dh - psi), -TURN * dt, TURN * dt)
    v = v + jnp.clip(v_des - v, -ACC * dt, ACC * dt)
    return jnp.stack([x + v * dt * jnp.cos(psi), y + v * dt * jnp.sin(psi), psi, v], -1)


def at_goal(s):
    return jnp.hypot(GOAL[0] - s[..., 0], GOAL[1] - s[..., 1]) < GOAL_R
