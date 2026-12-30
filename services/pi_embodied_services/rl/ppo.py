"""PPO in numpy for small gymnasium environments (``exec/rl_train``).

One environment, a two-layer tanh policy and a separate value network, generalised advantage
estimation, clipped surrogate updates with Adam, and observations scaled by their running mean and
deviation. Observations must be a ``Box``; actions a ``Discrete`` or a one-dimensional ``Box``
(a Gaussian whose samples are clipped to the bounds on the way to the environment). An episode cut
off by a time limit is bootstrapped with the value of the observation it stopped at.

It is the reference trainer the platform's records are built on, sized for a CPU; a simulator with
thousands of parallel environments brings its own trainer behind the same job.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    steps: int = 50_000
    rollout: int = 1024
    epochs: int = 10
    minibatch: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.0
    hidden: int = 64

    def check(self, least_steps: int = 1) -> None:
        """Raise ValueError on a value training cannot use. ``least_steps`` is 0 for a policy that starts
        from another (``train``'s ``init``): no steps then judges it as it is."""
        for name, least in (
            ("steps", least_steps),
            ("rollout", 1),
            ("epochs", 1),
            ("minibatch", 1),
            ("hidden", 1),
        ):
            if not (
                isinstance(getattr(self, name), int) and getattr(self, name) >= least
            ):
                raise ValueError(
                    f"{name} must be a whole number >= {least}, not {getattr(self, name)!r}"
                )
        if not self.lr > 0:
            raise ValueError(f"lr must be > 0, not {self.lr!r}")
        for name in ("gamma", "lam"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(
                    f"{name} must be in [0, 1], not {getattr(self, name)!r}"
                )
        if not self.clip > 0:
            raise ValueError(f"clip must be > 0, not {self.clip!r}")
        if self.entropy < 0:
            raise ValueError(f"entropy must be >= 0, not {self.entropy!r}")


def spaces_of(env) -> dict:
    """``{obs_dim, kind, act_dim, low, high}`` of an environment this trainer can drive; ValueError otherwise."""
    o, a = env.observation_space, env.action_space
    if type(o).__name__ != "Box":
        raise ValueError(
            f"observations are a {type(o).__name__}: this trainer takes a Box"
        )
    obs_dim = int(np.prod(o.shape))
    if type(a).__name__ == "Discrete":
        return {
            "obs_dim": obs_dim,
            "kind": "discrete",
            "act_dim": int(a.n),
            "low": None,
            "high": None,
        }
    if type(a).__name__ == "Box" and len(a.shape) == 1:
        return {
            "obs_dim": obs_dim,
            "kind": "box",
            "act_dim": int(a.shape[0]),
            "low": np.asarray(a.low, dtype=np.float64),
            "high": np.asarray(a.high, dtype=np.float64),
        }
    raise ValueError(
        f"actions are a {type(a).__name__}{getattr(a, 'shape', '')}: this trainer takes a Discrete or a 1-D Box"
    )


def _net(rng, sizes, last_scale):
    p = {}
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
        scale = last_scale if i == len(sizes) - 1 else np.sqrt(2.0)
        q, _ = np.linalg.qr(rng.standard_normal((max(m, n), min(m, n))))
        w = q if m >= n else q.T
        p[f"W{i}"] = scale * w[:m, :n]
        p[f"b{i}"] = np.zeros(n)
    return p


def _forward(p, x):
    h1 = np.tanh(x @ p["W1"] + p["b1"])
    h2 = np.tanh(h1 @ p["W2"] + p["b2"])
    return h2 @ p["W3"] + p["b3"], (x, h1, h2)


def _backward(p, cache, d_out):
    x, h1, h2 = cache
    g = {"W3": h2.T @ d_out, "b3": d_out.sum(0)}
    d2 = (d_out @ p["W3"].T) * (1 - h2**2)
    g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
    d1 = (d2 @ p["W2"].T) * (1 - h1**2)
    g["W1"], g["b1"] = x.T @ d1, d1.sum(0)
    return g


class _Adam:
    def __init__(self, params, lr):
        self.lr, self.t = lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            m = self.m[k] / (1 - 0.9**self.t)
            v = self.v[k] / (1 - 0.999**self.t)
            params[k] -= self.lr * m / (np.sqrt(v) + 1e-8)


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def gae(rewards, values, ends, last_value, gamma, lam):
    """Generalised advantage estimates of one rollout; ``ends[t]`` is 1 where step ``t`` closed an episode."""
    T = len(rewards)
    adv, running = np.zeros(T), 0.0
    for t in reversed(range(T)):
        nv = last_value if t == T - 1 else values[t + 1]
        alive = 1.0 - ends[t]
        delta = rewards[t] + gamma * nv * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv


def cut_off_reward(r, terminated, truncated, next_value, gamma):
    """The reward of a step: an episode a time limit cut off also gets the discounted value of where it stopped."""
    return float(r) + gamma * next_value if truncated and not terminated else float(r)


def fold(mean, var, count, batch):
    """Running mean, variance and count with ``batch`` (rows) folded in."""
    T = len(batch)
    total = count + T
    delta = batch.mean(0) - mean
    var = (var * count + batch.var(0) * T + delta**2 * count * T / total) / total
    return mean + delta * T / total, var, total


def policy_loss(pi, kind, X, actions, old_logp, A, clip, entropy):
    """PPO's clipped surrogate with an entropy bonus, as ``(loss, gradients)`` over a minibatch."""
    m = len(X)
    out, cache = _forward(pi, X)
    if kind == "discrete":
        lp = _log_softmax(out)
        p = np.exp(lp)
        new = lp[np.arange(m), actions]
        H = -(p * lp).sum(axis=1, keepdims=True)
    else:
        std = np.exp(pi["log_std"])
        z = (actions - out) / std
        new = np.sum(-0.5 * z**2 - pi["log_std"] - 0.5 * np.log(2 * np.pi), axis=1)
        H = np.full((m, 1), np.sum(pi["log_std"] + 0.5 * np.log(2 * np.pi * np.e)))
    ratio = np.exp(new - old_logp)
    clipped = np.clip(ratio, 1 - clip, 1 + clip) * A
    open_ = (ratio * A) <= clipped
    loss = -np.mean(np.minimum(ratio * A, clipped)) - entropy * np.mean(H)
    g_logp = -(A * ratio * open_) / m
    if kind == "discrete":
        onehot = np.zeros_like(p)
        onehot[np.arange(m), actions] = 1.0
        grads = _backward(
            pi, cache, g_logp[:, None] * (onehot - p) + entropy * p * (lp + H) / m
        )
    else:
        grads = _backward(pi, cache, g_logp[:, None] * z / std)
        grads["log_std"] = (g_logp[:, None] * (z**2 - 1)).sum(0) - entropy
    return float(loss), grads


def value_loss(vf, X, targets):
    """Half the mean squared error of the value network, as ``(loss, gradients)``."""
    v, cache = _forward(vf, X)
    err = v[:, 0] - targets
    return float(0.5 * np.mean(err**2)), _backward(vf, cache, err[:, None] / len(X))


def _scaled(policy, obs):
    x = np.asarray(obs, dtype=np.float64).reshape(-1, policy["obs_mean"].shape[0])
    return np.clip(
        (x - policy["obs_mean"]) / np.sqrt(policy["obs_var"] + 1e-8), -10.0, 10.0
    )


def act(policy: dict, obs):
    """The policy's action for one observation without sampling: the likeliest, or the mean within the bounds."""
    out, _ = _forward(
        {k[3:]: v for k, v in policy.items() if k.startswith("pi_")},
        _scaled(policy, obs),
    )
    if "log_std" not in policy:
        return int(np.argmax(out[0]))
    return np.clip(out[0], policy["low"], policy["high"]).astype(np.float32)


class EpisodeLog:
    """What a curve says of the episodes trained on, for ``n`` environments side by side."""

    #: The finished episodes a curve point is over.
    LAST = 20

    def __init__(self, n: int = 1):
        self.episodes = 0
        self.returns: list[float] = []
        self.task_returns: list[float] = []
        self.term_returns: list[dict[str, float]] = []
        self._open = [(0.0, 0.0, {}) for _ in range(n)]
        self._terms: dict[str, None] = {}

    def step(self, r, info, over: bool, i: int = 0) -> None:
        """One step of environment ``i``: the reward trained on, its info, and whether it closed the episode."""
        total, task, terms = self._open[i]
        total += float(r)
        task += float(info.get("task_reward", r))
        for name, v in (info.get("reward_terms") or {}).items():
            self._terms[name] = None
            terms[name] = terms.get(name, 0.0) + v
        if over:
            self.episodes += 1
            self.returns.append(total)
            self.task_returns.append(task)
            self.term_returns.append(terms)
            total, task, terms = 0.0, 0.0, {}
        self._open[i] = (total, task, terms)

    def point(self, steps: int) -> dict:
        last = slice(-self.LAST, None)
        done = bool(self.returns)
        point = {
            "steps": steps,
            "episodes": self.episodes,
            "mean_return": float(np.mean(self.returns[last])) if done else None,
            "mean_task_return": float(np.mean(self.task_returns[last]))
            if done
            else None,
        }
        if done and self._terms:
            point["terms"] = {
                name: float(
                    np.mean([t.get(name, 0.0) for t in self.term_returns[last]])
                )
                for name in self._terms
            }
        return point


def train(env, config: Config, seed: int, on_update=None, init: dict | None = None):
    """Train on ``env``. Returns ``(policy, curve)``: the policy's arrays and one curve point per update.

    ``init`` is a policy this trainer made for the same spaces and width (``isolated.read_policy`` checks
    one): training then starts from its networks and observation statistics instead of fresh ones, with
    a fresh optimiser, as a curriculum's next stage does. The statistics keep the weight of one rollout.

    A curve point is ``{steps, episodes, mean_return, mean_task_return}`` over the last 20 finished
    episodes (None until one finished): ``mean_return`` is the reward trained on, ``mean_task_return``
    the environment's own when the reward was replaced (``info["task_reward"]``), else the same. A reward
    program that returned its terms adds ``terms``: per term, the mean over those episodes of its sum.
    """
    config.check(0 if init is not None else 1)
    sp = spaces_of(env)
    rng = np.random.default_rng(seed)
    n, kind, k = sp["obs_dim"], sp["kind"], sp["act_dim"]
    pi = _net(rng, (n, config.hidden, config.hidden, k), 0.01)
    vf = _net(rng, (n, config.hidden, config.hidden, 1), 1.0)
    if kind == "box":
        pi["log_std"] = np.zeros(k)
    mean, var, count = np.zeros(n), np.ones(n), 1e-4
    if init is not None:
        for net, prefix in ((pi, "pi_"), (vf, "vf_")):
            for name in list(net):
                if name != "log_std":
                    net[name] = np.array(init[prefix + name], dtype=np.float64)
        if kind == "box":
            pi["log_std"] = np.array(init["log_std"], dtype=np.float64)
        mean = np.array(init["obs_mean"], dtype=np.float64)
        var = np.array(init["obs_var"], dtype=np.float64)
        count = float(config.rollout)
    opt_pi, opt_vf = _Adam(pi, config.lr), _Adam(vf, config.lr)

    def scaled(x):
        return np.clip((x - mean) / np.sqrt(var + 1e-8), -10.0, 10.0)

    def flat(o):
        return np.asarray(o, dtype=np.float64).reshape(-1)

    obs, _ = env.reset(seed=seed)
    obs = flat(obs)
    done_steps, curve, log = 0, [], EpisodeLog()
    while done_steps < config.steps:
        T = min(config.rollout, config.steps - done_steps)
        raw = np.zeros((T, n))
        actions = (
            np.zeros(T, dtype=np.int64) if kind == "discrete" else np.zeros((T, k))
        )
        logps, rewards, values, ends = (
            np.zeros(T),
            np.zeros(T),
            np.zeros(T),
            np.zeros(T),
        )
        for t in range(T):
            raw[t] = obs
            x = scaled(obs)[None]
            out, _ = _forward(pi, x)
            values[t] = _forward(vf, x)[0][0, 0]
            if kind == "discrete":
                lp = _log_softmax(out)[0]
                a = int(rng.choice(k, p=np.exp(lp)))
                actions[t], logps[t] = a, lp[a]
                sent = a
            else:
                std = np.exp(pi["log_std"])
                a = out[0] + std * rng.standard_normal(k)
                actions[t] = a
                logps[t] = float(
                    np.sum(
                        -0.5 * ((a - out[0]) / std) ** 2
                        - pi["log_std"]
                        - 0.5 * np.log(2 * np.pi)
                    )
                )
                sent = np.clip(a, sp["low"], sp["high"]).astype(np.float32)
            nxt, r, terminated, truncated, info = env.step(sent)
            nxt = flat(nxt)
            log.step(r, info, bool(terminated or truncated))
            rewards[t] = cut_off_reward(
                r,
                terminated,
                truncated,
                _forward(vf, scaled(nxt)[None])[0][0, 0],
                config.gamma,
            )
            if terminated or truncated:
                ends[t] = 1.0
                nxt, _ = env.reset()
                nxt = flat(nxt)
            obs = nxt
        done_steps += T
        last_value = _forward(vf, scaled(obs)[None])[0][0, 0]
        adv = gae(rewards, values, ends, last_value, config.gamma, config.lam)
        targets = adv + values
        X = scaled(raw)
        for _ in range(config.epochs):
            order = rng.permutation(T)
            for s in range(0, T, config.minibatch):
                i = order[s : s + config.minibatch]
                A = adv[i]
                A = (A - A.mean()) / (A.std() + 1e-8) if len(i) > 1 else A
                _, grads = policy_loss(
                    pi, kind, X[i], actions[i], logps[i], A, config.clip, config.entropy
                )
                opt_pi.step(pi, grads)
                opt_vf.step(vf, value_loss(vf, X[i], targets[i])[1])
        # The statistics the next rollout is scaled by: this rollout's observations folded in.
        mean, var, count = fold(mean, var, count, raw)
        point = log.point(done_steps)
        curve.append(point)
        if on_update:
            on_update(point)
    policy = {f"pi_{k_}": v for k_, v in pi.items() if k_ != "log_std"}
    policy.update({f"vf_{k_}": v for k_, v in vf.items()})
    policy.update({"obs_mean": mean, "obs_var": var})
    if kind == "box":
        policy.update({"log_std": pi["log_std"], "low": sp["low"], "high": sp["high"]})
    return policy, curve


def evaluate(env, policy: dict, episodes: int, seed: int, choose=None) -> dict:
    """``episodes`` episodes of the policy without sampling, scored by the environment's own reward.

    ``success_rate`` is the share of episodes whose last ``info`` says ``is_success`` or ``success``,
    or None when the environment reports neither. ``task_returns``, ``lengths`` and ``successes``
    are the same per episode, in seed order (``successes`` holds None for an episode that reported
    neither), so a report (``infra/eval``'s record, for ``evo/reward``) can score each episode.

    An environment whose last ``info`` of every episode carries ``x_displacement``, a finite number
    (``PiSwimmer-v0``: how far the body came), also gets ``x_displacements`` per episode and
    ``mean_x_displacement``, the number a body is ranked by (``evo/morphology``). The evaluation of
    any other environment has neither key and is what it was. With them comes ``unstable_episodes``,
    how many episodes ended on an ``info`` marked ``unstable``: such an episode reports that it moved
    nowhere, which is not a measurement, so a reader must not rank a body by a mean that holds one.

    ``choose(obs)`` gives the action of a policy of another trainer (``rl/policy.py``); None is ``act``.
    """
    choose = choose or (lambda o: act(policy, o))
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, not {episodes!r}")
    totals, lengths, flags, wins, reports, unstable = [], [], [], 0, 0, 0
    moved = []
    for e in range(episodes):
        obs, info = env.reset(seed=seed + e)
        total, length, over = 0.0, 0, False
        while not over:
            obs, r, terminated, truncated, info = env.step(choose(obs))
            total += float(info.get("task_reward", r))
            length += 1
            over = bool(terminated or truncated)
        totals.append(total)
        lengths.append(length)
        flag = next(
            (info[key] for key in ("is_success", "success") if key in info), None
        )
        flags.append(None if flag is None else bool(flag))
        if flag is not None:
            reports += 1
            wins += bool(flag)
        unstable += bool(info.get("unstable"))
        dx = info.get("x_displacement")
        if (
            isinstance(dx, (int, float))
            and not isinstance(dx, bool)
            and np.isfinite(dx)
        ):
            moved.append(float(dx))
    displacement = (
        {
            "x_displacements": moved,
            "mean_x_displacement": float(np.mean(moved)),
            "unstable_episodes": unstable,
        }
        if len(moved) == episodes
        else {}
    )
    return {
        "episodes": episodes,
        "mean_task_return": float(np.mean(totals)),
        "min_task_return": float(np.min(totals)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": wins / reports if reports == episodes else None,
        "task_returns": [float(t) for t in totals],
        "lengths": lengths,
        "successes": flags,
        **displacement,
    }


def not_finite(policy: dict, curve: list, evaluation: dict) -> str | None:
    """What of a training is not a finite number, or None: the first of the policy's arrays, the
    curve's points and the evaluation's numbers that holds a NaN or an infinity (the action bounds a
    policy carries are not looked at). A reward that is
    not finite, or one large enough to overflow the updates, leaves the networks NaN while the job
    runs on to its end; such a policy is no policy, and its account would not be JSON."""
    for name, array in policy.items():
        # The action bounds are the environment's, and a Box may have none: they are no result.
        if name not in ("low", "high") and not np.all(np.isfinite(array)):
            return f"the policy's {name}"
    for i, point in enumerate(curve):
        for key, value in point.items():
            if isinstance(value, float) and not np.isfinite(value):
                return f"the curve's {key} after {point.get('steps', i)} steps"
        for name, value in point.get("terms", {}).items():
            if not np.isfinite(value):
                return f"the curve's term {name} after {point.get('steps', i)} steps"
    for key, value in evaluation.items():
        values = value if isinstance(value, list) else [value]
        if any(isinstance(v, float) and not np.isfinite(v) for v in values):
            return f"the evaluation's {key}"
    return None


def config_dict(config: Config) -> dict:
    return asdict(config)
