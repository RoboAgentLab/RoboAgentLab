"""A trained policy as a file, and the runner that reads it (``exec/policy``).

    python -m pi_embodied_services.rl.policy <policy file or a training job's directory> [--sha256 <hex>] [--trust]

prints what the file is: its format, its observation and action sizes and its SHA-256.

A training job's directory (``train.json``, ``rl/train.py``) names its policy file and the file's
SHA-256; the runner then loads those bytes or refuses. ``--sha256`` pins any other file the same way.

What is loaded, by what the bytes are read as:

- ``.npz``: arrays only, numpy's own reader with pickles off. Two layouts: ``ppo.py``'s, and
  ``pi-mlp/1`` (below), which the Stable-Baselines3 and rsl_rl trainers here export to.
- ``.onnx``: a graph, run by onnxruntime on the CPU. It is read from memory, so a graph whose weights
  are in other files does not load, and no custom operator library is registered.

These two hold data. The other formats a trainer writes can run code as they are loaded:

- TorchScript (``.pt``, ``.jit``) is a program. It is loaded only with ``--trust``, for a file the
  operator made or trusts as they would a script, and by a torch that still has ``torch.jit.load``
  (2.16 has not).
- A Stable-Baselines3 ``.zip`` holds cloudpickled objects, an rsl_rl checkpoint (``model_<n>.pt``) is
  read by rsl_rl with ``torch.load(weights_only=False)``, and ``.pkl``/``.pth``/``.ckpt`` are pickles.
  None is loaded here, trusted or not: train through ``rl.train``, which exports, or export the policy
  to ONNX or TorchScript with the trainer's own exporter.

``pi-mlp/1`` is a fully connected network: ``W1, b1, W2, b2, ...`` (``x @ W + b``), and ``spec``, a JSON
string: ``kind`` (``discrete``: the likeliest action; ``box``: numbers), ``activation`` of the hidden
layers, ``output`` (``linear``: clipped to the bounds; ``tanh``: tanh, then scaled from [-1, 1] to the
bounds), ``obs`` (the observation's keys with their sizes in the order they are concatenated, or null
for an array). ``obs_mean`` and ``obs_scale`` normalise the input when present; ``low`` and ``high`` are a
box's bounds, infinite where it has none.

A policy acts without sampling (a distribution's mode or mean). Recurrent policies, policies that read
images, and residual policies that need a base policy's action are not covered.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Protocol

import numpy as np

from pi_embodied_services.rl import ppo

FORMAT = "pi-mlp/1"
#: The largest policy file read, and the most its arrays may come to unpacked.
MAX_BYTES = 256 << 20
SAFE = (".npz", ".onnx")
CODE = (".pt", ".jit", ".ts")
NEVER = (".zip", ".pkl", ".pickle", ".pth", ".ckpt", ".joblib")


class PolicyError(ValueError):
    """A policy file that is not loaded; the message says why."""


class Policy(Protocol):
    info: dict

    def act(self, obs) -> int | np.ndarray: ...


ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))),
}


def flatten(obs, keys: dict[str, int] | None) -> np.ndarray:
    """An observation as the numbers a policy reads: an array's, or a dict's by ``keys`` in their order.
    A dict of one entry stands for that entry (the gym bridge sends an array as ``{"obs": array}``)."""
    if keys is not None:
        if not isinstance(obs, dict):
            raise PolicyError(f"the policy reads {', '.join(keys)}: it needs a dict")
        parts = []
        for name, size in keys.items():
            if name not in obs:
                raise PolicyError(
                    f"the observation has no {name} (it has {', '.join(map(str, obs))})"
                )
            part = np.asarray(obs[name], dtype=np.float64).reshape(-1)
            if part.size != size:
                raise PolicyError(
                    f"the observation's {name} is {part.size} numbers, not {size}"
                )
            parts.append(part)
        return np.concatenate(parts)
    if isinstance(obs, dict):
        if len(obs) != 1:
            raise PolicyError(
                f"the policy reads one array, the observation has {', '.join(map(str, obs))}"
            )
        obs = next(iter(obs.values()))
    return np.asarray(obs, dtype=np.float64).reshape(-1)


def _checked(x: np.ndarray, size: int) -> np.ndarray:
    if x.size != size:
        raise PolicyError(
            f"the observation is {x.size} numbers, the policy reads {size}"
        )
    return x


class PpoPolicy:
    """The arrays ``ppo.train`` returns."""

    def __init__(self, arrays: dict):
        self.arrays = arrays
        n = _shape(arrays, "obs_mean", 1)[0]
        width = n
        for i in (1, 2, 3):
            m, q = _shape(arrays, f"pi_W{i}", 2)
            if m != width or _shape(arrays, f"pi_b{i}", 1) != (q,):
                raise PolicyError(
                    f"the policy's layer {i} does not follow the one before"
                )
            width = q
        _shape(arrays, "obs_var", 1, (n,))
        box = "log_std" in arrays
        if box:
            for name in ("low", "high"):
                _shape(arrays, name, 1, (width,))
        self.info = {
            "format": "ppo-numpy",
            "obs_dim": n,
            "obs": None,
            "kind": "box" if box else "discrete",
            "act_dim": width,
        }

    def act(self, obs):
        x = _checked(flatten(obs, None), self.info["obs_dim"])
        return ppo.act(self.arrays, x)


def _shape(arrays: dict, name: str, ndim: int, want: tuple | None = None) -> tuple:
    a = arrays.get(name)
    if a is None or a.ndim != ndim or a.dtype.kind not in "fi":
        raise PolicyError(f"the policy has no {ndim}-d array of numbers {name}")
    if want is not None and a.shape != want:
        raise PolicyError(f"the policy's {name} is {list(a.shape)}, not {list(want)}")
    if name not in ("low", "high") and not np.all(np.isfinite(a)):
        raise PolicyError(f"the policy's {name} is not finite")
    if np.any(np.isnan(a)):
        raise PolicyError(f"the policy's {name} is not a number")
    return a.shape


class MlpPolicy:
    """``pi-mlp/1`` (the module's note)."""

    def __init__(self, arrays: dict):
        try:
            spec = json.loads(str(arrays["spec"]))
            kind, activation, output = spec["kind"], spec["activation"], spec["output"]
            keys = spec["obs"]
        except (KeyError, TypeError, ValueError):
            raise PolicyError(
                f"the file is no {FORMAT} policy: its spec does not read"
            ) from None
        if kind not in ("box", "discrete") or output not in ("linear", "tanh"):
            raise PolicyError(
                f"the policy's kind {kind!r} with output {output!r} is unknown"
            )
        if activation not in ACTIVATIONS:
            raise PolicyError(f"the policy's activation {activation!r} is unknown")
        self._f = ACTIVATIONS[activation]
        self._layers = []
        while f"W{len(self._layers) + 1}" in arrays:
            i = len(self._layers) + 1
            m, q = _shape(arrays, f"W{i}", 2)
            _shape(arrays, f"b{i}", 1, (q,))
            if self._layers and self._layers[-1][0].shape[1] != m:
                raise PolicyError(
                    f"the policy's layer {i} does not follow the one before"
                )
            self._layers.append((arrays[f"W{i}"], arrays[f"b{i}"]))
        if not self._layers:
            raise PolicyError("the policy has no layers")
        n, k = self._layers[0][0].shape[0], self._layers[-1][0].shape[1]
        if keys is not None and (
            not isinstance(keys, dict)
            or not all(isinstance(v, int) and v > 0 for v in keys.values())
            or sum(keys.values()) != n
        ):
            raise PolicyError(
                f"the policy's observation keys do not come to {n} numbers"
            )
        self._keys = keys
        self._mean = self._scale = None
        if "obs_mean" in arrays:
            _shape(arrays, "obs_mean", 1, (n,))
            _shape(arrays, "obs_scale", 1, (n,))
            if not np.all(arrays["obs_scale"] > 0):
                raise PolicyError("the policy's obs_scale is not positive")
            self._mean, self._scale = arrays["obs_mean"], arrays["obs_scale"]
        self._tanh = output == "tanh"
        if kind == "box":
            _shape(arrays, "low", 1, (k,))
            _shape(arrays, "high", 1, (k,))
            self._low, self._high = arrays["low"], arrays["high"]
            if self._tanh and not np.all(np.isfinite([self._low, self._high])):
                raise PolicyError("a tanh policy needs finite action bounds")
        self.info = {
            "format": FORMAT,
            "obs_dim": n,
            "obs": keys,
            "kind": kind,
            "act_dim": k,
        }

    def act(self, obs):
        x = _checked(flatten(obs, self._keys), self.info["obs_dim"])
        if self._mean is not None:
            x = (x - self._mean) / self._scale
        for i, (w, b) in enumerate(self._layers):
            x = x @ w + b
            if i < len(self._layers) - 1:
                x = self._f(x)
        if self.info["kind"] == "discrete":
            return int(np.argmax(x))
        if self._tanh:
            x = self._low + 0.5 * (np.tanh(x) + 1.0) * (self._high - self._low)
        return np.clip(x, self._low, self._high).astype(np.float32)


class OnnxPolicy:
    """An ONNX graph with one input ``[1, n]`` and its action as the first output."""

    def __init__(self, data: bytes):
        try:
            import onnxruntime
        except ImportError:
            raise PolicyError(
                "an .onnx policy needs onnxruntime in this Python (the services' rl-onnx extra)"
            ) from None
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        try:
            self._session = onnxruntime.InferenceSession(
                data, options, providers=["CPUExecutionProvider"]
            )
        except Exception as e:  # noqa: BLE001 (onnxruntime's own errors)
            raise PolicyError(
                f"onnxruntime does not load the graph: {str(e)[:300]}"
            ) from None
        inputs = self._session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 2:
            raise PolicyError(
                f"the graph has inputs {[(i.name, i.shape) for i in inputs]}: this runner feeds one "
                "[1, n] array (a recurrent policy is not covered)"
            )
        n = inputs[0].shape[1]
        if not isinstance(n, int):
            raise PolicyError("the graph does not state how many numbers it reads")
        self._name = inputs[0].name
        out = self._run(np.zeros(n))
        self.info = {
            "format": "onnx",
            "obs_dim": n,
            "obs": None,
            "kind": "box",
            "act_dim": out.size,
        }

    def _run(self, x) -> np.ndarray:
        out = self._session.run(None, {self._name: x[None].astype(np.float32)})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def act(self, obs):
        return self._run(_checked(flatten(obs, None), self.info["obs_dim"]))


class TorchScriptPolicy:
    """A TorchScript module that maps ``[1, n]`` to an action; loaded only for a file the operator trusts."""

    def __init__(self, data: bytes):
        try:
            import torch
        except ImportError:
            raise PolicyError(
                "a TorchScript policy needs torch in this Python"
            ) from None
        if not hasattr(torch.jit, "load"):
            raise PolicyError(
                f"torch {torch.__version__} no longer loads TorchScript: use an older torch, or export the policy to .onnx"
            )
        self._torch = torch
        try:
            self._module = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
        except RuntimeError as e:
            raise PolicyError(
                f"the file is no TorchScript module: {str(e)[:200]}"
            ) from None
        weight = next((p for p in self._module.parameters() if p.ndim == 2), None)
        if weight is None:
            raise PolicyError(
                "the module has no fully connected layer to read its input size from"
            )
        n = int(weight.shape[1])
        out = self._run(np.zeros(n))
        self.info = {
            "format": "torchscript",
            "obs_dim": n,
            "obs": None,
            "kind": "box",
            "act_dim": out.size,
        }

    def _run(self, x) -> np.ndarray:
        with self._torch.inference_mode():
            out = self._module(
                self._torch.as_tensor(x[None], dtype=self._torch.float32)
            )
        return out.cpu().numpy().astype(np.float32).reshape(-1)

    def act(self, obs):
        return self._run(_checked(flatten(obs, None), self.info["obs_dim"]))


def _arrays(data: bytes) -> dict:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            size = sum(i.file_size for i in z.infolist())
        if size > MAX_BYTES:
            raise PolicyError(
                f"the policy unpacks to {size} bytes: at most {MAX_BYTES} are read"
            )
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}
    except PolicyError:
        raise
    except Exception as e:  # noqa: BLE001 (any unreadable file is the same refusal)
        raise PolicyError(
            f"the file does not read as plain arrays: {type(e).__name__}"
        ) from None


def resolve(path: str | Path) -> tuple[Path, str | None]:
    """The policy file ``path`` names and the SHA-256 it must have: a job's directory by its ``train.json``."""
    path = Path(path)
    if not path.is_dir():
        return path, None
    try:
        account = json.loads((path / "train.json").read_text(encoding="utf-8"))
        name, sha = account["policy"]["file"], account["policy"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        raise PolicyError(
            f"{path} is no training job's directory (no train.json that names a policy)"
        ) from None
    if not isinstance(name, str) or Path(name).name != name or not isinstance(sha, str):
        raise PolicyError(f"{path / 'train.json'}: policy names no file beside it")
    return path / name, sha


def load(path: str | Path, sha256: str | None = None, trust: bool = False) -> Policy:
    """The policy at ``path`` (a file or a job's directory); PolicyError when it is not loaded.
    ``info`` gains ``file`` and ``sha256``."""
    file, named = resolve(path)
    suffix = file.suffix.lower()
    if suffix in NEVER:
        raise PolicyError(
            f"{file.name}: a {suffix} policy is unpickled as it is loaded, which can run any code. It is not "
            "loaded here: train through rl.train (it exports), or export the policy to .onnx"
        )
    if suffix in CODE and not trust:
        raise PolicyError(
            f"{file.name}: a {suffix} policy is a program (TorchScript). It is loaded only for a file you "
            "trust as you would a script: say so with --trust, or export the policy to .onnx"
        )
    if suffix not in SAFE + CODE:
        raise PolicyError(f"{file.name}: a policy is one of {', '.join(SAFE + CODE)}")
    try:
        with open(file, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError as e:
        raise PolicyError(f"{file}: {e.strerror or e}") from None
    if len(data) > MAX_BYTES:
        raise PolicyError(f"{file.name} is over {MAX_BYTES} bytes")
    digest = hashlib.sha256(data).hexdigest()
    for want, who in ((named, "train.json"), (sha256, "--sha256")):
        if want is not None and digest != want.lower():
            raise PolicyError(
                f"{file.name} is not the file {who} names (SHA-256 {digest[:12]}, not {want[:12]})"
            )
    if suffix == ".npz":
        arrays = _arrays(data)
        policy = (
            MlpPolicy(arrays)
            if str(arrays.get("format")) == FORMAT
            else PpoPolicy(arrays)
        )
    elif suffix == ".onnx":
        policy = OnnxPolicy(data)
    else:
        policy = TorchScriptPolicy(data)
    policy.info.update({"file": str(file), "sha256": digest})
    return policy


def mlp_arrays(
    layers,
    *,
    kind,
    activation,
    output="linear",
    keys=None,
    norm=None,
    low=None,
    high=None,
) -> dict:
    """The arrays of a ``pi-mlp/1`` file: ``layers`` are ``(W, b)`` with ``x @ W + b``, ``norm`` is ``(mean, scale)``."""
    out = {
        "format": np.array(FORMAT),
        "spec": np.array(
            json.dumps(
                {"kind": kind, "activation": activation, "output": output, "obs": keys}
            )
        ),
    }
    for i, (w, b) in enumerate(layers, start=1):
        out[f"W{i}"], out[f"b{i}"] = (
            np.asarray(w, np.float64),
            np.asarray(b, np.float64),
        )
    if norm is not None:
        out["obs_mean"], out["obs_scale"] = (np.asarray(a, np.float64) for a in norm)
    if kind == "box":
        out["low"], out["high"] = (
            np.asarray(low, np.float64),
            np.asarray(high, np.float64),
        )
    return out


def finite(arrays: dict) -> str | None:
    """The first of a policy's arrays that holds a NaN or an infinity (its bounds are not looked at), or None."""
    for name, a in arrays.items():
        if (
            name not in ("low", "high")
            and a.dtype.kind == "f"
            and not np.all(np.isfinite(a))
        ):
            return f"the policy's {name}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("policy")
    ap.add_argument("--sha256", help="the SHA-256 the file must have")
    ap.add_argument(
        "--trust", action="store_true", help="also load TorchScript, which is a program"
    )
    args = ap.parse_args(argv)
    try:
        print(json.dumps(load(args.policy, args.sha256, args.trust).info))
    except PolicyError as e:
        print(f"rl.policy: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
