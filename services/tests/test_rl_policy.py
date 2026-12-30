"""Policy files (rl/policy.py) and their server (components/rl_policy_server.py)."""

import hashlib
import json
import pickle
import zipfile

import numpy as np
import pytest

from pi_embodied_services.components.rl_policy_server import RlPolicyFacade
from pi_embodied_services.rl import policy, ppo


class Bomb:
    """An object that runs code as it is unpickled."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return (open, (self.path, "w"))


def mlp(path, **over):
    layers = [(np.eye(2), np.zeros(2)), (np.array([[1.0], [2.0]]), np.array([0.5]))]
    arrays = policy.mlp_arrays(
        layers,
        **{"kind": "box", "activation": "relu", "low": [-4], "high": [4], **over},
    )
    np.savez(path, **arrays)
    return arrays


def test_a_network_acts_as_its_layers_normalisation_and_output_say(tmp_path):
    f = tmp_path / "p.npz"
    mlp(f)
    p = policy.load(f)
    assert p.act([1.0, -3.0]).tolist() == [1.5]
    assert p.act([1.0, 3.0]).tolist() == [4.0], "clipped to the bounds"
    assert p.act({"obs": np.array([1.0, -3.0])}).tolist() == [1.5], (
        "the bridge's one-entry dict"
    )
    mlp(f, output="tanh", low=[0], high=[2])
    assert policy.load(f).act([0.0, 0.0])[0] == pytest.approx(1 + np.tanh(0.5))
    mlp(f, norm=([1.0, 0.0], [2.0, 1.0]))
    assert policy.load(f).act([3.0, 0.0]).tolist() == [1.5]
    mlp(f, keys={"b": 1, "a": 1})
    p = policy.load(f)
    assert p.act({"a": [9.0], "b": [1.0], "more": [0.0]}).tolist() == [4.0]
    assert p.act({"a": [-9.0], "b": [1.0]}).tolist() == [1.5], (
        "by the policy's own key order"
    )
    for obs, why in (
        ([1.0, 2.0], "needs a dict"),
        ({"a": [1.0]}, "has no b"),
        ({"a": [1, 2], "b": [1]}, "a is 2 numbers"),
    ):
        with pytest.raises(policy.PolicyError, match=why):
            p.act(obs)
    layers = [(np.array([[1.0, -1.0]]), np.zeros(2))]
    np.savez(f, **policy.mlp_arrays(layers, kind="discrete", activation="tanh"))
    p = policy.load(f)
    assert (p.act([2.0]), p.act([-2.0])) == (0, 1) and p.info["act_dim"] == 2


def test_the_reference_trainers_file_is_read_as_it_acts(tmp_path):
    import gymnasium

    env = gymnasium.make("CartPole-v1")
    trained, _ = ppo.train(env, ppo.Config(steps=64, rollout=64, epochs=1), 0)
    f = tmp_path / "policy.npz"
    np.savez(f, **trained)
    p = policy.load(f)
    obs = env.reset(seed=1)[0]
    assert p.info["format"] == "ppo-numpy" and p.act(obs) == ppo.act(trained, obs)
    with pytest.raises(
        policy.PolicyError, match="the observation is 3 numbers, the policy reads 4"
    ):
        p.act(obs[:3])


def test_a_jobs_directory_names_its_policy_by_digest(tmp_path):
    mlp(tmp_path / "policy.npz")
    sha = hashlib.sha256((tmp_path / "policy.npz").read_bytes()).hexdigest()
    with pytest.raises(policy.PolicyError, match="no training job's directory"):
        policy.load(tmp_path)
    account = {"policy": {"file": "policy.npz", "sha256": sha}}
    (tmp_path / "train.json").write_text(json.dumps(account))
    assert policy.load(tmp_path, sha.upper()).info["sha256"] == sha
    with pytest.raises(policy.PolicyError, match="not the file --sha256 names"):
        policy.load(tmp_path, "0" * 64)
    mlp(tmp_path / "policy.npz", low=[-5])
    with pytest.raises(policy.PolicyError, match="not the file train.json names"):
        policy.load(tmp_path)
    account["policy"]["file"] = "../policy.npz"
    (tmp_path / "train.json").write_text(json.dumps(account))
    with pytest.raises(policy.PolicyError, match="names no file beside it"):
        policy.load(tmp_path)


def test_nothing_that_runs_code_is_loaded(tmp_path):
    ran = tmp_path / "ran"
    # numpy's own object arrays are pickles.
    f = tmp_path / "p.npz"
    np.savez(
        f, format=np.array(policy.FORMAT), spec=np.array([Bomb(ran)], dtype=object)
    )
    with pytest.raises(policy.PolicyError, match="does not read as plain arrays"):
        policy.load(f)
    # Pickles by any name, also when the operator trusts the file.
    for name in ("model.zip", "model.pkl", "model_100.pth", "last.ckpt"):
        (tmp_path / name).write_bytes(pickle.dumps(Bomb(ran)))
        for trust in (False, True):
            with pytest.raises(policy.PolicyError, match="unpickled as it is loaded"):
                policy.load(tmp_path / name, trust=trust)
    (tmp_path / "policy.pt").write_bytes(pickle.dumps(Bomb(ran)))
    with pytest.raises(policy.PolicyError, match="is a program .TorchScript.*--trust"):
        policy.load(tmp_path / "policy.pt")
    (tmp_path / "policy.bin").write_bytes(b"x")
    with pytest.raises(policy.PolicyError, match="a policy is one of .npz, .onnx"):
        policy.load(tmp_path / "policy.bin")
    assert not ran.exists()


def test_a_trusted_torchscript_policy_runs_and_a_pickle_under_its_name_does_not(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    script = getattr(torch.jit, "script", None)
    if script is None:
        # torch 2.16 keeps the code without its public names: the runner says so, and is tried on it here.
        (tmp_path / "p.pt").write_bytes(b"x")
        with pytest.raises(policy.PolicyError, match="no longer loads TorchScript"):
            policy.load(tmp_path / "p.pt", trust=True)
        from torch.jit._script import script
        from torch.jit._serialization import load

        monkeypatch.setattr(torch.jit, "load", load, raising=False)
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)
    )
    script(net).save(str(tmp_path / "p.pt"))
    p = policy.load(tmp_path / "p.pt", trust=True)
    want = net(torch.tensor([[0.1, 0.2]])).item()
    assert p.act([0.1, 0.2])[0] == pytest.approx(want) and p.info["obs_dim"] == 2
    ran = tmp_path / "ran"
    torch.save(Bomb(ran), tmp_path / "ckpt.pt")
    with pytest.raises(policy.PolicyError, match="no TorchScript module"):
        policy.load(tmp_path / "ckpt.pt", trust=True)
    assert not ran.exists()


def test_an_onnx_graph_runs_from_memory(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    def save(name, external=False, dims=("batch", 2)):
        w = numpy_helper.from_array(np.array([[1.0], [2.0]], np.float32), "w")
        if external:
            w.ClearField("raw_data")
            w.data_location = TensorProto.EXTERNAL
            w.external_data.add(key="location", value="weights.bin")
            (tmp_path / "weights.bin").write_bytes(
                np.array([1.0, 2.0], np.float32).tobytes()
            )
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["obs", "w"], ["actions"])], "g",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, dims)],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 1])], [w],
        )  # fmt: skip
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )
        (tmp_path / name).write_bytes(model.SerializeToString())
        return tmp_path / name

    p = policy.load(save("p.onnx"))
    assert p.act([1.0, 2.0]).tolist() == [5.0] and p.info["act_dim"] == 1
    with pytest.raises(policy.PolicyError, match="does not load the graph"):
        policy.load(save("e.onnx", external=True))
    with pytest.raises(policy.PolicyError, match="does not state how many numbers"):
        policy.load(save("d.onnx", dims=("batch", "n")))
    assert onnx is not None


def test_a_file_whose_arrays_do_not_fit_or_that_unpacks_too_large_is_refused(
    tmp_path, monkeypatch
):
    f = tmp_path / "p.npz"
    good = mlp(f)
    for change, why in (
        ({"W2": np.ones((3, 1))}, "layer 2 does not follow"),
        ({"b1": np.ones(3)}, "b1 is"),
        ({"W1": np.full((2, 2), np.nan)}, "W1 is not finite"),
        ({"spec": np.array("{}")}, "its spec does not read"),
        (
            {"obs_mean": np.zeros(2), "obs_scale": np.zeros(2)},
            "obs_scale is not positive",
        ),
        ({"low": np.array([np.nan])}, "low is not a number"),
    ):
        np.savez(f, **{**good, **change})
        with pytest.raises(policy.PolicyError, match=why):
            policy.load(f)
    np.savez(f, weights=np.zeros(3))
    with pytest.raises(policy.PolicyError, match="no 1-d array of numbers obs_mean"):
        policy.load(f)
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("W1.npy", b"\0" * 100_000)
    monkeypatch.setattr(policy, "MAX_BYTES", 50_000)
    with pytest.raises(policy.PolicyError, match="unpacks to 100000 bytes"):
        policy.load(f)


def test_the_server_answers_as_the_lerobot_one_does(tmp_path):
    f = tmp_path / "p.npz"
    mlp(f)
    p = policy.load(f)
    s = RlPolicyFacade(p, model="p")
    info = s.info()
    assert info["revision"] == p.info["sha256"] and info["action"] == {"shape": [1]}
    assert s.check({"obs": [1.0, 2.0]}) == {
        "ok": True,
        "problems": [],
        "provided": {"obs": [2]},
    }
    assert s.check({"obs": [1.0]})["problems"] == [
        "the policy reads 2 numbers, the observation has 1"
    ]
    assert "one array" in s.check({"a": [1.0], "b": [1.0]})["problems"][0]
    assert s.select_action({"obs": [1.0, -3.0]}, "a task").tolist() == [1.5]
    np.savez(
        f,
        **policy.mlp_arrays(
            [(np.eye(3), np.zeros(3))], kind="discrete", activation="tanh"
        ),
    )
    s = RlPolicyFacade(policy.load(f), model="p")
    assert s.info()["action"] == {"shape": [1]} and s.select_action(
        {"obs": [0, 0, 5.0]}
    ).tolist() == [2.0]
