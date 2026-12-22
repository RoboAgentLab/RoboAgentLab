"""Locked fingers can hit the puck and separate within a single command."""

from types import SimpleNamespace

from pi_embodied_services.robots.gym_bridge.manipulation import feedback


def test_impacts_use_the_same_substep_and_do_not_leak(monkeypatch):
    calls = []
    samples = iter([(2, 8), (5, 2), (0, 0)])

    def step(model, data):
        calls.append((model, data))

    def pads(model, data, lookup):
        assert lookup == {1: 0, 2: 1}
        return [{"force": value, "contacts": []} for value in next(samples)]

    model = SimpleNamespace(
        geom_bodyid=[0, 1, 2, 3], body=lambda name: SimpleNamespace(id=int(name))
    )
    api = SimpleNamespace(mj_step=step, other=object())
    data = SimpleNamespace(contact=[SimpleNamespace(geom1=1, geom2=3)])
    monkeypatch.setattr(feedback, "_mujoco_pads", pads)
    sensor = feedback.FingerImpact(api, model, (("1",), ("2",)))
    assert sensor.other is api.other
    sensor.mj_step(model, data, nstep=3)
    assert len(calls) == 3 and sensor.force == 10
    assert [pad["force"] for pad in sensor.pads] == [2, 8]
    sensor.reset()
    data.contact = [
        SimpleNamespace(geom1=1, geom2=2),
        SimpleNamespace(geom1=0, geom2=3),
    ]
    sensor.mj_step(model, data)
    assert len(calls) == 4 and sensor.force == 0
    assert [pad["force"] for pad in sensor.pads] == [0, 0]
