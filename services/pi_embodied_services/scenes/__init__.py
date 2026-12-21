"""Scenes from a spec (``infra/gen_scene``): a validated JSON spec of primitive bodies, compiled to
MJCF, audited in MuJoCo, and loaded by a gymnasium environment.

``spec`` and ``compile`` need the standard library only; ``audit`` needs MuJoCo, and ``env``
(``PiScene-v0``, registered when that module is imported) MuJoCo and gymnasium.
"""
