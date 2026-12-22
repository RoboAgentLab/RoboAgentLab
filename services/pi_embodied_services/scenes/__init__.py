"""Scenes and articulated assets from a spec (``infra/gen_scene``, ``infra/gen_asset``): a validated JSON
spec of primitive bodies, compiled to MJCF, audited in MuJoCo, and loaded by a gymnasium environment.

``spec``, ``asset_spec`` and ``compile`` need the standard library only; ``audit`` and
``asset_check`` need MuJoCo, and ``env`` (``PiScene-v0``, registered when that module is imported)
MuJoCo and gymnasium. ``gen`` is the job of one scene, ``gen_asset`` of one asset.
"""
