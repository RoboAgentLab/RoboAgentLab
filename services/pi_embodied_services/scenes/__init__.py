"""Scenes and articulated assets from a spec (``infra/gen_scene``, ``infra/gen_asset``): a validated JSON
spec of primitive bodies, compiled to MJCF, audited in MuJoCo, and loaded by a gymnasium environment. And a
spec from posed depth views (``infra/real2sim``).

``spec``, ``asset_spec`` and ``compile`` need the standard library only; ``audit`` and
``asset_check`` need MuJoCo, and ``env`` (``PiScene-v0``, registered when that module is imported)
MuJoCo and gymnasium. ``gen`` is the job of one scene, ``gen_asset`` of one asset.

``views`` reads and writes a file of posed depth views, ``capture`` takes one of a MuJoCo scene (it needs
MuJoCo), and ``reconstruct`` is the job that makes a spec of one, by ``sight``, ``fit`` and ``rays``,
which need numpy only.
"""
