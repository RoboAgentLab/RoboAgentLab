"""Scenes and articulated assets from a spec (``infra/gen_scene``, ``infra/gen_asset``): a validated JSON
spec of primitive bodies, compiled to MJCF, audited in MuJoCo, and loaded by a gymnasium environment. And a
scene of meshes from a recording (``infra/real2sim``).

``spec``, ``asset_spec`` and ``compile`` need the standard library only; ``audit`` and
``asset_check`` need MuJoCo, and ``env`` (``PiScene-v0``, registered when that module is imported)
MuJoCo and gymnasium. ``gen`` is the job of one scene, ``gen_asset`` of one asset.

``real2sim`` makes a spec and its assets of a recording: posed pictures with depth, and the tracks of the grippers
that moved the things in them. Its own docstring names its stages.

What a scene is made of comes from ``asset_import`` (URDF, MJCF), ``mesh_import`` (GLB, OBJ, STL), ``library`` (an index over
a folder of assets the operator has) and ``generated`` (a mesh made by a model the operator runs), each a job that fills the
asset store. ``picture`` and ``skin`` are its textures, ``rooms`` its floor plan, and ``export`` writes it as USD or SDF.
"""
