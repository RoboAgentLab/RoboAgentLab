"""A recording becomes a scene of meshes (``infra/real2sim``). ``python -m pi_embodied_services.scenes.real2sim`` runs all of it.

What it starts from: ``capture`` states what a recording is, ``things`` what it is asked for, and ``holds`` when a gripper had
something in it. Then, stage by stage (``cli`` runs them, ``kept`` keeps what each made):

- ``outlines``: whose each pixel is, by SAM 3 (``segment``), starting from ``guess``; ``labels`` holds the answer.
- ``shapes``: the meshes each thing may have, by SAM 3D Objects, from the pictures ``cutouts`` picks.
- ``place``: size, place and shape by one fit over all pictures (``fit``, ``render``), on the board ``ground`` finds.
- ``track``: which gripper had what, and where it went.
- ``collide``: convex pieces for each thing.
- ``surroundings``: the rest of the room (``grid``, ``votes``, ``flats``).
- ``scene``: colours (``skin``, ``paint``), asset records (``record``) and the spec, at rest (``stand``).
- ``verify``: the recorded grippers go through the scene once more.
"""
