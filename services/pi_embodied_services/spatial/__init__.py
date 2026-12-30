# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""What an episode's camera views say of the space around the robot, kept from view to view (pi's ``--spatial``):

- ``voxels.py``: free, occupied and unknown space, with colour and labels (``obs/map``, ``mem/map``);
- ``objects.py``: the objects the detector found, their relations and their tracks (``obs/scene_graph``,
  ``obs/tracker``);
- ``registration.py``: the 6-D pose of a known shape in one view (``obs/pose6d``);
- ``points.py``: points followed from view to view (``obs/tracker``);
- ``service.py``: the ``env.*`` primitives over an env server's cameras.

All of it is read off camera images, depth and calibration, whatever renders them. No function here takes the
simulator's own poses, names or segmentation; the ground-truth graph is ``robots/nav_sim/scene_graph.py``.
"""
