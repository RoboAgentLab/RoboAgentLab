# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data admission (``infra/admit``): which recorded episodes may become training data, decided in stages and kept
as one decision per episode.

    python -m pi_embodied_services.admit sessions|trajectories|units <path>... [--out decisions.json]

Every exporter and trainer reads its episodes through the rules here (:mod:`.rules`), and the admit step
(:mod:`.pipeline`, packages/embodied/src/scripts/admit.mjs) writes what was decided as a ``dataset`` record:
every episode with ``kept`` or ``excluded``, the stage and provider that excluded it, and the reason.

Stages, in order (an episode a stage excluded is not looked at again):

- ``validity``: the item can be read as what it claims to be (a session with one result, a trajectory whose arrays
  hold the robot's spec, a unit-token rollout with its files);
- ``outcome``: the environment judged it a success (the default of 22 of the 61 catalogued works with an admission
  step); runs in which simulator ground truth was on offer, or that a person judged, and sessions no model planned
  are left out unless asked for;
- ``quality``: the unit-token contract of Show-Harness's check_dataset (finetuned/check_dataset.py, its code), and for
  continuous actions a joint-jump limit, a direction-reversal limit (the kinds of check open-evo-wam's action-quality
  filter makes; its 30 degrees is the jump's default, the reversal limit has no default) and the robot's own limits
  file (HALO's motion check has a limits check; here components/limits.py decides);
- ``hygiene``: no task instance an evaluation holds (Real2SimLab's export ``--against`` evaluation tasks,
  ActiveMoMa's and Robo-Harness_K1's held-out instances);
- ``selection``: a score threshold (Hermes_Embodied keeps total reward >= 0.5, SPARC a score >= 0.95) and a top share
  (InSight keeps the top 70% of successful demonstrations);
- ``dedup``: one episode per content digest.

The sessions and units sources need the standard library alone; trajectories and the motion checks need numpy.
Only the methods are the works'; none of their code is here but Show-Harness's check, which was in the tree already.
"""
