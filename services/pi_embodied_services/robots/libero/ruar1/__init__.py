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
"""``--ruar1`` on LIBERO: RUA-R1's harness (RUA-Harness, RLinf/RPent ``robots/rl``): its prompt and its four tools.

``texts`` writes what the model reads (the prompt files in ``prompts/`` are RPent's, the tool schemas are published in
centimetres as RPent publishes them) and checks a call's arguments, ``geometry`` is the robot's base frame and the
surface measurements, ``harness`` records the observation steps and runs ``view_env``, ``segment``, ``back_project``
and ``execute_actions``, ``sim`` reads the simulator inside the env's worker, and ``bridge`` puts an episode behind the
env server's facade.

Ported from github.com/RLinf/RPent branch reproduce/rua-r1 @b732f22 (Copyright 2026 The RPent Authors, Apache License,
Version 2.0); each module names the files it came from and what pi-embodied changed.
"""
