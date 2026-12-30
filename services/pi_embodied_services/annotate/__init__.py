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

"""Annotation of raw episodes (``infra/annotate``): where a recorded episode's subtasks end, by rules on its arrays
(:mod:`.segments`), and the pictures of the steps a model is asked about. packages/embodied/src/scripts/annotate.mjs
runs it and keeps the result as an ``annotations`` record; an episode's own files are only read."""
