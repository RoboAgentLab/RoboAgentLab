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

"""Adapters: an environment class that is not a gym environment, wrapped so the gym bridge can serve it.

``--env pi_embodied_services.robots.gym_bridge.adapters.<module>:make`` (the bridge's ``module:callable`` form)
returns an :class:`~.base.EnvAdapter`. :mod:`.base` holds what every adapter shares.
"""

from pi_embodied_services.robots.gym_bridge.adapters.base import (
    Box,
    EnvAdapter,
    flatten,
    named,
)

__all__ = ["Box", "EnvAdapter", "flatten", "named"]
