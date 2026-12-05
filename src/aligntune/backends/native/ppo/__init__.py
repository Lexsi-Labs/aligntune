# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PPO trainer and config, copied from TRL 1.7.1 (trl/experimental/ppo/).

Kept here because upstream removed trl.experimental.ppo in TRL 1.13.0. This
file is TRL's trl/experimental/ppo/__init__.py with the value-head exports
removed: the value-head wrappers (modeling_value_head.py) are not copied,
since neither the trainer nor AlignTune uses them.

This sub-package still needs `trl` installed. The helpers that decide PPO's
numbers (get_reward, first_true_indices, selective_log_softmax) are copied in
`.utils`; the structural pieces (`_BaseTrainer`, `_BaseConfig` and eight
infrastructure helpers) are still imported from TRL (see the imports at the top
of ppo_trainer.py). The Apache-2.0 text for these files is in the LICENSE file
next to this one.
"""

from .ppo_config import PPOConfig
from .ppo_trainer import PPOTrainer

__all__ = ["PPOConfig", "PPOTrainer"]
