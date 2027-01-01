# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Dory2.0 (``model_type="dory2"``) for Hugging Face transformers, vendored from NVIDIA-NeMo/Automodel (Apache-2.0).

See ``PATCH_NOTES.md`` for what differs from upstream. ``register`` adds the config and model classes to the Auto classes
when the installed transformers has no ``dory2`` of its own.
"""

from .config import Dory2Config
from .model import Dory2Cache, Dory2ForCausalLM, Dory2Model, Dory2PreTrainedModel

__all__ = ["Dory2Cache", "Dory2Config", "Dory2ForCausalLM", "Dory2Model", "Dory2PreTrainedModel"]
