# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""EverScene: a streaming (frame-block-causal) VGGT-Omega and a dynamic-Gaussian NVS head
that together maintain a 4D memory of the scene."""

from .models import VGGTOmega

__version__ = "0.0.1"

__all__ = ["VGGTOmega", "__version__"]
