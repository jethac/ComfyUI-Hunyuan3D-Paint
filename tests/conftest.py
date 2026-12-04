"""Pytest bootstrap: put repo root and optional COMFYUI_ROOT on sys.path."""

import os
import sys

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_COMFYUI_ROOT = os.environ.get("COMFYUI_ROOT")
if _COMFYUI_ROOT and _COMFYUI_ROOT not in sys.path:
    sys.path.insert(0, _COMFYUI_ROOT)

from comfy.cli_args import args  # noqa: E402

if not torch.cuda.is_available():
    args.cpu = True
