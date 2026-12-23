"""Clean-room implementation of Sony DSEE Ultimate (DRX/SRDN + DSX v2/libnn)."""

from .backends import AcceleratorInfo, detect_accelerators, select_backend
from .drx_srdn import DrxSrdnEngine, SrdnWeights, load_drangepara_file
from .dsx_v2 import DseeConfig, DseeUltimatePipeline
from .libnn import DsxParamContainer, SequentialModel, load_dsx_param_file
from .weight_selector import (
    ALL_DRANGEPARA_FILES,
    WeightSelection,
    resolve_weights,
    select_cutoff_band,
    select_drangepara_filename,
)

__all__ = [
    "AcceleratorInfo",
    "detect_accelerators",
    "select_backend",
    "DsxParamContainer",
    "SequentialModel",
    "load_dsx_param_file",
    "DrxSrdnEngine",
    "SrdnWeights",
    "load_drangepara_file",
    "DseeConfig",
    "DseeUltimatePipeline",
    "ALL_DRANGEPARA_FILES",
    "WeightSelection",
    "resolve_weights",
    "select_cutoff_band",
    "select_drangepara_filename",
]
