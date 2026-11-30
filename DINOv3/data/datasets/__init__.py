from utils.registry import Registry

DATASET_REGISTRY = Registry("DATASET")
DATASET_REGISTRY.__doc__ = """Registry for datasets (name -> class)."""

# Urban Elements ReID datasets
from .UrbanElementsReID import UrbanElementsReID, UrbanElementsReID_val
from .UrbanElementsReID_test import UrbanElementsReID_test
from .UrbAM_ReID import UrbAM_ReID, UrbAM_ReID_test

__all__ = [k for k in globals().keys() if "builtin" not in k and not k.startswith("_")]
