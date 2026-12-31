from lmms_engine.mapping_func import register_model

from .configuration_minicpmo import MiniCPMOConfig as MiniCPMO55Config
from .minicpmo55_for_training import MiniCPMO55ForTraining
from .modeling_minicpmo import MiniCPMO
from .processing_minicpmo import MiniCPMOProcessor

register_model(
    model_type="minicpmo55",
    model_config=MiniCPMO55Config,
    model_class=MiniCPMO55ForTraining,
    model_general_type="causal_lm",
)

__all__ = [
    "MiniCPMO55Config",
    "MiniCPMO55ForTraining",
    "MiniCPMO",
    "MiniCPMOProcessor",
]
