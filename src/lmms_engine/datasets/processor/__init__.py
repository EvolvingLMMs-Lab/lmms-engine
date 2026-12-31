from lmms_engine.utils.import_utils import is_transformers_version_greater_or_equal_to

from .aero_processor import AeroDataProcessor
from .aero_realtime_processor import AeroRealtimeDataProcessor
from .bagel_processor import BagelDataProcessor
from .base_qwen2_5_processor import BaseQwen2_5_DataProcessor
from .config import ProcessorConfig
from .llava_onevision2_processor import LlavaOnevision2DataProcessor
from .minicpmo_processor import MiniCPMODataProcessor

if is_transformers_version_greater_or_equal_to("5.20.0"):
    from .minicpmo55_processor import MiniCPMO55DataProcessor

from .llava_processor import LLaVADataProcessor
from .llava_video_processor import LLaVAVideoDataProcessor
from .nanovlm_processor import NanovlmDataProcessor
from .pure_text_processor import PureTextDataProcessor
from .qwen2_5_omni_processor import Qwen2_5OmniDataProcessor
from .qwen2_5_vl_processor import Qwen2_5_VLDataProcessor
from .qwen2_processor import Qwen2DataProcessor
from .qwen2_vl_processor import Qwen2VLDataProcessor
from .qwen3_omni_moe_processor import Qwen3OmniMoeDataProcessor
from .qwen3_vl_processor import Qwen3_VLDataProcessor
from .rae_processor import RaeSiglipDataProcessor
from .sit_processor import SitDataProcessor
from .wanvideo_processor import WanVideoDataProcessor

__all__ = [
    "ProcessorConfig",
    "AeroDataProcessor",
    "AeroRealtimeDataProcessor",
    "BaseQwen2_5_DataProcessor",
    "LLaVADataProcessor",
    "LLaVAVideoDataProcessor",
    "NanovlmDataProcessor",
    "Qwen2_5OmniDataProcessor",
    "Qwen3OmniMoeDataProcessor",
    "Qwen2_5_VLDataProcessor",
    "Qwen2VLDataProcessor",
    "WanVideoDataProcessor",
    "PureTextDataProcessor",
    "Qwen2DataProcessor",
    "BagelDataProcessor",
    "RaeSiglipDataProcessor",
    "SitDataProcessor",
    "Qwen3_VLDataProcessor",
    "LlavaOnevision2DataProcessor",
    "MiniCPMODataProcessor",
]

if is_transformers_version_greater_or_equal_to("5.20.0"):
    __all__.append("MiniCPMO55DataProcessor")
