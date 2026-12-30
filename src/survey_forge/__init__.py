"""Survey Forge: synthetic survey paradata with controllable quality labels."""

from survey_forge.config import GenerationConfig
from survey_forge.generator import SurveyDataset, SurveyForge, generate_dataset

__version__ = "0.2.0"

__all__ = [
    "GenerationConfig",
    "SurveyDataset",
    "SurveyForge",
    "generate_dataset",
    "__version__",
]
