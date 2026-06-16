from typing import Dict, Type
from .enums import StageName
from .stage import PipelineStage

_registry: Dict[StageName, Type[PipelineStage]] = {}

def register_stage(name: StageName):
    """Decorator to register a PipelineStage class under a StageName."""
    def decorator(cls: Type[PipelineStage]):
        _registry[name] = cls
        return cls
    return decorator

def get_stage_class(name: StageName) -> Type[PipelineStage]:
    """Retrieve the registered stage class for a given StageName."""
    if name not in _registry:
        raise KeyError(f"Stage '{name.value}' is not registered in the pipeline stage registry.")
    return _registry[name]

def list_registered_stages() -> Dict[StageName, Type[PipelineStage]]:
    """Return all registered stage mappings."""
    return dict(_registry)
