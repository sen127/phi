from typing import Protocol, runtime_checkable
from .models import PipelineContext, StageResult
from .enums import StageName

class StageDependencies:
    """Carries downstream dependencies, clients, or shared utilities to keep stages decoupled."""
    def __init__(self, provider=None, state_store=None, artifact_store=None, domain_profile=None):
        self.provider = provider
        self.state_store = state_store
        self.artifact_store = artifact_store
        self.curriculum_cache = {}
        self.evidence_cache = {}
        self.domain_profile = domain_profile

@runtime_checkable
class PipelineStage(Protocol):
    name: StageName
    
    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        """Execute the logic of the stage, updating context if needed, and returning a StageResult."""
        ...

class PipelineException(Exception):
    """Base exception for pipeline errors."""
    pass

class StageExecutionError(PipelineException):
    """Raised when a stage encounters a fatal execution issue."""
    pass
