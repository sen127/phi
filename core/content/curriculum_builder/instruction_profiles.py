from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class InstructionProfile:
    profile_id: str
    version: str
    description: str
    requirements: List[str] = field(default_factory=list)
    extends: Optional[str] = None
    content_hash: str = ""

@dataclass
class SemanticCriticProfile:
    profile_id: str
    version: str
    description: str
    dimensions: Dict[str, str] = field(default_factory=dict)
    content_hash: str = ""
