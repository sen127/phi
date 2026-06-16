import dataclasses
from typing import Dict, Any
from .models import StageResult

def serialize_result(result: StageResult) -> Dict[str, Any]:
    """Serialize StageResult to a dictionary for logging or debugging."""
    res_dict = dataclasses.asdict(result)
    res_dict["stage"] = result.stage.value
    res_dict["status"] = result.status.value
    if result.failure_category:
        res_dict["failure_category"] = result.failure_category.value
    if result.next_stage_hint:
        res_dict["next_stage_hint"] = result.next_stage_hint.value
    return res_dict
