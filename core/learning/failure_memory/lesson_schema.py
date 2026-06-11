from dataclasses import dataclass, asdict
from typing import List, Optional

@dataclass
class FailureLesson:
    lesson_id: str
    source_run: str
    benchmark: str
    failure_type: str
    pattern: str
    recommended_fix: str
    safe_to_apply_as_prompt_memory: bool
    safe_to_apply_as_training_example: bool
    risk: str # low|medium|high
    example_question_ids: List[str]
    do_not_memorize_answers: bool = True

    def to_dict(self):
        return asdict(self)
