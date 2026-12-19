"""Text -> model -> schema -> validators, with a bounded repair loop.

Rejected output goes back to the model with the errors, at most `max_repairs` times. If it is still
wrong, the result is marked `needs_review` and carries the errors: no invalid object is ever returned
as if it were fine.
"""
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from .llm import JsonModel
from .tasks import Task

MAX_REPAIRS_LIMIT = 3
MAX_TEXT_CHARS = 2_000


@dataclass
class Attempt:
    raw: str
    schema_valid: bool
    errors: list[str]


@dataclass
class ExtractionResult:
    status: str  # "ok" or "needs_review"
    data: BaseModel | None
    attempts: list[Attempt]
    warnings: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return self.attempts[-1].errors


def _schema_errors(exc: ValidationError) -> list[str]:
    return [f"{'.'.join(map(str, e['loc'])) or 'output'}: {e['msg']}" for e in exc.errors()]


def _repair_message(text_block: str, attempt: Attempt) -> str:
    errors = "\n".join(f"- {e}" for e in attempt.errors)
    return (f"{text_block}\n\nYour previous answer was:\n{attempt.raw}\n\nIt was rejected:\n{errors}\n\n"
            "Return a corrected answer. Use only what the text states.")


def extract(text: str, task: Task, model: JsonModel, max_repairs: int = 2) -> ExtractionResult:
    if not 0 <= max_repairs <= MAX_REPAIRS_LIMIT:
        raise ValueError(f"max_repairs must be between 0 and {MAX_REPAIRS_LIMIT}")
    text = text.strip()
    if not 0 < len(text) <= MAX_TEXT_CHARS:
        raise ValueError(f"text must have 1 to {MAX_TEXT_CHARS} characters")

    text_block = f"<text>\n{text}\n</text>"
    message, attempts = text_block, []
    for _ in range(1 + max_repairs):
        raw = model.generate(task.prompt, message, task.schema)  # API errors propagate: they are not bad output
        try:
            data = task.schema.model_validate_json(raw)
        except ValidationError as exc:
            attempts.append(Attempt(raw, False, _schema_errors(exc)))
        else:
            attempts.append(Attempt(raw, True, task.validate(text, data)))
            if not attempts[-1].errors:
                return ExtractionResult("ok", data, attempts, task.warn(text, data))
        message = _repair_message(text_block, attempts[-1])
    return ExtractionResult("needs_review", None, attempts)
