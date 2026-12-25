"""Loads and validates versioned YAML prompts."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.config import PROJECT_ROOT
from src.schemas import LLMContractAuditResponse

PROMPTS_DIR = PROJECT_ROOT / "prompts"
# Set by citation_verifier only, so the model should not see it in the examples either.
_VERIFIED_FIELD = {"findings": {"__all__": {"citations": {"__all__": {"verified"}}}}}


class PromptError(Exception):
    """A prompt file is missing or invalid."""


class FewShotExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    legal_context: str = Field(min_length=1)
    contract: str = Field(min_length=1)
    response: LLMContractAuditResponse


class PromptTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    description: str
    uses_legal_context: bool
    system_instruction: str = Field(min_length=1)
    user_template: str
    few_shot_examples: list[FewShotExample] = []

    @model_validator(mode="after")
    def _placeholders_match_mode(self) -> "PromptTemplate":
        if "{contract}" not in self.user_template:
            raise ValueError("user_template must contain {contract}")
        if ("{legal_context}" in self.user_template) != self.uses_legal_context:
            raise ValueError("{legal_context} must be present exactly when uses_legal_context")
        return self

    def render_system(self) -> str:
        parts = [self.system_instruction.strip()]
        for number, example in enumerate(self.few_shot_examples, start=1):
            request = self.render_user(example.contract.strip(), example.legal_context.strip())
            answer = example.response.model_dump_json(exclude=_VERIFIED_FIELD)
            parts.append(f"## Example {number}\n{request}\n\nResponse:\n{answer}")
        return "\n\n".join(parts)

    def render_user(self, contract: str, legal_context: str = "") -> str:
        # A single pass, so placeholders or braces inside a contract are left alone.
        values = {"{contract}": contract, "{legal_context}": legal_context}
        return re.sub(
            r"\{contract\}|\{legal_context\}", lambda m: values[m[0]], self.user_template
        ).strip()


def load_prompt(version: str, prompts_dir: Path = PROMPTS_DIR) -> PromptTemplate:
    # The name pattern excludes separators and dots, so it cannot leave prompts_dir.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", version):
        raise PromptError(f"Invalid prompt version name: {version!r}")
    path = prompts_dir / f"{version}.yaml"
    try:
        prompt = PromptTemplate.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise PromptError(f"Prompt file not found: {path}") from None
    except (yaml.YAMLError, UnicodeDecodeError, ValidationError) as exc:
        raise PromptError(f"Invalid prompt file {path}: {exc}") from exc
    if prompt.version != version:
        raise PromptError(f"{path} declares version {prompt.version!r}, expected {version!r}")
    return prompt
