import re

import pytest
from google.genai import _transformers, types
from pydantic import ValidationError

from eval.run_eval import load_contracts, load_queries
from src.auditor import MODE_PROMPTS
from src.config import ConfigurationError, Settings, load_settings
from src.corpus import load_corpus, normalize
from src.pii_redactor import redact_pii
from src.prompt_loader import PromptError, load_prompt
from src.schemas import ClauseCategory, LLMContractAuditResponse

VALID = {
    "has_unfair_clauses": False,
    "overall_risk": "FAIR",
    "risk_score": 0,
    "summary": "",
    "findings": [],
    "missing_protections": [],
}


# --- Schemas and settings ---


@pytest.mark.parametrize(
    "change",
    [{"risk_score": 101}, {"risk_score": -1}, {"overall_risk": "SAFE"}, {"findings": None}],
)
def test_invalid_responses_are_rejected(change):
    LLMContractAuditResponse.model_validate(VALID)
    with pytest.raises(ValidationError):
        LLMContractAuditResponse.model_validate(VALID | change)


def test_verified_is_hidden_from_the_llm_schema():
    assert "verified" not in str(LLMContractAuditResponse.model_json_schema())


def test_settings(monkeypatch):
    settings = load_settings()
    assert settings.gemini_embedding_model == "gemini-embedding-001"
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        settings.require_api_key()
    assert "secret-value" not in repr(Settings(gemini_api_key="secret-value"))
    assert Settings(temperature="").temperature is None
    monkeypatch.setenv("TOP_K", "zero")
    with pytest.raises(ConfigurationError, match="TOP_K") as error:
        load_settings()
    assert "zero" not in str(error.value)


# --- Prompts ---


def test_prompt_modes():
    baseline, rag = (load_prompt(MODE_PROMPTS[m]) for m in ("no_rag", "rag"))
    assert not baseline.uses_legal_context and not baseline.few_shot_examples
    assert rag.uses_legal_context and rag.few_shot_examples
    # The ablation is only fair if both modes share the task, categories and rules.
    shared = [p.system_instruction.split("## Citations")[0] for p in (baseline, rag)]
    assert shared[0] == shared[1]
    for category in ClauseCategory:
        assert f"- {category.value}:" in shared[0]


def test_baseline_prompt_leaks_no_law():
    rendered = load_prompt("baseline_no_rag").render_system()
    assert not re.search(r"Điều \d|Luật Nhà ở|Bộ luật|20\d\d", rendered)
    assert not [c.chunk_id for c in load_corpus() if c.chunk_id in rendered]


def test_rendering_leaves_placeholders_inside_a_contract_alone():
    prompt = load_prompt("rag_grounded")
    rendered = prompt.render_user("giá {legal_context} {x} \\1", "[ID] luật")
    assert "giá {legal_context} {x} \\1" in rendered
    assert rendered.count("[ID] luật") == 1


def test_few_shot_example_is_consistent():
    prompt = load_prompt("rag_grounded")
    chunks = {c.chunk_id: c.article_ref for c in load_corpus()}
    for example in prompt.few_shot_examples:
        for finding in example.response.findings:
            assert finding.clause_quote in example.contract
            for citation in finding.citations:
                assert chunks[citation.chunk_id] == citation.article_ref
                assert f"[{citation.chunk_id}] {citation.article_ref}" in example.legal_context
    assert "verified" not in prompt.render_system()


@pytest.mark.parametrize("name", ["../secrets", "..\\secrets", "a/b", "C:x", "rag.yaml", ""])
def test_path_traversal_is_rejected(name):
    with pytest.raises(PromptError, match="Invalid prompt version name"):
        load_prompt(name)


def test_broken_prompt_files(tmp_path):
    with pytest.raises(PromptError, match="not found"):
        load_prompt("missing", tmp_path)
    (tmp_path / "bad.yaml").write_text("version: [", encoding="utf-8")
    (tmp_path / "other.yaml").write_text(
        "version: x\ndescription: d\nuses_legal_context: true\nsystem_instruction: s\n"
        "user_template: '{contract}'\n",
        encoding="utf-8",
    )
    for name in ("bad", "other"):
        with pytest.raises(PromptError, match="Invalid prompt file"):
            load_prompt(name, tmp_path)


# --- Evaluation data ---


def shingles(text, size=6):
    words = re.findall(r"\w+", normalize(text))
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def test_no_data_leakage_from_prompts():
    """No six-word sequence of a prompt example appears in an evaluated contract or query."""
    evaluated = [c.text for c in load_contracts()] + [q.query for q in load_queries()]
    seen = set().union(*(shingles(text) for text in evaluated))
    for version in MODE_PROMPTS.values():
        for example in load_prompt(version).few_shot_examples:
            assert not shingles(example.contract) & seen


def test_queries_do_not_copy_the_corpus():
    corpus = set().union(*(shingles(c.text + ". " + ". ".join(c.keywords)) for c in load_corpus()))
    assert not [q.id for q in load_queries() if shingles(q.query) & corpus]


def test_contracts_dataset():
    cases = load_contracts()
    chunk_ids = {c.chunk_id for c in load_corpus()}
    assert len(cases) == 30
    assert len({c.id for c in cases}) == len({c.text for c in cases}) == 30
    risky = [c for c in cases if c.expected_has_risk]
    assert len(risky) == 22
    for case in cases:
        assert 120 <= len(case.text.split()) <= 260, case.id
        assert set(case.expected_chunk_ids) <= chunk_ids, case.id
        size = len(case.expected_categories)
        assert 1 <= size <= 3 if case.expected_has_risk else size == 0, case.id
        assert bool(case.expected_chunk_ids) == case.expected_has_risk, case.id
        assert redact_pii(case.text)[1].total == 0, case.id  # placeholders only
    covered = {category for c in risky for category in c.expected_categories}
    assert covered == set(ClauseCategory) - {ClauseCategory.VALID_STANDARD_CLAUSE}


def test_retrieval_queries():
    queries = load_queries()
    chunk_ids = {c.chunk_id for c in load_corpus()}
    assert len(queries) == len({q.query for q in queries}) == 25
    assert all(set(q.expected_chunk_ids) <= chunk_ids for q in queries)


def test_sdk_accepts_the_response_schema():
    from google import genai

    client = genai.Client(api_key="test")
    schema = _transformers.t_schema(client._api_client, LLMContractAuditResponse)
    assert isinstance(schema, types.Schema)
    assert set(schema.properties) == set(LLMContractAuditResponse.model_fields)
