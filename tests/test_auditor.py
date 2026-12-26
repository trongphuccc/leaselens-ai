"""Auditor and GeminiClient tests. HTTP goes through a mock transport."""

import json

import httpx2
import pytest
from google import genai
from google.genai import types

from src.auditor import MAX_CONTRACT_CHARS, InputValidationError, LeaseAuditor, split_clauses
from src.config import Settings
from src.corpus import load_corpus
from src.llm_client import (
    GeminiClient,
    LLMClientError,
    LLMResponseError,
    LLMResult,
    LLMUnavailableError,
)
from src.retriever import HashingEmbedder, HybridRetriever
from src.schemas import DISCLAIMER, LLMContractAuditResponse

CORPUS = load_corpus()
CONTRACT = """Bên A (Bên cho thuê): Ông Nguyễn Văn Mẫu, CCCD: 079012345678, ĐT 0912345678
Điều 1. Giá thuê 3.500.000 đồng/tháng.
Điều 2. Bên thuê không được đăng ký tạm trú tại phòng trọ. Thắc mắc gọi 0912345678."""
RESPONSE = {
    "has_unfair_clauses": True,
    "overall_risk": "HIGH_RISK",
    "risk_score": 70,
    "summary": "Có điều khoản cấm đăng ký tạm trú.",
    "findings": [
        {
            "category": "RESIDENCE_REGISTRATION_BAN",
            "severity": "high",
            "clause_quote": "Bên thuê không được đăng ký tạm trú tại phòng trọ.",
            "explanation": "Đăng ký tạm trú là nghĩa vụ theo luật.",
            "suggested_revision": "Bên A hỗ trợ Bên B đăng ký tạm trú.",
            "citations": [
                {
                    "chunk_id": "LCT2020_D27_K1",
                    "article_ref": "Khoản 1 Điều 27 Luật Cư trú 2020",
                    "relevance_note": "Nêu nghĩa vụ đăng ký.",
                },
                {
                    "chunk_id": None,
                    "article_ref": "Điều 30 Luật Cư trú 2006",
                    "relevance_note": "Luật cũ.",
                    "verified": True,
                },
            ],
        }
    ],
    "missing_protections": ["Biên bản bàn giao"],
}


class FakeLLMClient:
    def __init__(self):
        self.calls = []

    def generate(self, system_instruction, user_text):
        self.calls.append((system_instruction, user_text))
        response = LLMContractAuditResponse.model_validate(RESPONSE)
        return LLMResult(response, "fake-model", 42.0, input_tokens=10, output_tokens=5)


class RecordingEmbedder(HashingEmbedder):
    def __init__(self):
        self.queries = []

    def embed(self, texts, task, persist=False):
        if task == "RETRIEVAL_QUERY":
            self.queries += texts
        return super().embed(texts, task, persist)


# --- LeaseAuditor ---


def test_rag_audit():
    client = FakeLLMClient()
    result = LeaseAuditor(
        client, CORPUS, "rag", HybridRetriever(CORPUS, HashingEmbedder()), top_k=6
    ).audit(CONTRACT)
    _, user_text = client.calls[0]
    assert len(result.retrieved_chunks) == 6
    for chunk in result.retrieved_chunks:
        assert f"[{chunk.chunk_id}] {chunk.article_ref}\n{chunk.text}" in user_text
    assert [c.verified for c in result.findings[0].citations] == [True, False]
    assert (result.citation_verification_summary.verified, result.mode) == (1, "rag")
    assert (result.prompt_version, result.model_name) == ("rag_grounded", "fake-model")
    assert (result.latency_ms, result.input_tokens, result.output_tokens) == (42.0, 10, 5)
    assert result.disclaimer == DISCLAIMER


def test_no_rag_audit_sends_no_law():
    client = FakeLLMClient()
    result = LeaseAuditor(client, CORPUS, "no_rag").audit(CONTRACT)
    sent = "".join(client.calls[0])
    assert not [c.chunk_id for c in CORPUS if c.chunk_id in sent or c.text in sent]
    assert result.retrieved_chunks == []
    assert result.prompt_version == "baseline_no_rag"
    assert [c.chunk_id for c in result.findings[0].citations] == [None, None]
    assert [c.verified for c in result.findings[0].citations] == [True, False]


@pytest.mark.parametrize("mode", ["no_rag", "rag"])
def test_pii_never_reaches_the_llm_or_the_embedder(mode):
    client, embedder = FakeLLMClient(), RecordingEmbedder()
    result = LeaseAuditor(client, CORPUS, mode, HybridRetriever(CORPUS, embedder)).audit(CONTRACT)
    sent = "".join(client.calls[0]) + "".join(embedder.queries)
    for value in ("Nguyễn Văn Mẫu", "079012345678", "0912345678"):
        assert value not in sent
        assert value not in result.model_dump_json()
    assert "[NAME_1], CCCD: [CCCD_1], ĐT [PHONE_1]" in result.redacted_text
    assert "3.500.000 đồng" in sent
    assert result.pii_redacted_counts == {"CCCD": 1, "PHONE": 2, "NAME": 1}
    assert bool(embedder.queries) == (mode == "rag")


def test_invalid_input_and_configuration():
    auditor = LeaseAuditor(FakeLLMClient(), CORPUS, "no_rag")
    for text in ("", "  \n", None, "a" * (MAX_CONTRACT_CHARS + 1)):
        with pytest.raises(InputValidationError):
            auditor.audit(text)
    with pytest.raises(ValueError, match="needs a retriever"):
        LeaseAuditor(FakeLLMClient(), CORPUS, "rag")
    with pytest.raises(ValueError, match="Unknown audit mode"):
        LeaseAuditor(FakeLLMClient(), CORPUS, "hybrid")


def test_split_clauses():
    one_line = "Điều 1. Giá thuê ba triệu đồng mỗi tháng. Điều 2. Tiền cọc một tháng tiền phòng."
    assert [c[:7] for c in split_clauses(one_line)] == ["Điều 1.", "Điều 2."]
    assert [c[:7] for c in split_clauses(CONTRACT)] == ["Điều 1.", "Điều 2."]  # no party lines
    listed = "HỢP ĐỒNG\n1. Giá thuê:\n- ba triệu đồng\n2) Tiền cọc"
    assert split_clauses(listed) == ["1. Giá thuê:\n- ba triệu đồng", "2) Tiền cọc"]
    unnumbered = "Giá thuê ba triệu đồng mỗi tháng\nTiền cọc bằng một tháng tiền phòng"
    assert split_clauses(unnumbered) == unnumbered.splitlines()
    assert split_clauses("Ngắn") == ["Ngắn"]


# --- GeminiClient ---


def gemini_reply(text=None):
    text = json.dumps(RESPONSE) if text is None else text
    return httpx2.Response(
        200,
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 5,
            },
            "modelVersion": "served-model",
        },
    )  # fmt: skip


def api_error(code, details=()):
    return httpx2.Response(
        code, json={"error": {"code": code, "message": "x", "status": "S", "details": [*details]}}
    )


def make_client(replies, **settings):
    requests, sleeps = [], []

    def handle(request):
        requests.append(json.loads(request.content))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    sdk = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(handle))
        ),
    )
    return GeminiClient(Settings(**settings), sdk, sleeps.append), requests, sleeps


def test_structured_request_and_telemetry():
    client, requests, _ = make_client([gemini_reply()])
    result = client.generate("system", "user")
    assert (result.model_name, result.input_tokens, result.output_tokens) == (
        "served-model",
        100,
        25,
    )
    assert result.latency_ms >= 0
    config = requests[0]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert "verified" not in json.dumps(config)


def test_transcription_request():
    client, requests, _ = make_client([gemini_reply("Điều 1. Giá thuê")])
    transcript = client.transcribe(b"photo", "image/png")
    assert transcript.text == "Điều 1. Giá thuê"
    assert (transcript.input_tokens, transcript.output_tokens) == (100, 25)
    image, prompt = requests[0]["contents"][0]["parts"]
    assert image["inlineData"]["mime_type"] == "image/png"
    assert "Transcribe" in prompt["text"]
    assert "responseSchema" not in requests[0]["generationConfig"]


def test_empty_transcription_is_not_an_error():
    client, _, _ = make_client([gemini_reply("")])
    assert client.transcribe(b"photo", "image/png").text == ""


def test_transient_errors_are_retried():
    retry_info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "30s"}
    client, requests, sleeps = make_client(
        [api_error(429, [retry_info]), api_error(503), httpx2.ConnectError("down"), gemini_reply()]
    )
    client.generate("s", "u")
    assert len(requests) == 4
    assert sleeps[0] == 30
    assert 4 <= sleeps[1] <= 5
    assert 8 <= sleeps[2] <= 9


def test_errors_that_are_not_retried():
    client, requests, _ = make_client([api_error(400)])
    with pytest.raises(LLMClientError, match="error 400"):
        client.generate("s", "u")
    assert len(requests) == 1

    client, requests, _ = make_client([api_error(500)] * 2, max_retries=1)
    with pytest.raises(LLMUnavailableError, match="after 2 attempt"):
        client.generate("s", "u")


@pytest.mark.parametrize("text", ["", "not json", json.dumps(RESPONSE | {"risk_score": 500})])
def test_invalid_model_output(text):
    client, _, _ = make_client([gemini_reply(text)])
    with pytest.raises(LLMResponseError):
        client.generate("s", "u")
