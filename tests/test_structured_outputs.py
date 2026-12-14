"""Strict structured outputs on the Azure client.

The deployment is constrained by a pydantic schema rather than merely asked for
one, with a graceful fallback for deployments that cannot do json_schema.

0250 OUT OF SCOPE: these tests used the Tier-2 Actor's and Judge's schemas as
their examples. Those schemas are commented out, so the client is exercised
with IntentAssessment, which the intent scorer sends through the same client.
The tests of the two schemas themselves are commented out at the end.
"""

from __future__ import annotations

import pytest

from sps import LLMSettings
from sps import AzureOpenAIChatClient, LLMError, validate_json
# 0250 OUT OF SCOPE: from sps import ActorDraft, JudgeVerdict
from sps import IntentAssessment


class _Message:
    def __init__(self, parsed=None, refusal=None, content=None):
        self.parsed = parsed
        self.refusal = refusal
        self.content = content


class _Completion:
    def __init__(self, message):
        self.choices = [type("C", (), {"message": message})()]


class FakeAzure:
    """Mimics the shape of the openai SDK surface the client actually touches.

    openai 3.x's by default, where `parse` sits beside `create` on
    chat.completions and nothing is read from `beta`. With beta_parse=True,
    the shape before 1.92, where `parse` is only under `beta`.
    """

    def __init__(self, parse_result=None, parse_error=None, json_content=None, beta_parse=False):
        self.parse_calls = []
        self.create_calls = []
        self.closed = 0
        outer = self

        class _Create:
            async def create(self, **kwargs):
                outer.create_calls.append(kwargs)
                return _Completion(_Message(content=json_content))

        class _Completions(_Create):
            async def parse(self, **kwargs):
                outer.parse_calls.append(kwargs)
                if parse_error is not None:
                    raise parse_error
                return _Completion(parse_result)

        if beta_parse:
            self.chat = type("C", (), {"completions": _Create()})()
            self.beta = type("B", (), {"chat": type("C", (), {"completions": _Completions()})()})()
        else:
            self.chat = type("C", (), {"completions": _Completions()})()

    async def close(self):
        self.closed += 1


def client(fake) -> AzureOpenAIChatClient:
    return AzureOpenAIChatClient(
        settings=LLMSettings(
            endpoint="https://x.openai.azure.com/",
            api_key="k",
            deployment="gpt-4o",
            temperature=0.0,
            top_p=0.1,
        ),
        client=fake,
    )


MESSAGES = [{"role": "user", "content": "hi"}]

ASSESSMENT = IntentAssessment(
    ticket_intent="Asks to rework the seam.",
    scores=[{"sps_id": "SPS-100", "intent_match": 90, "reason": "Same request."}],
)
ASSESSMENT_JSON = (
    '{"ticket_intent": "Asks to rework the seam.", "scores": '
    '[{"sps_id": "SPS-100", "intent_match": 90, "reason": "Same request."}]}'
)


# ------------------------------------------------------------- schema passing


async def test_the_pydantic_model_is_passed_as_response_format():
    fake = FakeAzure(parse_result=_Message(parsed=ASSESSMENT))

    result = await client(fake).complete_model(MESSAGES, IntentAssessment)

    assert result is ASSESSMENT
    assert fake.parse_calls[0]["response_format"] is IntentAssessment
    assert fake.create_calls == []  # the fallback was not used


async def test_inference_settings_are_applied_to_the_structured_call():
    fake = FakeAzure(parse_result=_Message(parsed=ASSESSMENT))
    await client(fake).complete_model(MESSAGES, IntentAssessment)

    call = fake.parse_calls[0]
    assert call["temperature"] == 0.0
    assert call["top_p"] == 0.1
    assert call["model"] == "gpt-4o"


async def test_a_refusal_is_an_error_not_a_silent_empty_draft():
    fake = FakeAzure(parse_result=_Message(parsed=None, refusal="I cannot help with that"))
    with pytest.raises(LLMError, match="refused"):
        await client(fake).complete_model(MESSAGES, IntentAssessment)


async def test_missing_parsed_content_is_an_error():
    fake = FakeAzure(parse_result=_Message(parsed=None))
    with pytest.raises(LLMError, match="no parsed content"):
        await client(fake).complete_model(MESSAGES, IntentAssessment)


# ----------------------------------------------------------------- fallback


async def test_unsupported_schema_falls_back_to_json_mode():
    fake = FakeAzure(
        parse_error=TypeError("response_format json_schema is not supported"),
        json_content=ASSESSMENT_JSON,
    )
    assessment = await client(fake).complete_model(MESSAGES, IntentAssessment)

    assert assessment.ticket_intent == "Asks to rework the seam."
    assert assessment.scores[0].intent_match == 90
    assert fake.create_calls[0]["response_format"] == {"type": "json_object"}


async def test_fallback_is_remembered_and_not_retried_every_call():
    fake = FakeAzure(
        parse_error=TypeError("json_schema not supported"),
        json_content=ASSESSMENT_JSON,
    )
    engine = client(fake)
    await engine.complete_model(MESSAGES, IntentAssessment)
    await engine.complete_model(MESSAGES, IntentAssessment)

    assert len(fake.parse_calls) == 1   # only the first call probes
    assert len(fake.create_calls) == 2


async def test_a_real_outage_is_not_mistaken_for_a_capability_gap():
    fake = FakeAzure(parse_error=ConnectionError("connection reset by peer"))
    with pytest.raises(LLMError, match="request failed"):
        await client(fake).complete_model(MESSAGES, IntentAssessment)
    assert fake.create_calls == []  # no pointless fallback attempt


async def test_a_rejection_named_only_in_the_error_body_still_falls_back():
    """openai 3.x puts only the error's message in str(exc); 1.x put the whole
    body. A rejection whose message does not name the feature, but whose
    `param` does, must still be read as a capability gap and not an outage."""

    class BadRequest(Exception):
        body = {"code": "BadRequest", "message": "Invalid value.", "param": "response_format"}

    fake = FakeAzure(parse_error=BadRequest("Error code: 400 - Invalid value."),
                     json_content=ASSESSMENT_JSON)
    assessment = await client(fake).complete_model(MESSAGES, IntentAssessment)

    assert assessment.scores[0].intent_match == 90
    assert len(fake.create_calls) == 1


async def test_fallback_output_is_still_schema_validated():
    fake = FakeAzure(
        parse_error=TypeError("json_schema not supported"),
        # An intent score above 100: the schema bounds it at 0..100.
        json_content='{"ticket_intent": "x", "scores": '
        '[{"sps_id": "SPS-100", "intent_match": 150, "reason": "r"}]}',
    )
    with pytest.raises(LLMError, match="did not match"):
        await client(fake).complete_model(MESSAGES, IntentAssessment)


# ------------------------------------------------------- the SDK's surface


async def test_an_install_older_than_the_pin_finds_parse_under_beta():
    """openai before 1.92 has `parse` only under `beta`. requirements.txt pins
    3.68.0, but a machine whose environment predates the pin must keep working
    until it is reinstalled."""
    fake = FakeAzure(parse_result=_Message(parsed=ASSESSMENT), beta_parse=True)

    assert await client(fake).complete_model(MESSAGES, IntentAssessment) is ASSESSMENT
    assert len(fake.parse_calls) == 1


def _opened_clients(monkeypatch, **fake_kwargs) -> list:
    """Stand in for the SDK's constructor and keep every client it builds."""
    import openai

    opened = []

    def construct(**kwargs):
        opened.append(FakeAzure(**fake_kwargs))
        return opened[-1]

    monkeypatch.setattr(openai, "AsyncAzureOpenAI", construct)
    return opened


async def test_each_call_closes_the_client_it_opened(monkeypatch):
    """Each ticket runs on an event loop of its own, and the SDK's connections
    belong to the loop that opened them. A client left open is closed later by
    the garbage collector, on whatever loop is running then -- a later
    ticket's, in a bulk run -- which fails and logs a traceback."""
    opened = _opened_clients(monkeypatch, parse_result=_Message(parsed=ASSESSMENT))
    engine = AzureOpenAIChatClient(settings=LLMSettings(
        endpoint="https://x.openai.azure.com/", api_key="k", deployment="gpt-4o"))

    await engine.complete_model(MESSAGES, IntentAssessment)
    await engine.complete_model(MESSAGES, IntentAssessment)

    assert [c.closed for c in opened] == [1, 1]


async def test_the_client_is_closed_when_the_call_fails(monkeypatch):
    opened = _opened_clients(monkeypatch, parse_error=ConnectionError("connection reset"))
    engine = AzureOpenAIChatClient(settings=LLMSettings(
        endpoint="https://x.openai.azure.com/", api_key="k", deployment="gpt-4o"))

    with pytest.raises(LLMError, match="request failed"):
        await engine.complete_model(MESSAGES, IntentAssessment)

    assert [c.closed for c in opened] == [1]


async def test_an_injected_client_is_never_closed():
    """It belongs to whoever passed it in."""
    fake = FakeAzure(parse_result=_Message(parsed=ASSESSMENT))
    await client(fake).complete_model(MESSAGES, IntentAssessment)
    assert fake.closed == 0


# ------------------------------------------------------------------ schemas


# 0250 OUT OF SCOPE: the tests of the Tier-2 Actor's and Judge's schemas.
# def test_actor_schema_carries_only_the_two_fields_the_model_authors():
#     """Confidence and SPS_IDs_Referred are measured, not generated. If the LLM
#     could emit them it could state a confidence it never computed and cite
#     records it was never shown."""
#     assert set(ActorDraft.model_fields) == {"recommendation", "justification"}
#     assert "Confidence" not in ActorDraft.model_fields
#     assert "SPS_IDs_Referred" not in ActorDraft.model_fields
#
#
# def test_judge_schema_constrains_status_to_two_values():
#     assert JudgeVerdict(status="PASS").critique == ""
#     with pytest.raises(Exception):
#         JudgeVerdict(status="MAYBE")
#
#
# def test_actor_schema_forbids_extra_fields():
#     with pytest.raises(Exception):
#         ActorDraft(recommendation="x", justification="y", confidence="99%")
# END 0250 OUT OF SCOPE


def test_validate_json_turns_a_schema_violation_into_llm_error():
    with pytest.raises(LLMError):
        validate_json('{"ticket_intent": "x"}', IntentAssessment)
