"""0250 OUT OF SCOPE: the tests of the Actor/Judge loop, which only Tier 2 used.

0250 is no longer part of the scope, so this module is commented out rather
than deleted. Uncomment it together with the "0250 OUT OF SCOPE" blocks in
sps.py, sps_prompts.py and tests/conftest.py.
"""

# 0250 OUT OF SCOPE: the whole module below.
# """Component C -- Actor, Judge, refinement and the circuit breaker.
#
# Tier 2 is the only path that drafts and audits now -- Tier 1 scores intent and
# sends a precedent verbatim -- so these run the loop with a Tier-2 grounding. The
# loop itself is shared code: the breaker, both gates and the fail-closed Judge
# behave identically whatever grounding it is handed.
# """
#
# from __future__ import annotations
#
# import json
#
# import pytest
#
# from sps import LLMSettings
# from sps import Candidate, IncomingTicket
# from sps import ActorCriticLoop, LLMError, parse_json_response
# from sps import DocChunk, ScoredChunk, documentation_grounding
# from tests.conftest import ScriptedChatClient
#
# TICKET = IncomingTicket(
#     problem_description="Bracket weld seam cracking observed during incoming inspection",
#     sps_id="T-1",
#     part_number="PN-1000",
# )
#
# CANDIDATES = [
#     Candidate(
#         sps_id="SPS-100",
#         actual_solution="Rework the weld seam. Re-inspect under 10x magnification.",
#         part_number="PN-1000",
#         part_description="Mounting bracket",
#         item_status="Active",
#         problem_reason_code="RC-WELD",
#         issue_type="Quality",
#         cosine_similarity=0.90,
#         composite_score=0.95,
#     ),
#     Candidate(
#         sps_id="SPS-101",
#         actual_solution="Scrap the affected lot and ship a replacement.",
#         part_number="PN-1000",
#         part_description="Mounting bracket",
#         item_status="Active",
#         problem_reason_code="RC-WELD",
#         issue_type="Quality",
#         cosine_similarity=0.84,
#         composite_score=0.89,
#     ),
# ]
#
#
# # The same texts as CANDIDATES, as standards extracts, so every assertion about
# # what the model was grounded in reads the same as it did against history.
# CHUNKS = [
#     ScoredChunk(
#         chunk=DocChunk(document="0250-Weld-Standards.docx", section="4.2 Weld Seam Cracking",
#                        text="Rework the weld seam. Re-inspect under 10x magnification."),
#         score=0.95,
#     ),
#     ScoredChunk(
#         chunk=DocChunk(document="0250-Weld-Standards.docx", section="7.1 Re-inspection",
#                        text="Scrap the affected lot and ship a replacement."),
#         score=0.89,
#     ),
# ]
# GROUNDING = documentation_grounding(CHUNKS)
#
#
# def actor(recommendation: str, justification: str = "Based on SPS-100.") -> str:
#     return json.dumps({"recommendation": recommendation, "justification": justification})
#
#
# PASS = json.dumps({"status": "PASS"})
#
#
# def fail(critique: str) -> str:
#     return json.dumps({"status": "FAIL", "critique": critique})
#
#
# def loop(*responses, max_attempts: int = 3):
#     client = ScriptedChatClient(responses)
#     return ActorCriticLoop(client, LLMSettings(max_attempts=max_attempts)), client
#
#
# # --------------------------------------------------------------------------
# # Happy path
# # --------------------------------------------------------------------------
#
#
# async def test_draft_passing_the_judge_is_returned_immediately():
#     engine, client = loop(actor("1. Rework the weld seam."), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 1
#     assert result.draft.recommendation == "1. Rework the weld seam."
#     assert client.call_count == 2  # one Actor call, one Judge call
#
#
# # --------------------------------------------------------------------------
# # Refinement
# # --------------------------------------------------------------------------
#
#
# async def test_failed_draft_is_refined_and_can_pass_on_retry():
#     engine, client = loop(
#         actor("1. Rework the weld seam. 2. Torque to 40 Nm."),
#         fail("'Torque to 40 Nm' does not appear in the historical solutions."),
#         actor("1. Rework the weld seam."),
#         PASS,
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 2
#     assert result.critiques == ["'Torque to 40 Nm' does not appear in the historical solutions."]
#
#
# async def test_critique_and_rejected_draft_are_fed_back_to_the_actor():
#     engine, client = loop(
#         actor("1. Torque to 40 Nm."),
#         fail("Remove the invented torque value."),
#         actor("1. Rework the weld seam."),
#         PASS,
#     )
#     await engine.run_grounded(TICKET, GROUNDING)
#
#     second_actor_prompt = client.calls[2][1]["content"]
#     assert "Remove the invented torque value." in second_actor_prompt
#     assert "1. Torque to 40 Nm." in second_actor_prompt
#     assert "REJECTED DRAFT" in second_actor_prompt
#
#
# async def test_third_attempt_can_still_succeed():
#     engine, _ = loop(
#         actor("draft one"), fail("c1"),
#         actor("draft two"), fail("c2"),
#         actor("draft three"), PASS,
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 3
#
#
# # --------------------------------------------------------------------------
# # Circuit breaker
# # --------------------------------------------------------------------------
#
#
# async def test_circuit_breaker_stops_after_three_attempts():
#     engine, client = loop(
#         actor("draft one"), fail("c1"),
#         actor("draft two"), fail("c2"),
#         actor("draft three"), fail("c3"),
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert not result.succeeded
#     assert result.draft is None
#     assert result.attempts == 3
#     assert result.critiques == ["c1", "c2", "c3"]
#     # Exactly 3 Actor + 3 Judge calls: no fourth attempt is made.
#     assert client.call_count == 6
#     assert client.responses == []
#
#
# async def test_abstention_short_circuits_without_retrying():
#     engine, client = loop(actor("Solution not found."))
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert not result.succeeded
#     assert result.attempts == 1
#     assert client.call_count == 1  # the Judge is never consulted
#
#
# # --------------------------------------------------------------------------
# # Failure modes fail closed
# # --------------------------------------------------------------------------
#
#
# async def test_judge_outage_does_not_ship_an_unaudited_draft():
#     class BrokenJudge(ScriptedChatClient):
#         async def complete(self, messages):
#             self.calls.append(list(messages))
#             if len(self.calls) == 1:
#                 return actor("1. Rework the weld seam.")
#             raise LLMError("Azure timeout")
#
#     engine = ActorCriticLoop(BrokenJudge([]), LLMSettings())
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert not result.succeeded
#     assert "audit unavailable" in result.failure_reason.lower()
#
#
# async def test_unrecognised_judge_status_is_not_treated_as_a_pass():
#     engine, _ = loop(actor("1. Rework."), json.dumps({"status": "MAYBE"}))
#     result = await engine.run_grounded(TICKET, GROUNDING)
#     assert not result.succeeded
#
#
# async def test_actor_returning_no_recommendation_fails_gracefully():
#     engine, _ = loop(json.dumps({"justification": "nothing here"}))
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert not result.succeeded
#     assert "Generation failed" in result.failure_reason
#
#
# async def test_judge_failing_without_a_critique_still_yields_actionable_text():
#     engine, _ = loop(
#         actor("d1"), json.dumps({"status": "FAIL"}),
#         actor("d2"), PASS,
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#     assert result.succeeded
#     assert result.critiques[0]
#
#
# # --------------------------------------------------------------------------
# # JSON tolerance
# # --------------------------------------------------------------------------
#
#
# def test_parses_json_wrapped_in_a_code_fence():
#     parsed = parse_json_response('```json\n{"status": "PASS"}\n```')
#     assert parsed == {"status": "PASS"}
#
#
# @pytest.mark.parametrize("raw", ["", "   ", "not json at all", "[1, 2, 3]"])
# def test_unusable_model_output_raises(raw):
#     with pytest.raises(LLMError):
#         parse_json_response(raw)
#
#
# # --------------------------------------------------------------------------
# # Prompt construction
# # --------------------------------------------------------------------------
#
#
# def test_history_metadata_cannot_reach_the_intent_scorer():
#     """The scorer is shown the incoming problem and each record's problem text,
#     nothing else. Candidate carries metadata -- reason codes, part descriptions,
#     item status -- but the builder reads named attributes only, so a field
#     added to history can never reach the model.
#
#     Ported from the Tier-1 Actor/Judge test of the same property when that path
#     was removed: the guarantee belongs to whatever builds the history prompt.
#     """
#     from sps import HistoryRow, _to_candidate
#     from sps_prompts import build_intent_messages
#
#     secret = "INTERNAL-MES-REF-9931"
#     candidate = _to_candidate(
#         HistoryRow(
#             sps_id="SPS-100",
#             part_number="0012-43951",
#             problem_description="Weld seam cracking on the bracket",
#             actual_solution="Rework the weld seam and re-inspect.",
#             issue_type=secret,
#             problem_reason_code=secret,
#             part_description=secret,
#             item_status=secret,
#         ),
#         0.93,
#     )
#
#     blob = "".join(m["content"] for m in build_intent_messages(TICKET, [candidate]))
#     assert secret not in blob
#     # What the scorer IS shown: the id and the problem -- never the solution.
#     assert "SPS-100" in blob
#     assert "Weld seam cracking on the bracket" in blob
#     assert "Rework the weld seam" not in blob
#
#
# # --------------------------------------------------------------------------
# # The transferability gate
# #
# # From two live tickets. Both were faithful restatements of historical
# # Solution_Text, both passed the Judge, and both reached a supplier: one citing
# # an internal work request raised for a different issue, both pointing at an
# # attachment that does not exist. The Judge checks provenance, and by that
# # measure they were correct.
# # --------------------------------------------------------------------------
#
# LEAKING_DRAFT = (
#     "1. For the feedback please see the attachment.\n"
#     "2. Per discussed, please rework as attachment shown.\n"
#     "3. After rework, please provide photos and related data.\n"
#     "4. ESW#20033465 is submitted for these issues."
# )
# CLEAN_DRAFT = "1. Rework the weld seam. 2. Provide photos and related data after rework."
#
#
# async def test_a_leaking_draft_never_reaches_the_judge():
#     """The gate runs first because it is local and free, where the Judge is a
#     paid call that had already passed this exact text."""
#     engine, client = loop(actor(LEAKING_DRAFT), actor(LEAKING_DRAFT), actor(LEAKING_DRAFT))
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert not result.succeeded
#     # Three Actor calls and no Judge call: a PASS was never scripted, and the
#     # ScriptedChatClient would have raised had one been requested.
#     assert client.call_count == 3
#
#
# async def test_the_leaked_work_request_trips_the_circuit_breaker():
#     engine, _ = loop(actor(LEAKING_DRAFT), actor(LEAKING_DRAFT), actor(LEAKING_DRAFT))
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft is None, "this must never reach a supplier"
#     assert result.attempts == 3
#     assert "ESW#20033465" in " ".join(result.critiques)
#
#
# async def test_the_failure_reason_says_which_gate_kept_failing():
#     """A reviewer reading Reason needs to tell a hallucination apart from a
#     reference carried forward: they want different follow-ups."""
#     engine, _ = loop(actor(LEAKING_DRAFT), actor(LEAKING_DRAFT), actor(LEAKING_DRAFT))
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert "ESW#20033465" in result.failure_reason
#
#
# async def test_the_actor_is_told_exactly_what_to_remove():
#     engine, _ = loop(actor(LEAKING_DRAFT), actor(LEAKING_DRAFT), actor(LEAKING_DRAFT))
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#     critique = result.critiques[0]
#
#     assert "attachment" in critique.lower()
#     assert "Per discussed" in critique
#     # The instruction that undoes what CHECK 1 taught it.
#     assert "does not make these transferable" in critique
#
#
# async def test_a_rewrite_that_drops_the_references_passes():
#     """The gate is a rewrite prompt, not only a refusal."""
#     engine, client = loop(actor(LEAKING_DRAFT), actor(CLEAN_DRAFT), PASS)
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 2
#     assert "ESW" not in result.draft.recommendation
#     assert "attachment" not in result.draft.recommendation.lower()
#
#
# async def test_the_rejected_draft_is_shown_to_the_actor_on_the_retry():
#     engine, client = loop(actor(LEAKING_DRAFT), actor(CLEAN_DRAFT), PASS)
#
#     await engine.run_grounded(TICKET, GROUNDING)
#
#     retry = client.calls[1][-1]["content"]
#     assert "ESW#20033465" in retry, "the actor must see what it wrote"
#     assert "AUDITOR CRITIQUE" in retry
#
#
# async def test_a_clean_draft_is_untouched_by_the_gate():
#     """The gate must not cost a round trip on text that was always fine."""
#     engine, client = loop(actor(CLEAN_DRAFT), PASS)
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 1
#     assert client.call_count == 2, "one Actor call, one Judge call"
#
#
# # --------------------------------------------------------------------------
# # Misattributed actions
# #
# # Two NTK tickets requested an ESW; both answers told the supplier to issue one.
# # Issuance is the customer's action. The historical Solution_Text is an internal
# # engineer's own to-do note, so its imperatives address the wrong party.
# # --------------------------------------------------------------------------
#
# MISATTRIBUTED_DRAFT = (
#     "1. Issue an ESW.\n2. Do not ship the parts until the ESW is fully approved."
# )
# REPHRASED_DRAFT = (
#     "1. An ESW has been requested.\n"
#     "2. Do not ship the parts until the ESW is fully approved."
# )
#
#
# async def test_telling_the_supplier_to_issue_an_esw_is_rejected():
#     engine, client = loop(
#         actor(MISATTRIBUTED_DRAFT), actor(MISATTRIBUTED_DRAFT), actor(MISATTRIBUTED_DRAFT)
#     )
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft is None
#     # No Judge call was scripted, and none was needed: the gate is local.
#     assert client.call_count == 3
#
#
# async def test_the_critique_shows_the_required_rephrasing():
#     engine, _ = loop(actor(MISATTRIBUTED_DRAFT), actor(REPHRASED_DRAFT), PASS)
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert "An ESW has been requested" in result.critiques[0]
#     assert "cannot grant them" in result.critiques[0]
#
#
# async def test_rephrasing_as_an_awaited_outcome_passes():
#     """The fix is a rewrite, not only a refusal -- and step 2 was always fine."""
#     engine, _ = loop(actor(MISATTRIBUTED_DRAFT), actor(REPHRASED_DRAFT), PASS)
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert "Do not ship the parts" in result.draft.recommendation
#     assert "Issue an ESW" not in result.draft.recommendation
#
#
# async def test_both_kinds_of_problem_cost_one_attempt_not_two():
#     """A draft that leaks a reference AND misattributes an action gets one
#     combined critique. Three attempts is not many to spend."""
#     both = "1. Issue an ESW.\n2. Per discussed, see the attachment."
#     engine, _ = loop(actor(both), actor(REPHRASED_DRAFT), PASS)
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.attempts == 2
#     assert "attachment" in result.critiques[0].lower()
#     assert "Issue an ESW" in result.critiques[0]
#
#
# # --------------------------------------------------------------------------
# # stop_reason -- why the loop gave up, as a value rather than as prose
# #
# # `failure_reason` is written for a person and reads differently for every
# # cause, so counting causes across a batch meant pattern-matching English.
# # These pin one value per exit, because the whole use of the field is a tally
# # that has to mean the same thing every time.
# # --------------------------------------------------------------------------
#
#
# async def test_abstention_reports_its_own_stop_reason():
#     engine, _ = loop(actor("Solution not found."))
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "ACTOR_ABSTAINED"
#
#
# async def test_a_leaked_reference_is_attributed_to_the_transferability_gate():
#     """Not JUDGE_REFUSED. The Judge never ran -- the local gate stopped it
#     first -- and recording the wrong gate would point a fix at the prompts."""
#     leaky = "1. Per discussed, see the attachment. 2. ESW#20033465 is submitted."
#     engine, client = loop(actor(leaky), actor(leaky), actor(leaky))
#
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "GATE_UNTRANSFERABLE"
#     assert client.call_count == 3  # three Actor calls, zero Judge calls
#
#
# async def test_telling_the_supplier_to_act_is_attributed_to_the_other_gate():
#     engine, _ = loop(*[actor("1. Issue an ESW.")] * 3)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "GATE_MISATTRIBUTED"
#
#
# async def test_a_judge_rejection_is_attributed_to_the_judge():
#     engine, _ = loop(
#         actor("draft one"), fail("c1"),
#         actor("draft two"), fail("c2"),
#         actor("draft three"), fail("c3"),
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "JUDGE_REFUSED"
#
#
# async def test_an_outage_is_not_recorded_as_a_content_refusal():
#     """The tally exists to say whether our checks or the data are the
#     constraint. An Azure failure is neither, and must not inflate either."""
#     engine, _ = loop(actor("1. Rework the seam."), "not json at all")
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "INFRASTRUCTURE"
#     assert result.infrastructure_failure
#
#
# async def test_a_success_records_no_stop_reason():
#     engine, _ = loop(actor("1. Rework the weld seam."), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.stop_reason == ""
#
#
# async def test_the_last_gate_to_fire_is_the_one_reported():
#     """Mixed rejections across three attempts: the breaker reports what
#     actually stopped the final draft, not the first thing that ever failed."""
#     engine, _ = loop(
#         actor("1. Per discussed, see the attachment."),   # gate
#         actor("1. Rework the seam."), fail("c2"),          # judge
#         actor("1. Re-inspect the seam."), fail("c3"),      # judge
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.stop_reason == "JUDGE_REFUSED"
#
#
# # --------------------------------------------------------------------------
# # The justification is audited too
# #
# # It was not, for a long time. Every gate and the Judge read `recommendation`;
# # `justification` went straight to the workbook a reviewer reads, so a spotless
# # recommendation could ship beside a rationale naming another ticket's work
# # request. These pin the fix and, more importantly, its limits.
# # --------------------------------------------------------------------------
#
# CLEAN_REC = "1. Rework the weld seam. 2. Re-inspect under 10x magnification."
#
#
# def draft_with(justification: str) -> str:
#     return json.dumps({"recommendation": CLEAN_REC, "justification": justification})
#
#
# async def test_a_leaking_justification_is_discarded():
#     """Verbatim from the case that exposed this."""
#     engine, _ = loop(
#         draft_with("Based on SPS-100, for which ESW#20033465 was submitted; see the attachment."),
#         PASS,
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.succeeded
#     assert result.draft.justification == ""
#
#
# async def test_the_recommendation_survives_a_dirty_justification():
#     """The trade this design makes. A clean answer is not thrown away because
#     its rationale was careless -- the resolver substitutes generated text for
#     the empty justification and the recommendation ships untouched."""
#     engine, client = loop(draft_with("Per discussed, see ESW#20033465."), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft.recommendation == CLEAN_REC
#     assert result.attempts == 1
#     assert client.call_count == 2  # no retry was spent on this
#
#
# async def test_a_clean_justification_is_left_alone():
#     """The failure mode worth guarding: an over-eager scan silently costs the
#     reviewer the one sentence explaining where the answer came from."""
#     reason = "Drawn from SPS-100, which records the same weld seam defect on this part."
#     engine, _ = loop(draft_with(reason), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft.justification == reason
#
#
# async def test_an_esw_stated_as_an_outcome_survives_in_a_justification():
#     """Base form is what separates an instruction from a fact. "was issued"
#     describes what happened; only "Issue an ESW" tells someone to do it."""
#     reason = "The record notes an ESW was issued before shipment was released."
#     engine, _ = loop(draft_with(reason), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft.justification == reason
#
#
# async def test_a_misattributed_action_in_a_justification_is_discarded():
#     engine, _ = loop(draft_with("The supplier should issue an ESW for this unit."), PASS)
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft.justification == ""
#     assert result.draft.recommendation == CLEAN_REC
#
#
# async def test_a_refused_draft_is_unaffected():
#     """Sanitising happens on the way out of a PASS. A draft that never passes
#     is discarded whole, so there is nothing to sanitise and no behaviour to
#     change on that path."""
#     engine, _ = loop(
#         draft_with("ESW#20033465."), fail("c1"),
#         draft_with("ESW#20033465."), fail("c2"),
#         draft_with("ESW#20033465."), fail("c3"),
#     )
#     result = await engine.run_grounded(TICKET, GROUNDING)
#
#     assert result.draft is None
#     assert result.stop_reason == "JUDGE_REFUSED"
# END 0250 OUT OF SCOPE
