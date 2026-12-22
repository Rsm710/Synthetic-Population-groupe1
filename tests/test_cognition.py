from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import chat_agent  # noqa: E402
import cognition  # noqa: E402
import social_sim  # noqa: E402


def _make_agent(
    aid: int,
    prenom: str,
    nom: str,
    *,
    age_val: str = "v1",
    openness: float = 3.0,
    conscientiousness: float = 3.0,
    extraversion: float = 3.0,
    agreeableness: float = 3.0,
    neuroticism: float = 3.0,
) -> dict:
    return {
        "id": aid,
        "prenom": prenom,
        "nom": nom,
        "identity_key": f"key-{aid}",
        "cluster_id": f"p{aid}",
        "copy_index": 1,
        "copies": 1,
        "attributes": {"A9": age_val},
        "ocean": {
            "O": openness,
            "C": conscientiousness,
            "E": extraversion,
            "A": agreeableness,
            "N": neuroticism,
        },
        "persona": f"Tu es {prenom} {nom}. Tu habites dans le quartier.",
    }


class CognitionCoreTest(unittest.TestCase):
    def test_scoring_config_rejects_non_finite_and_negative_values(self):
        for field in ("reflect_threshold", "w_recency", "w_importance", "w_relevance"):
            for value in (float("nan"), float("inf"), float("-inf"), -1):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        cognition.CognitionConfig(**{field: value})

    def test_memory_stream_add_and_bounded_pruning(self):
        cfg = cognition.CognitionConfig(max_memories_per_agent=12)
        engine = cognition.CognitionEngine(cfg, seed=0)

        # Add one high-importance reflection and many low-importance observations.
        refl = engine.add_memory(
            1, 1, "reflection", "Je tiens à mes voisins malgré les désaccords.", 9.0,
            evidence_ids=["m1"],
        )
        # Reflections should not inflate the reflection accumulator.
        self.assertEqual(engine.state_for(1).importance_accumulator, 0.0)

        for i in range(18):
            engine.add_memory(1, i + 2, "observation", f"Routine quotidienne numéro {i}.", 2.0)

        state = engine.state_for(1)
        self.assertEqual(len(state.memories), 12)
        ids = {m.id for m in state.memories}
        self.assertIn(refl.id, ids)
        self.assertGreater(state.importance_accumulator, 0.0)

    def test_retrieval_recency_importance_relevance_and_touch(self):
        cfg = cognition.CognitionConfig(
            recency_decay=0.9,
            minutes_per_tick=60,
            w_recency=1.0,
            w_importance=1.0,
            w_relevance=1.5,
            retrieval_k=2,
        )
        engine = cognition.CognitionEngine(cfg, seed=0)

        old_irrelevant = engine.add_memory(
            1, 0, "observation", "Il a plu très fort ce matin au parc.", 2.0, actors=[99], topic_id="meteo",
        )
        relevant_high = engine.add_memory(
            1, 10, "conversation", "Débat animé sur les transports publics et le vélo.", 9.0,
            actors=[2], topic_id="transport",
        )
        recent_neutral = engine.add_memory(
            1, 20, "observation", "Achat de pain à la boulangerie du coin.", 4.0, actors=[3], topic_id="vie",
        )

        # Touch=False must not update last_accessed_tick.
        recalled_no_touch = engine.retrieve(
            1, "transports publics", current_tick=25, k=2, actors=[2], topic_id="transport", touch=False,
        )
        self.assertEqual(recalled_no_touch[0].id, relevant_high.id)
        self.assertEqual(relevant_high.last_accessed_tick, 10)
        self.assertNotIn(old_irrelevant.id, [m.id for m in recalled_no_touch])

        # Touch=True updates last_accessed_tick on returned memories only.
        recalled_touch = engine.retrieve(
            1, "transports publics", current_tick=25, k=1, actors=[2], topic_id="transport", touch=True,
        )
        self.assertEqual([m.id for m in recalled_touch], [relevant_high.id])
        self.assertEqual(relevant_high.last_accessed_tick, 25)
        self.assertEqual(recent_neutral.last_accessed_tick, 20)

    def test_reflection_threshold_provenance_and_second_order(self):
        cfg = cognition.CognitionConfig(reflect_threshold=15.0, reflect_questions=2)
        engine = cognition.CognitionEngine(cfg, seed=1, agent_names={1: "Alice Martin", 2: "Lucas Bernard"})
        alice = _make_agent(1, "Alice", "Martin")

        errors: list[dict] = []
        engine.add_memory(1, 1, "conversation", "Discussion tendue avec Lucas Bernard (désaccord).", 6.0, actors=[2])
        engine.add_memory(1, 2, "refusal", "Lucas Bernard a refusé de discuter avec moi.", 6.0, actors=[2])
        self.assertEqual(engine.maybe_reflect(alice, 2, errors), [])

        engine.add_memory(1, 3, "refusal", "Encore un refus de Lucas Bernard.", 6.0, actors=[2])
        first_refs = engine.maybe_reflect(alice, 3, errors)
        self.assertGreaterEqual(len(first_refs), 1)
        self.assertEqual(errors, [])
        self.assertEqual(engine.state_for(1).importance_accumulator, 0.0)

        existing_ids = {m.id for m in engine.state_for(1).memories}
        for ref in first_refs:
            self.assertEqual(ref.kind, "reflection")
            self.assertTrue(ref.evidence_ids)
            for eid in ref.evidence_ids:
                self.assertIn(eid, existing_ids)
                self.assertNotEqual(eid, ref.id)

        # Trigger a second reflection round that can cite the first-order reflection.
        engine.add_memory(1, 4, "conversation", "Nouvel échange tendu avec Lucas Bernard (désaccord).", 8.0, actors=[2])
        engine.add_memory(1, 5, "conversation", "Discussion plus calme avec Lucas Bernard.", 8.0, actors=[2])
        second_refs = engine.maybe_reflect(alice, 5, errors)
        self.assertGreaterEqual(len(second_refs), 1)
        prior_ref_ids = {r.id for r in first_refs}
        self.assertTrue(
            any(
                "réflexions antérieures" in r.content.lower()
                or any(eid in prior_ref_ids for eid in r.evidence_ids)
                for r in second_refs
            )
        )

    def test_daily_plan_rollover_activity_and_react_adjustment(self):
        cfg = cognition.CognitionConfig(minutes_per_tick=60, plan_enabled=True)
        engine = cognition.CognitionEngine(cfg, seed=2)
        alice = _make_agent(1, "Alice", "Martin", age_val="v2", extraversion=4.2)
        rng = random.Random(42)
        errors: list[dict] = []

        # Day 1 at 09:00 (tick=9, minutes_per_tick=60 -> 540 min)
        plan_day1 = engine.ensure_daily_plan(alice, tick=9, rng=rng, errors=errors)
        self.assertEqual(plan_day1.day, 0)
        self.assertGreaterEqual(len(plan_day1.items), 4)
        self.assertEqual(plan_day1.source, "heuristic")

        # Day 1 at 15:00 (tick=15 -> 900 min) hits afternoon block (extraversion >= 3.5 -> café)
        active = engine.current_activity(1, tick=15)
        self.assertIsNotNone(active)
        assert active is not None
        self.assertIn("café", active.location)
        self.assertEqual(active.status, "active")

        adj = engine.react_to_event(
            alice, "Gros désaccord avec Lucas", tick=15,
            actors=[2], topic_id="t1", walked_out=True, affinity_delta=-0.05, errors=errors,
        )
        self.assertIsNotNone(adj)
        self.assertEqual(active.status, "adjusted")
        self.assertEqual(active.steps, [])
        self.assertTrue(any(m.kind == "plan" and "->" in m.content for m in engine.state_for(1).memories))

        # Day rollover: tick=33 -> 1980 min -> day=1, 09:00
        plan_day2 = engine.ensure_daily_plan(alice, tick=33, rng=rng, errors=errors)
        self.assertEqual(plan_day2.day, 1)
        self.assertEqual(errors, [])

    def test_heuristic_plan_uses_dataset_ocean_scores_and_recent_reflections(self):
        engine = cognition.CognitionEngine(cognition.CognitionConfig(minutes_per_tick=15))
        topic = {"id": "t1", "text": "Transports"}
        insight = "Je veux proposer un trajet partagé à mes voisins."
        errors: list[dict] = []
        for index, dataset in enumerate(("agents_ocean", "agents_mix")):
            with self.subTest(dataset=dataset):
                agents = social_sim.load_agents(ROOT / dataset / "agents.jsonl")
                quiet = min(agents, key=lambda a: a["ocean"]["scores"]["E"])
                social = max(agents, key=lambda a: a["ocean"]["scores"]["E"])
                tick = 4 * (24 * index + 15)
                quiet_plan = engine.ensure_daily_plan(quiet, tick, random.Random(7), errors)
                social_plan = engine.ensure_daily_plan(social, tick, random.Random(7), errors)
                self.assertEqual(engine.current_activity(quiet["id"], tick).location, "parc")
                self.assertEqual(engine.current_activity(social["id"], tick).location, "café du quartier")
                self.assertTrue(all(len(item.steps) >= 2 for item in quiet_plan.items + social_plan.items))

        agent = _make_agent(10000, "Alice", "Martin")
        engine.add_memory(agent["id"], 0, "reflection", insight, 8)
        plan = engine.ensure_daily_plan(agent, 70, random.Random(7), errors)
        active = engine.current_activity(agent["id"], 70)
        self.assertEqual(active.detail, insight)
        note = engine.build_context_note(agent, [agent], topic, 70, rng=random.Random(7), errors=errors)
        self.assertIn(insight, note)
        self.assertIn(active.steps[0], note)
        self.assertEqual(cognition.DailyPlan.from_dict(plan.to_dict()), plan)
        legacy = plan.to_dict()
        for item in legacy["items"]:
            del item["steps"]
        self.assertEqual(cognition.DailyPlan.from_dict(legacy).items[0].steps, [])
        self.assertEqual(errors, [])

    def test_llm_first_success_and_graceful_fallback_on_error_or_bad_output(self):
        calls: list[str] = []

        def good_llm(agent: dict, sys_prompt: str, user_prompt: str, seed: int, max_tokens: int) -> str:
            calls.append(sys_prompt)
            if "échelle entière de 1 à 10" in sys_prompt:
                return "8"
            if "questions de fond" in sys_prompt:
                return "1. Que penser de Lucas ?"
            if "réflexion concise" in sys_prompt:
                # Include one valid ID (m1) and one hallucinated ID (m999) to verify filtering.
                return "Je me méfie des réactions brusques de Lucas [m1, m999]."
            if "planning journalier" in sys_prompt:
                return (
                    "08:00 | 60 | maison | café | lecture du journal | préparer le café ; lire le journal\n"
                    "09:30 | 180 | mairie | réunion | budget quartier | relire le budget ; débattre\n"
                    "14:00 | 120 | parc | promenade | pause | marcher ; faire une pause"
                )
            if "décides si le personnage" in sys_prompt:
                return "ADJUST | rentrer se calmer | échange trop tendu"
            return "CONTINUE"

        cfg = cognition.CognitionConfig(reflect_threshold=10.0, minutes_per_tick=60, plan_enabled=True)
        engine = cognition.CognitionEngine(cfg, llm_caller=good_llm, seed=7, agent_names={1: "Alice", 2: "Lucas"})
        alice = _make_agent(1, "Alice", "Martin")
        errors: list[dict] = []

        imp, src = engine.score_importance(alice, "Un échange décisif.", "conversation", 1, errors)
        self.assertEqual((imp, src), (8.0, "llm"))
        engine.add_memory(1, 1, "conversation", "Échange 1 avec Lucas.", 6.0, actors=[2], importance_source=src)
        engine.add_memory(1, 2, "conversation", "Échange 2 avec Lucas.", 6.0, actors=[2], importance_source=src)
        engine.add_memory(1, 3, "conversation", "Échange 3 avec Lucas.", 6.0, actors=[2], importance_source=src)
        refs = engine.maybe_reflect(alice, 3, errors)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].evidence_ids, ["m1"])
        self.assertEqual(refs[0].importance_source, "llm")

        plan = engine.ensure_daily_plan(alice, 10, random.Random(0), errors)
        self.assertEqual(plan.source, "llm")
        self.assertEqual(len(plan.items), 3)
        self.assertEqual(plan.items[1].steps, ["relire le budget", "débattre"])
        adj = engine.react_to_event(alice, "Dispute", 10, actors=[2], walked_out=False, errors=errors)
        self.assertIsNotNone(adj)
        assert adj is not None
        self.assertEqual(adj["new_activity"], "rentrer se calmer")
        self.assertEqual(errors, [])
        self.assertGreaterEqual(len(calls), 5)

        # Now test exception and unparseable responses -> fallback without raising.
        def broken_llm(agent: dict, sys_prompt: str, user_prompt: str, seed: int, max_tokens: int) -> str:
            if "échelle entière" in sys_prompt:
                return "beaucoup"
            if "planning journalier" in sys_prompt:
                return "pas un planning valide"
            raise RuntimeError("LLM timeout")

        fb_engine = cognition.CognitionEngine(cfg, llm_caller=broken_llm, seed=7)
        fb_errors: list[dict] = []
        imp_fb, src_fb = fb_engine.score_importance(alice, "Test fallback", "conversation", 1, fb_errors)
        self.assertEqual(src_fb, "heuristic")
        self.assertGreaterEqual(imp_fb, 1.0)
        fb_plan = fb_engine.ensure_daily_plan(alice, 10, random.Random(0), fb_errors)
        self.assertEqual(fb_plan.source, "heuristic")
        self.assertGreaterEqual(len(fb_errors), 2)
        fb_engine.add_memory(1, 1, "conversation", "A", 6.0, actors=[2])
        fb_engine.add_memory(1, 2, "conversation", "B", 6.0, actors=[2])
        fb_engine.add_memory(1, 3, "conversation", "C", 6.0, actors=[2])
        fb_refs = fb_engine.maybe_reflect(alice, 3, fb_errors)
        self.assertGreaterEqual(len(fb_refs), 1)
        stages = {e["stage"] for e in fb_errors}
        self.assertIn("importance", stages)
        self.assertIn("daily_plan", stages)
        self.assertIn("reflection_questions", stages)

    def test_ocean_extraction_handles_nested_flat_attributes_and_malformed_values(self):
        mix_agents = social_sim.load_agents(ROOT / "agents_mix" / "agents.jsonl")
        first = mix_agents[0]
        self.assertIn("ocean", first)
        extracted = cognition.extract_ocean_scores(first)
        self.assertEqual(extracted, first["ocean"]["scores"])

        flat = {"id": 2, "ocean": {"O": 4.4, "C": 2.1, "E": 3.7, "A": 4.9, "N": 1.6}}
        self.assertEqual(
            cognition.extract_ocean_scores(flat),
            {"O": 4.4, "C": 2.1, "E": 3.7, "A": 4.9, "N": 1.6},
        )

        attrs_only = {
            "id": 3,
            "attributes": {
                "OCEAN_O": "élevé",
                "OCEAN_C": "faible",
                "OCEAN_E": "moyen",
                "OCEAN_A": "élevé",
                "OCEAN_N": "faible",
            },
        }
        self.assertEqual(
            cognition.extract_ocean_scores(attrs_only),
            {"O": 4.2, "C": 2.0, "E": 3.0, "A": 4.2, "N": 2.0},
        )
        self.assertIn("Personnalité Big Five (OCEAN)", cognition._format_ocean_summary(attrs_only))

        neutral = {"O": 3.0, "C": 3.0, "E": 3.0, "A": 3.0, "N": 3.0}
        malformed_cases = [
            None,
            {"id": 4},
            {"id": 5, "ocean": None},
            {"id": 6, "ocean": "invalid"},
            {"id": 7, "ocean": {"scores": None}},
            {
                "id": 8,
                "ocean": {
                    "scores": {
                        "O": None,
                        "C": "not-a-number",
                        "E": float("nan"),
                        "A": float("inf"),
                        "N": True,
                    }
                },
            },
        ]
        for case in malformed_cases:
            with self.subTest(case=case):
                self.assertEqual(cognition.extract_ocean_scores(case), neutral)
                self.assertEqual(cognition._format_ocean_summary(case), "")

    def test_llm_prompts_include_all_five_ocean_traits_without_truncation(self):
        mix_agents = social_sim.load_agents(ROOT / "agents_mix" / "agents.jsonl")
        agent = mix_agents[0]
        # Verify real mix persona puts Big Five past the 320-char truncation point.
        self.assertGreater(len(agent["persona"]), 900)
        scores = agent["ocean"]["scores"]

        captured: dict[str, list[str]] = {}

        def recording_llm(ag: dict, sys_prompt: str, user_prompt: str, seed: int, max_tokens: int) -> str:
            if "échelle entière de 1 à 10" in sys_prompt:
                captured.setdefault("importance", []).append(user_prompt)
                return "7"
            if "questions de fond" in sys_prompt:
                captured.setdefault("reflection_questions", []).append(user_prompt)
                return "1. Que retenir de ces échanges ?"
            if "réflexion concise" in sys_prompt:
                captured.setdefault("reflection", []).append(user_prompt)
                return "Je reste attentif à mes voisins [m1]."
            if "planning journalier" in sys_prompt:
                captured.setdefault("daily_plan", []).append(user_prompt)
                return (
                    "08:00 | 60 | domicile | petit-déjeuner | calme | préparer ; manger\n"
                    "09:30 | 180 | bureau | travail | dossiers | ouvrir ; traiter\n"
                    "14:30 | 150 | café | rencontre | voisins | arriver ; discuter"
                )
            if "décides si le personnage" in sys_prompt:
                captured.setdefault("react", []).append(user_prompt)
                return "CONTINUE"
            return "CONTINUE"

        cfg = cognition.CognitionConfig(reflect_threshold=10.0, minutes_per_tick=60, plan_enabled=True)
        engine = cognition.CognitionEngine(cfg, llm_caller=recording_llm, seed=3)
        errors: list[dict] = []

        engine.score_importance(agent, "Discussion animée au marché.", "conversation", 1, errors)
        engine.add_memory(agent["id"], 1, "conversation", "Échange 1", 6.0, actors=[2])
        engine.add_memory(agent["id"], 2, "conversation", "Échange 2", 6.0, actors=[2])
        engine.add_memory(agent["id"], 3, "conversation", "Échange 3", 6.0, actors=[2])
        engine.maybe_reflect(agent, 3, errors)
        engine.ensure_daily_plan(agent, 10, random.Random(0), errors)
        engine.react_to_event(agent, "Échange tendu", 10, actors=[2], walked_out=True, errors=errors)
        self.assertEqual(errors, [])

        expected_stages = ("importance", "reflection_questions", "reflection", "daily_plan", "react")
        for stage in expected_stages:
            with self.subTest(stage=stage):
                self.assertIn(stage, captured)
                prompt = captured[stage][0]
                for trait in ("O", "C", "E", "A", "N"):
                    self.assertIn(f"{trait}={scores[trait]:.1f}/5", prompt)

        # Agent without OCEAN data must omit the Big Five summary cleanly.
        base_agent = social_sim.load_agents(ROOT / "agents" / "agents.jsonl")[0]
        self.assertNotIn("ocean", base_agent)
        base_prompts: list[str] = []

        def base_llm(ag: dict, sys_prompt: str, user_prompt: str, seed: int, max_tokens: int) -> str:
            base_prompts.append(user_prompt)
            return "5"

        base_engine = cognition.CognitionEngine(cfg, llm_caller=base_llm, seed=3)
        base_engine.score_importance(base_agent, "Routine simple.", "observation", 1, errors)
        self.assertEqual(len(base_prompts), 1)
        self.assertNotIn("Big Five", base_prompts[0])

    def test_heuristic_cognition_uses_all_five_ocean_dimensions_deterministically(self):
        engine = cognition.CognitionEngine(cognition.CognitionConfig(minutes_per_tick=60), seed=5)

        # O (Openness): high-O varies activities across days; low-O repeats routine.
        high_o = _make_agent(1, "Alice", "O", openness=4.8, extraversion=4.2)
        low_o = _make_agent(2, "Bob", "O", openness=1.5, extraversion=4.2)
        high_o_days = [
            engine._heuristic_daily_plan(high_o, day, random.Random(10), []).items[3].activity
            for day in range(3)
        ]
        low_o_days = [
            engine._heuristic_daily_plan(low_o, day, random.Random(10), []).items[3].activity
            for day in range(3)
        ]
        self.assertEqual(len(set(high_o_days)), 3)
        self.assertEqual(len(set(low_o_days)), 1)
        self.assertEqual(
            high_o_days,
            [engine._heuristic_daily_plan(high_o, day, random.Random(10), []).items[3].activity for day in range(3)],
        )

        # C (Conscientiousness): tighter schedule jitter and stronger resistance to plan disruption.
        high_c = _make_agent(3, "Clara", "C", conscientiousness=5.0)
        low_c = _make_agent(4, "David", "C", conscientiousness=1.2)
        high_c_offsets = {
            abs(engine._heuristic_daily_plan(high_c, 0, random.Random(s), []).items[0].start_minute - 480)
            for s in range(15)
        }
        low_c_offsets = {
            abs(engine._heuristic_daily_plan(low_c, 0, random.Random(s), []).items[0].start_minute - 480)
            for s in range(15)
        }
        self.assertEqual(high_c_offsets, {0})
        self.assertGreater(max(low_c_offsets), 15)
        self.assertEqual(
            engine._heuristic_reaction(walked_out=False, affinity_delta=-0.035, agent=high_c)[0],
            "CONTINUE",
        )
        self.assertEqual(
            engine._heuristic_reaction(walked_out=False, affinity_delta=-0.035, agent=low_c)[0],
            "ADJUST",
        )

        # E (Extraversion): social vs quiet afternoon and social conversation importance.
        high_e = _make_agent(5, "Emma", "E", extraversion=4.7)
        low_e = _make_agent(6, "Félix", "E", extraversion=1.5)
        self.assertEqual(
            engine._heuristic_daily_plan(high_e, 0, random.Random(1), []).items[3].location,
            "café du quartier",
        )
        self.assertEqual(
            engine._heuristic_daily_plan(low_e, 0, random.Random(1), []).items[3].location,
            "parc",
        )
        self.assertGreater(
            engine._heuristic_importance("conversation", agent=high_e),
            engine._heuristic_importance("conversation", agent=low_e),
        )

        # A (Agreeableness): refusal importance and conflict reaction differentiation.
        high_a = _make_agent(7, "Gaëlle", "A", agreeableness=4.8)
        low_a = _make_agent(8, "Henri", "A", agreeableness=1.5, conscientiousness=4.2)
        self.assertGreater(
            engine._heuristic_importance("refusal", affinity_delta=-0.02, agent=high_a),
            engine._heuristic_importance("refusal", affinity_delta=-0.02, agent=low_a),
        )
        high_a_react = engine._heuristic_reaction(
            walked_out=False, affinity_delta=-0.02, agent=high_a, is_refusal=True,
        )
        low_a_react = engine._heuristic_reaction(
            walked_out=False, affinity_delta=-0.02, agent=low_a, is_refusal=True,
        )
        self.assertEqual(high_a_react[0], "ADJUST")
        self.assertIn("apaiser", high_a_react[1])
        self.assertEqual(low_a_react[0], "CONTINUE")

        # N (Neuroticism): stronger negative event weighting and quicker stress reaction.
        high_n = _make_agent(9, "Inès", "N", neuroticism=4.8)
        low_n = _make_agent(10, "Jules", "N", neuroticism=1.4)
        self.assertGreater(
            engine._heuristic_importance("conversation", walked_out=True, affinity_delta=-0.04, agent=high_n),
            engine._heuristic_importance("conversation", walked_out=True, affinity_delta=-0.04, agent=low_n),
        )
        high_n_react = engine._heuristic_reaction(walked_out=False, affinity_delta=-0.02, agent=high_n)
        low_n_react = engine._heuristic_reaction(walked_out=False, affinity_delta=-0.02, agent=low_n)
        self.assertEqual(high_n_react[0], "ADJUST")
        self.assertIn("décompresser", high_n_react[1])
        self.assertEqual(low_n_react[0], "CONTINUE")

        # Missing/malformed ocean degrades to exact neutral (3.0) behavior without raising.
        neutral_agent = _make_agent(11, "Kévin", "Neutral")
        broken_agent = {
            "id": 12,
            "prenom": "Kévin",
            "nom": "Broken",
            "attributes": {"A9": "v1"},
            "ocean": {"scores": {"O": None, "C": "bad", "E": float("nan")}},
            "persona": "Test",
        }
        self.assertEqual(
            engine._heuristic_daily_plan(neutral_agent, 0, random.Random(9), []),
            engine._heuristic_daily_plan(broken_agent, 0, random.Random(9), []),
        )
        self.assertEqual(
            engine._heuristic_importance("conversation", walked_out=True, affinity_delta=-0.03, agent=neutral_agent),
            engine._heuristic_importance("conversation", walked_out=True, affinity_delta=-0.03, agent=broken_agent),
        )
        self.assertEqual(
            engine._heuristic_reaction(walked_out=True, affinity_delta=-0.03, agent=neutral_agent),
            engine._heuristic_reaction(walked_out=True, affinity_delta=-0.03, agent=broken_agent),
        )


class SocialSimCognitionIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name)
        self.agents = [
            _make_agent(1, "Alice", "Martin", age_val="v1", extraversion=4.0),
            _make_agent(2, "Lucas", "Bernard", age_val="v2", extraversion=2.0),
            _make_agent(3, "Chloé", "Petit", age_val="v0", extraversion=3.0),
            _make_agent(4, "Hugo", "Durand", age_val="v1", extraversion=3.5),
        ]
        self.topics = [
            {"id": "t1", "text": "Faut-il réduire la circulation en centre-ville ?", "category": "mobilite",
             "tone": "debat", "sensitive": False},
            {"id": "t2", "text": "Les écoles doivent-elles ouvrir le samedi ?", "category": "education",
             "tone": "debat", "sensitive": False},
        ]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_social_sim_cognition_end_to_end_mock_and_prompt_injection(self):
        sim = social_sim.Simulation(
            self.agents, self.topics, self.out_dir,
            seed=42, provider="mock", model="mock",
            spark_rate=1.0, refusal_rate=0.0, group_rate=0.0,
            min_turns=2, max_turns=2,
            cognition=True, reflect_threshold=10.0, minutes_per_tick=15,
            retrieval_k=3, plan_enabled=True, verbose=False,
        )
        sim.tick = 38  # 09:30 simulated time (38 * 15 min) -> morning block is active
        ev1 = sim.run_conversation(initiator=1, partner=2, topic="t1", turns=2, mode="manual")
        self.assertIn("cognition", ev1)
        self.assertGreaterEqual(ev1["cognition"]["memories_added"], 2)

        # Prepare a second conversation and verify individualized persona prompt injection.
        sim.tick = 40  # 10:00 simulated time -> morning block still active
        job = sim._prepare_conversation(initiator=1, partner=2, topic="t2", turns=2, mode="manual")
        persona_alice = job["sessions"][1]["agent"]["persona"]
        self.assertIn("activité en cours", persona_alice)
        self.assertIn("Souvenirs utiles", persona_alice)

        # Refusal path records refusal memories too.
        sim_ref = social_sim.Simulation(
            self.agents, self.topics, self.out_dir / "refusal",
            seed=5, provider="mock", model="mock",
            refusal_rate=1.0, cognition=True, verbose=False,
        )
        sim_ref.tick = 1
        ev_ref = sim_ref.run_conversation(initiator=1, partner=2, topic="t1", turns=2, mode="manual")
        self.assertEqual(ev_ref["type"], "refusal")
        self.assertIn("cognition", ev_ref)
        assert sim_ref.cognition_engine is not None
        self.assertTrue(any(m.kind == "refusal" for m in sim_ref.cognition_engine.state_for(1).memories))
        self.assertTrue(any(m.kind == "refusal" for m in sim_ref.cognition_engine.state_for(2).memories))

        # Verify config.json records cognition flags.
        cfg = json.loads((self.out_dir / "config.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg["cognition"])
        self.assertEqual(cfg["reflect_threshold"], 10.0)
        self.assertEqual(cfg["retrieval_k"], 3)
        self.assertTrue(cfg["plan_enabled"])

    def test_social_sim_cognition_parallel_determinism(self):
        dir1 = self.out_dir / "seq"
        dir2 = self.out_dir / "par"
        kwargs = dict(
            seed=123, provider="mock", model="mock",
            spark_rate=1.0, refusal_rate=0.0, group_rate=0.0,
            min_turns=2, max_turns=2, conversations_per_tick=2,
            cognition=True, reflect_threshold=12.0, verbose=False,
        )
        sim_seq = social_sim.Simulation(self.agents, self.topics, dir1, parallel=1, **kwargs)
        sim_par = social_sim.Simulation(self.agents, self.topics, dir2, parallel=2, **kwargs)
        sim_seq.run(max_ticks=4)
        sim_par.run(max_ticks=4)

        s1 = json.loads((dir1 / "state.json").read_text(encoding="utf-8"))
        s2 = json.loads((dir2 / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(s1["cognition"], s2["cognition"])
        self.assertEqual(s1["stats"], s2["stats"])

    def test_social_sim_cognition_cancelled_talk_has_no_side_effect(self):
        sim = social_sim.Simulation(
            self.agents, self.topics, self.out_dir,
            seed=9, provider="mock", model="mock",
            refusal_rate=0.0, min_turns=4, max_turns=4,
            cognition=True, verbose=False,
        )
        sim.tick = 1
        assert sim.cognition_engine is not None
        before = sim.cognition_engine.to_dict()
        cancel = threading.Event()

        def stop_after_first(_turn: dict) -> None:
            cancel.set()

        ev = sim.run_conversation(
            initiator=1, partner=2, topic="t1", turns=4, mode="manual",
            live={"cancel": cancel, "on_turn": stop_after_first},
        )
        self.assertTrue(ev["cancelled"])
        after = sim.cognition_engine.to_dict()
        self.assertEqual(before, after)

    def test_social_sim_cognition_resume_and_legacy_state_compat(self):
        run_dir = self.out_dir / "resume_run"
        sim1 = social_sim.Simulation(
            self.agents, self.topics, run_dir,
            seed=77, provider="mock", model="mock",
            spark_rate=1.0, refusal_rate=0.0, group_rate=0.0,
            min_turns=2, max_turns=2, cognition=True, reflect_threshold=15.0,
            verbose=False,
        )
        sim1.run(max_ticks=3)
        saved = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertIn("cognition", saved)

        sim2 = social_sim.Simulation(
            self.agents, self.topics, run_dir,
            seed=77, provider="mock", model="mock",
            spark_rate=1.0, refusal_rate=0.0, group_rate=0.0,
            min_turns=2, max_turns=2, cognition=True, reflect_threshold=15.0,
            resume=saved, verbose=False,
        )
        assert sim2.cognition_engine is not None
        self.assertEqual(sim2.cognition_engine.to_dict(), saved["cognition"])

        # Legacy state.json without "cognition" must load cleanly.
        legacy = {k: v for k, v in saved.items() if k != "cognition"}
        sim3 = social_sim.Simulation(
            self.agents, self.topics, self.out_dir / "legacy_run",
            seed=77, provider="mock", model="mock",
            cognition=True, resume=legacy, verbose=False,
        )
        assert sim3.cognition_engine is not None
        self.assertEqual(sim3.cognition_engine.states, {})

    def test_write_state_is_atomic_and_leaves_no_temp_file(self):
        for enabled in (False, True):
            with self.subTest(cognition=enabled):
                out_dir = self.out_dir / str(enabled)
                state_path = out_dir / "state.json"
                sim = social_sim.Simulation(
                    self.agents, self.topics, out_dir,
                    seed=3, provider="mock", model="mock", cognition=enabled, verbose=False,
                )
                with mock.patch("social_sim.os.replace", wraps=social_sim.os.replace) as replace:
                    sim.write_state()
                    replace.assert_called_once_with(
                        out_dir / f"state.json.tmp.{social_sim.os.getpid()}", state_path,
                    )
                self.assertEqual(list(out_dir.glob("state.json.tmp.*")), [])
                previous = state_path.read_bytes()

                sim.tick += 1
                with mock.patch("social_sim.os.replace", side_effect=PermissionError("state locked")):
                    with self.assertRaisesRegex(PermissionError, "state locked"):
                        sim.write_state()
                self.assertEqual(state_path.read_bytes(), previous)
                self.assertEqual(list(out_dir.glob("state.json.tmp.*")), [])

                sim.write_state()
                self.assertEqual(json.loads(state_path.read_text(encoding="utf-8"))["tick"], sim.tick)

    def test_non_mock_cognition_fallback_records_errors_without_crashing(self):
        def fake_respond(agent, history, provider, model, **kwargs):
            prompt = agent["persona"]
            if "échelle entière" in prompt or "questions de fond" in prompt or "planning journalier" in prompt:
                raise chat_agent.LLMError("simulated cognition outage")
            return "Je pense que les transports en commun sont essentiels."

        sim = social_sim.Simulation(
            self.agents, self.topics, self.out_dir,
            seed=11, provider="ollama", model="fake-local",
            refusal_rate=0.0, min_turns=2, max_turns=2,
            cognition=True, reflect_threshold=50.0, verbose=False,
        )
        sim.tick = 1
        with mock.patch("social_sim.chat_agent.respond", side_effect=fake_respond):
            ev = sim.run_conversation(initiator=1, partner=2, topic="t1", turns=2, mode="manual")
        self.assertEqual(ev["type"], "conversation")
        self.assertIn("cognition", ev)
        self.assertGreater(len(ev["cognition"]["errors"]), 0)
        self.assertGreater(len(ev["errors"]), 0)
        self.assertEqual(len(ev["transcript"]), 2)

    def test_cli_cognition_flags_and_resume(self):
        run_dir = self.out_dir / "cli_run"
        state_path = run_dir / "state.json"

        def run_cli(*args: str) -> dict:
            proc = subprocess.run([
                sys.executable, str(ROOT / "tools" / "social_sim.py"),
                "--provider", "mock", "--limit", "4", "--quiet",
                "--spark-rate", "1", "--refusal-rate", "0", "--tick-seconds", "0",
                *args,
            ], capture_output=True, encoding="utf-8", check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(state_path.read_text(encoding="utf-8"))

        state = run_cli(
            "--max-ticks", "2", "--cognition", "--reflect-threshold", "12", "--minutes-per-tick", "20",
            "--retrieval-k", "4", "--no-planning", "--out", str(self.out_dir), "--run-id", "cli_run",
        )
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg["cognition"])
        self.assertEqual(cfg["dataset"], "mix")
        self.assertEqual(cfg["agents_path"], "agents_mix/agents.jsonl")
        self.assertEqual(cfg["reflect_threshold"], 12.0)
        self.assertEqual(cfg["minutes_per_tick"], 20)
        self.assertEqual(cfg["retrieval_k"], 4)
        self.assertFalse(cfg["plan_enabled"])
        saved = state["cognition"]
        self.assertTrue(saved["agents"])

        for flags in ((), ("--cognition",)):
            with self.subTest(resume_flags=flags):
                resumed = run_cli("--resume", str(run_dir), "--max-ticks", "0", *flags)
                self.assertEqual(resumed["cognition"], saved)

        resumed = run_cli("--resume", str(state_path), "--max-ticks", "0", "--retrieval-k", "5", "--planning")
        self.assertEqual(resumed["cognition"]["agents"], saved["agents"])
        self.assertEqual(resumed["cognition"]["config"], {
            **saved["config"], "retrieval_k": 5, "plan_enabled": True,
        })

        del state["cognition"]
        state_path.write_text(json.dumps(state), encoding="utf-8")
        self.assertNotIn("cognition", run_cli("--resume", str(state_path), "--max-ticks", "0"))
        legacy = run_cli("--resume", str(state_path), "--max-ticks", "0", "--cognition")
        self.assertEqual(legacy["cognition"]["agents"], {})
        self.assertEqual(legacy["cognition"]["config"]["reflect_threshold"], 50.0)

    def test_dataset_resolution_and_ocean_multi_agent_simulation_never_uses_base(self):
        # Resolver precedence and fallback unit checks.
        path_default, label_default, warn_default = social_sim.resolve_agents_source(
            None, None, cognition=False,
        )
        self.assertEqual((path_default, label_default, warn_default), (social_sim.DATASETS["base"], "base", None))

        path_cog, label_cog, warn_cog = social_sim.resolve_agents_source(
            None, None, cognition=True,
        )
        self.assertEqual((path_cog, label_cog, warn_cog), (social_sim.DATASETS["mix"], "mix", None))

        # Explicit --agents takes precedence over --dataset and --cognition.
        custom = ROOT / "agents_ocean" / "agents.jsonl"
        path_exp, label_exp, warn_exp = social_sim.resolve_agents_source(
            custom, "base", cognition=True,
        )
        self.assertEqual((path_exp, label_exp, warn_exp), (custom, "ocean", None))

        # Missing explicit --dataset fails fast instead of silently falling back to base.
        missing_mix = self.out_dir / "missing_mix.jsonl"
        with mock.patch.dict(social_sim.DATASETS, {"mix": missing_mix}):
            with self.assertRaises(SystemExit):
                social_sim.resolve_agents_source(None, "mix", cognition=True)
            # Implicit --cognition falls back to base with a clear warning when mix is absent.
            fb_path, fb_label, fb_warn = social_sim.resolve_agents_source(None, None, cognition=True)
            self.assertEqual((fb_path, fb_label), (social_sim.DATASETS["base"], "base"))
            self.assertIsNotNone(fb_warn)

        # CLI multi-agent OCEAN simulation tests: must NEVER load 'base'.
        for run_name, extra_flags, expected_dataset, expected_rel in (
            ("ocean_default_cognition", ["--cognition"], "mix", "agents_mix/agents.jsonl"),
            ("ocean_explicit_dataset", ["--cognition", "--dataset", "ocean"], "ocean", "agents_ocean/agents.jsonl"),
        ):
            with self.subTest(run_name=run_name):
                run_dir = self.out_dir / run_name
                proc = subprocess.run([
                    sys.executable, str(ROOT / "tools" / "social_sim.py"),
                    "--provider", "mock", "--limit", "6", "--max-ticks", "3",
                    "--spark-rate", "1", "--refusal-rate", "0", "--tick-seconds", "0",
                    "--seed", "42", "--out", str(self.out_dir), "--run-id", run_name,
                    *extra_flags,
                ], capture_output=True, encoding="utf-8", check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(expected_dataset, proc.stdout)
                cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                self.assertNotEqual(cfg["dataset"], "base")
                self.assertEqual(cfg["dataset"], expected_dataset)
                self.assertEqual(cfg["agents_path"], expected_rel)

                loaded_agents = social_sim.load_agents(ROOT / expected_rel)
                self.assertTrue(all(isinstance(a.get("ocean", {}).get("scores"), dict) for a in loaded_agents))
                state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                self.assertTrue(state["cognition"]["agents"])

        # Non-cognition CLI without --dataset/--agents retains backward-compatible 'base'.
        base_run = self.out_dir / "non_cognition_default"
        proc_base = subprocess.run([
            sys.executable, str(ROOT / "tools" / "social_sim.py"),
            "--provider", "mock", "--limit", "4", "--max-ticks", "1",
            "--spark-rate", "1", "--refusal-rate", "0", "--tick-seconds", "0",
            "--quiet", "--out", str(self.out_dir), "--run-id", "non_cognition_default",
        ], capture_output=True, encoding="utf-8", check=False)
        self.assertEqual(proc_base.returncode, 0, proc_base.stderr)
        cfg_base = json.loads((base_run / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_base["dataset"], "base")
        self.assertEqual(cfg_base["agents_path"], "agents/agents.jsonl")


if __name__ == "__main__":
    unittest.main()
