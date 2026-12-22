#!/usr/bin/env python3
"""Generative Agents cognitive architecture (stdlib only).

Provides an opt-in, pluggable cognitive layer per synthetic agent:
  - Individual memory stream (`MemoryRecord`) with bounded pruning.
  - Three-factor retrieval: normalized Recency + Importance + Relevance
    (TF-IDF cosine similarity blended with actor and topic overlap).
  - Threshold-triggered reflection with verified `evidence_ids` provenance and
    support for second-order reflections over earlier reflections.
  - Hierarchical daily planning (`DailyPlan` / `PlanItem`) driven by a
    simulated clock, plus dynamic reaction to conversations and refusals.

LLM policy:
  - When `llm_caller` is provided (non-`mock` providers), importance scoring,
    reflection, daily planning, and event reaction call the LLM first.
  - When `llm_caller` is None (`mock` provider), deterministic heuristics run
    silently without logging errors.
  - On any exception or unparseable LLM response, a structured error record
    (`{"stage", "agent", "tick", "error"}`) is appended to the operation's
    error list and execution gracefully falls back to deterministic heuristics.
"""
from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

# Callable signature: (agent, system_prompt, user_prompt, seed, max_tokens) -> str
LLMCaller = Callable[[dict, str, str, int, int], str]

VALID_MEMORY_KINDS = ("observation", "conversation", "refusal", "reflection", "plan")
VALID_PLAN_STATUSES = ("planned", "active", "completed", "adjusted", "skipped")
ACCUMULATED_KINDS = ("observation", "conversation", "refusal")
OCEAN_TRAITS = ("O", "C", "E", "A", "N")
_OCEAN_NEUTRAL = 3.0
_OCEAN_LABELS_FR = {
    "O": "Ouverture",
    "C": "Conscienciosité",
    "E": "Extraversion",
    "A": "Agréabilité",
    "N": "Névrosisme",
}
_OCEAN_LEVEL_TO_SCORE = {
    "faible": 2.0,
    "bas": 2.0,
    "low": 2.0,
    "moyen": 3.0,
    "medium": 3.0,
    "modere": 3.0,
    "eleve": 4.2,
    "haut": 4.2,
    "high": 4.2,
}

_STOPWORDS = frozenset({
    # French
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "mais",
    "est", "sont", "etait", "etre", "avoir", "ai", "as", "avons", "avez", "ont",
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "me", "te", "se", "lui", "leur", "leurs", "ce", "cet", "cette", "ces",
    "mon", "ton", "son", "ma", "ta", "sa", "mes", "tes", "ses", "nos", "vos",
    "que", "qui", "quoi", "dont", "ne", "pas", "plus", "pour", "par", "sur",
    "sous", "dans", "avec", "sans", "chez", "vers", "au", "aux", "en", "si",
    "tout", "tous", "toute", "toutes", "bien", "mal", "tres", "trop", "peu",
    "comme", "meme", "aussi", "apres", "avant", "donc", "car", "ni", "y",
    # English
    "the", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "to", "of", "in", "on", "at",
    "for", "with", "by", "from", "as", "it", "this", "that", "these", "those",
    "not", "no", "so", "if", "then", "about", "into", "over", "after", "before",
})

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_INT_1_10_RE = re.compile(r"\b(10|[1-9])\b")
_MEM_ID_RE = re.compile(r"\b(m\d+)\b")
_TIME_RE = re.compile(r"(\d{1,2})\s*[:hH]\s*(\d{2})")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _tokenize(text: str) -> list[str]:
    """Accent-folded lowercase tokenizer with minimal stopword filtering."""
    normalized = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return [tok for tok in _WORD_RE.findall(stripped.lower()) if tok not in _STOPWORDS]


def _format_minute(minute_of_day: int) -> str:
    minute = max(0, min(1439, int(minute_of_day)))
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _sim_day_and_minute(tick: int, minutes_per_tick: int) -> tuple[int, int]:
    total = max(0, int(tick)) * minutes_per_tick
    return total // 1440, total % 1440


def _agent_label(agent: dict | None, aid: int | None = None) -> str:
    if isinstance(agent, dict):
        prenom = str(agent.get("prenom") or "").strip()
        nom = str(agent.get("nom") or "").strip()
        full = f"{prenom} {nom}".strip()
        if full:
            return full
    return f"agent #{aid}" if aid is not None else "quelqu'un"


def _fold_ascii_lower(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return stripped.strip().lower()


def _parse_ocean_score(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return _clamp(parsed, 1.0, 5.0)


def _extract_ocean_scores(agent: dict | None) -> tuple[dict[str, float], bool]:
    """Extract normalized [1, 5] Big Five scores from an agent record.

    Handles nested ``ocean["scores"]``, flat ``ocean`` dicts, and categorical
    ``attributes["OCEAN_*"]`` fallbacks. Missing or malformed entries default
    safely to neutral ``3.0`` without raising.
    """
    scores = {trait: _OCEAN_NEUTRAL for trait in OCEAN_TRAITS}
    if not isinstance(agent, dict):
        return scores, False

    raw_ocean = agent.get("ocean")
    score_map: dict | None = None
    if isinstance(raw_ocean, dict):
        nested = raw_ocean.get("scores")
        score_map = nested if isinstance(nested, dict) else raw_ocean

    attrs = agent.get("attributes")
    attr_map = attrs if isinstance(attrs, dict) else {}

    has_ocean = False
    for trait in OCEAN_TRAITS:
        parsed = _parse_ocean_score(score_map.get(trait)) if isinstance(score_map, dict) else None
        if parsed is not None:
            scores[trait] = parsed
            has_ocean = True
            continue
        raw_level = attr_map.get(f"OCEAN_{trait}")
        if isinstance(raw_level, str) and raw_level.strip():
            mapped = _OCEAN_LEVEL_TO_SCORE.get(_fold_ascii_lower(raw_level))
            if mapped is not None:
                scores[trait] = mapped
                has_ocean = True
    return scores, has_ocean


def extract_ocean_scores(agent: dict | None) -> dict[str, float]:
    """Return a full O/C/E/A/N float mapping in [1.0, 5.0], defaulting to 3.0."""
    scores, _ = _extract_ocean_scores(agent)
    return scores


def _ocean_level_label(agent: dict | None, trait: str, score: float) -> str:
    if isinstance(agent, dict):
        attrs = agent.get("attributes")
        if isinstance(attrs, dict):
            raw_level = attrs.get(f"OCEAN_{trait}")
            if isinstance(raw_level, str) and raw_level.strip():
                return raw_level.strip()
    if score >= 3.6:
        return "élevé"
    if score <= 2.4:
        return "faible"
    return "moyen"


def _format_ocean_summary(agent: dict | None) -> str:
    """Format a compact one-line Big Five summary for LLM prompts, or '' if absent."""
    scores, has_ocean = _extract_ocean_scores(agent)
    if not has_ocean:
        return ""
    parts = [
        f"{trait}={scores[trait]:.1f}/5 ({_ocean_level_label(agent, trait, scores[trait])}, {_OCEAN_LABELS_FR[trait]})"
        for trait in OCEAN_TRAITS
    ]
    return "Personnalité Big Five (OCEAN) : " + ", ".join(parts) + "."


def _normalize_factors(values: list[float]) -> list[float]:
    """Min-max normalize when spread exists; preserve direct [0, 1] values otherwise."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        span = hi - lo
        return [(v - lo) / span for v in values]
    return [_clamp(v, 0.0, 1.0) for v in values]


def _doc_frequencies(token_lists: list[list[str]]) -> Counter[str]:
    df: Counter[str] = Counter()
    for tokens in token_lists:
        for tok in set(tokens):
            df[tok] += 1
    return df


def _tfidf_cosine(
    query_tokens: list[str],
    doc_tokens: list[str],
    df: Counter[str],
    n_docs: int,
) -> float:
    if not query_tokens or not doc_tokens or n_docs <= 0:
        return 0.0
    q_counts = Counter(query_tokens)
    d_counts = Counter(doc_tokens)
    common = set(q_counts) & set(d_counts)
    if not common:
        return 0.0

    def _idf(tok: str) -> float:
        return math.log((1.0 + n_docs) / (1.0 + df.get(tok, 0))) + 1.0

    dot = sum(q_counts[t] * d_counts[t] * (_idf(t) ** 2) for t in common)
    q_norm = math.sqrt(sum((c * _idf(t)) ** 2 for t, c in q_counts.items()))
    d_norm = math.sqrt(sum((c * _idf(t)) ** 2 for t, c in d_counts.items()))
    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return _clamp(dot / (q_norm * d_norm), 0.0, 1.0)


def _compute_relevance(
    query_tokens: list[str],
    mem: MemoryRecord,
    doc_tokens: list[str],
    df: Counter[str],
    n_docs: int,
    query_actors: set[int],
    query_topic_id: str | None,
) -> float:
    score = _tfidf_cosine(query_tokens, doc_tokens, df, n_docs)
    if query_actors and mem.actors:
        overlap = len(query_actors & set(mem.actors))
        if overlap > 0:
            score += 0.25 * (overlap / len(query_actors))
    if query_topic_id and mem.topic_id and mem.topic_id == query_topic_id:
        score += 0.25
    return _clamp(score, 0.0, 1.0)


def _mem_numeric_id(mem_id: str) -> int:
    if mem_id.startswith("m") and mem_id[1:].isdigit():
        return int(mem_id[1:])
    return 0


def _error_record(stage: str, agent: dict, tick: int, exc: Exception | str) -> dict:
    return {
        "stage": stage,
        "agent": int(agent["id"]),
        "tick": int(tick),
        "error": str(exc)[:300],
    }


def _truncate_text(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)].rstrip() + "…"


# ------------------------------------------------------------------ data model

@dataclass
class CognitionConfig:
    recency_decay: float = 0.995
    minutes_per_tick: int = 15
    w_recency: float = 1.0
    w_importance: float = 1.0
    w_relevance: float = 1.0
    retrieval_k: int = 5
    reflect_threshold: float = 50.0
    reflect_recent_n: int = 50
    reflect_questions: int = 3
    max_memories_per_agent: int = 200
    plan_enabled: bool = True

    def __post_init__(self) -> None:
        if self.minutes_per_tick <= 0:
            raise ValueError("minutes_per_tick must be positive.")
        if not 0.0 < self.recency_decay <= 1.0:
            raise ValueError("recency_decay must be in (0, 1].")
        if self.retrieval_k < 1:
            raise ValueError("retrieval_k must be >= 1.")
        if not math.isfinite(self.reflect_threshold) or self.reflect_threshold <= 0:
            raise ValueError("reflect_threshold must be finite and > 0.")
        for name in ("w_recency", "w_importance", "w_relevance"):
            weight = getattr(self, name)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"{name} must be finite and >= 0.")
        if self.reflect_recent_n < 1:
            raise ValueError("reflect_recent_n must be >= 1.")
        if self.reflect_questions < 1:
            raise ValueError("reflect_questions must be >= 1.")
        if self.max_memories_per_agent < 10:
            raise ValueError("max_memories_per_agent must be >= 10.")


@dataclass
class MemoryRecord:
    id: str
    tick: int
    sim_minute: int
    kind: str
    content: str
    importance: float
    last_accessed_tick: int
    actors: list[int] = field(default_factory=list)
    topic_id: str | None = None
    evidence_ids: list[str] = field(default_factory=list)
    importance_source: str = "heuristic"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tick": self.tick,
            "sim_minute": self.sim_minute,
            "kind": self.kind,
            "content": self.content,
            "importance": round(self.importance, 2),
            "last_accessed_tick": self.last_accessed_tick,
            "actors": list(self.actors),
            "topic_id": self.topic_id,
            "evidence_ids": list(self.evidence_ids),
            "importance_source": self.importance_source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> MemoryRecord | None:
        if not isinstance(data, dict):
            return None
        mid = str(data.get("id") or "").strip()
        content = str(data.get("content") or "").strip()
        if not mid or not content:
            return None
        kind = str(data.get("kind") or "observation")
        if kind not in VALID_MEMORY_KINDS:
            kind = "observation"
        try:
            tick = max(0, int(data.get("tick") or 0))
            sim_minute = max(0, int(data.get("sim_minute") or 0))
            importance = _clamp(float(data.get("importance") or 5.0), 1.0, 10.0)
            last_accessed = max(0, int(data.get("last_accessed_tick") or tick))
        except (TypeError, ValueError):
            return None
        actors: list[int] = []
        for raw_aid in data.get("actors") or []:
            try:
                actors.append(int(raw_aid))
            except (TypeError, ValueError):
                continue
        topic_id = data.get("topic_id")
        topic_id = str(topic_id) if topic_id not in (None, "") else None
        evidence_ids = [str(eid) for eid in (data.get("evidence_ids") or []) if str(eid).strip()]
        source = str(data.get("importance_source") or "heuristic")
        if source not in ("llm", "heuristic"):
            source = "heuristic"
        return cls(
            id=mid,
            tick=tick,
            sim_minute=sim_minute,
            kind=kind,
            content=content,
            importance=importance,
            last_accessed_tick=last_accessed,
            actors=actors,
            topic_id=topic_id,
            evidence_ids=evidence_ids,
            importance_source=source,
        )


@dataclass
class PlanItem:
    start_minute: int
    duration_minutes: int
    activity: str
    location: str
    status: str = "planned"
    detail: str = ""
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start_minute": self.start_minute,
            "duration_minutes": self.duration_minutes,
            "activity": self.activity,
            "location": self.location,
            "status": self.status,
            "detail": self.detail,
            "steps": list(self.steps),
        }

    @classmethod
    def from_dict(cls, data: dict) -> PlanItem | None:
        if not isinstance(data, dict):
            return None
        activity = str(data.get("activity") or "").strip()
        if not activity:
            return None
        try:
            start_minute = max(0, min(1439, int(data.get("start_minute") or 0)))
            duration = max(5, min(1440, int(data.get("duration_minutes") or 60)))
        except (TypeError, ValueError):
            return None
        location = str(data.get("location") or "quartier").strip()
        status = str(data.get("status") or "planned")
        if status not in VALID_PLAN_STATUSES:
            status = "planned"
        detail = str(data.get("detail") or "").strip()
        raw_steps = data.get("steps")
        steps = [s for s in raw_steps if isinstance(s, str) and s.strip()] if isinstance(raw_steps, list) else []
        return cls(
            start_minute=start_minute,
            duration_minutes=duration,
            activity=activity,
            location=location,
            status=status,
            detail=detail,
            steps=steps,
        )


@dataclass
class DailyPlan:
    day: int
    items: list[PlanItem] = field(default_factory=list)
    source: str = "heuristic"

    def to_dict(self) -> dict:
        return {
            "day": self.day,
            "items": [item.to_dict() for item in self.items],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DailyPlan | None:
        if not isinstance(data, dict):
            return None
        try:
            day = max(0, int(data.get("day") or 0))
        except (TypeError, ValueError):
            return None
        items: list[PlanItem] = []
        for raw_item in data.get("items") or []:
            parsed = PlanItem.from_dict(raw_item)
            if parsed is not None:
                items.append(parsed)
        if not items:
            return None
        source = str(data.get("source") or "heuristic")
        if source not in ("llm", "heuristic"):
            source = "heuristic"
        return cls(day=day, items=items, source=source)


@dataclass
class AgentCognition:
    agent_id: int
    memories: list[MemoryRecord] = field(default_factory=list)
    next_mem_no: int = 1
    importance_accumulator: float = 0.0
    current_plan: DailyPlan | None = None

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "next_mem_no": self.next_mem_no,
            "importance_accumulator": round(self.importance_accumulator, 2),
            "memories": [m.to_dict() for m in self.memories],
            "current_plan": self.current_plan.to_dict() if self.current_plan else None,
        }

    @classmethod
    def from_dict(cls, agent_id: int, data: dict) -> AgentCognition:
        memories: list[MemoryRecord] = []
        max_no = 0
        for raw in (data.get("memories") or []):
            rec = MemoryRecord.from_dict(raw)
            if rec is not None:
                memories.append(rec)
                max_no = max(max_no, _mem_numeric_id(rec.id))
        try:
            next_mem_no = max(max_no + 1, int(data.get("next_mem_no") or 1))
        except (TypeError, ValueError):
            next_mem_no = max_no + 1
        try:
            accumulator = max(0.0, float(data.get("importance_accumulator") or 0.0))
        except (TypeError, ValueError):
            accumulator = 0.0
        plan = DailyPlan.from_dict(data["current_plan"]) if isinstance(data.get("current_plan"), dict) else None
        return cls(
            agent_id=agent_id,
            memories=memories,
            next_mem_no=next_mem_no,
            importance_accumulator=accumulator,
            current_plan=plan,
        )


# --------------------------------------------------------------- parsers

def _parse_importance(text: str) -> float | None:
    match = _INT_1_10_RE.search(text or "")
    if not match:
        return None
    return float(int(match.group(1)))


_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+")


def _parse_questions(text: str, limit: int) -> list[str]:
    questions: list[str] = []
    for raw_line in (text or "").splitlines():
        line = _LIST_PREFIX_RE.sub("", raw_line.strip()).strip()
        if len(line) < 8:
            continue
        questions.append(line)
        if len(questions) >= limit:
            break
    return questions


def _parse_reflection(text: str, valid_ids: set[str]) -> tuple[str, list[str]] | None:
    cleaned = " ".join((text or "").split())
    if len(cleaned) < 10:
        return None
    cited = [mid for mid in _MEM_ID_RE.findall(cleaned) if mid in valid_ids]
    # Deduplicate preserving order
    seen: set[str] = set()
    unique_cited: list[str] = []
    for mid in cited:
        if mid not in seen:
            seen.add(mid)
            unique_cited.append(mid)
    return cleaned, unique_cited


def _parse_daily_plan(text: str) -> list[PlanItem]:
    items: list[PlanItem] = []
    for raw_line in (text or "").splitlines():
        line = _LIST_PREFIX_RE.sub("", raw_line.strip()).strip()
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 6:
            continue
        time_match = _TIME_RE.search(parts[0])
        if not time_match:
            continue
        hour, minute = int(time_match.group(1)), int(time_match.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            continue
        dur_digits = re.search(r"\d+", parts[1])
        if not dur_digits:
            continue
        duration = max(5, min(720, int(dur_digits.group(0))))
        location = parts[2] or "quartier"
        activity = parts[3]
        detail = parts[4]
        steps = [_truncate_text(step.strip(), 80) for step in parts[5].split(";") if step.strip()]
        if not activity or len(steps) < 2:
            continue
        items.append(PlanItem(
            start_minute=hour * 60 + minute,
            duration_minutes=duration,
            activity=_truncate_text(activity, 80),
            location=_truncate_text(location, 50),
            status="planned",
            detail=_truncate_text(detail, 140),
            steps=steps[:3],
        ))
    items.sort(key=lambda it: it.start_minute)
    return items[:8]


def _parse_reaction(text: str) -> tuple[str, str, str] | None:
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("CONTINUE"):
            return ("CONTINUE", "", "")
        if upper.startswith("ADJUST"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2 and parts[1]:
                reason = parts[2] if len(parts) >= 3 else ""
                return ("ADJUST", _truncate_text(parts[1], 80), _truncate_text(reason, 120))
    return None


# --------------------------------------------------------------- orchestrator

class CognitionEngine:
    """Manages memory streams, retrieval, reflection, and daily plans for agents."""

    def __init__(
        self,
        config: CognitionConfig | None = None,
        *,
        llm_caller: LLMCaller | None = None,
        seed: int = 0,
        agent_names: dict[int, str] | None = None,
    ):
        self.config = config or CognitionConfig()
        self.llm_caller = llm_caller
        self.seed = int(seed)
        self.agent_names: dict[int, str] = dict(agent_names or {})
        self.states: dict[int, AgentCognition] = {}

    def state_for(self, agent_id: int) -> AgentCognition:
        aid = int(agent_id)
        if aid not in self.states:
            self.states[aid] = AgentCognition(agent_id=aid)
        return self.states[aid]

    # ----- LLM helper

    def _call_llm(
        self,
        stage: str,
        agent: dict,
        system_prompt: str,
        user_prompt: str,
        tick: int,
        salt: int,
        max_tokens: int,
        errors: list[dict],
    ) -> str | None:
        if self.llm_caller is None:
            return None
        call_seed = self.seed + int(agent["id"]) * 1009 + int(tick) * 37 + salt
        try:
            return self.llm_caller(agent, system_prompt, user_prompt, call_seed, max_tokens)
        except Exception as exc:  # noqa: BLE001 - intentional graceful fallback boundary
            errors.append(_error_record(stage, agent, tick, exc))
            return None

    # ----- memory stream & pruning

    def score_importance(
        self,
        agent: dict,
        content: str,
        kind: str,
        tick: int,
        errors: list[dict],
        *,
        walked_out: bool = False,
        affinity_delta: float = 0.0,
        opinion_shift: float = 0.0,
        salt: int = 1,
    ) -> tuple[float, str]:
        """Score memory importance in [1, 10], LLM-first with heuristic fallback."""
        heuristic = self._heuristic_importance(
            kind,
            walked_out=walked_out,
            affinity_delta=affinity_delta,
            opinion_shift=opinion_shift,
            agent=agent,
        )
        if self.llm_caller is None:
            return heuristic, "heuristic"

        sys_prompt = (
            "Tu évalues l'importance d'un souvenir sur une échelle entière de 1 à 10 "
            "(1 = routine banale, 10 = événement marquant ou rupture). "
            "Réponds uniquement par un nombre entier entre 1 et 10."
        )
        ocean_summary = _format_ocean_summary(agent)
        ocean_block = f"\n{ocean_summary}" if ocean_summary else ""
        user_prompt = (
            f"Souvenir de {_agent_label(agent)} ({kind}) : {content}"
            f"{ocean_block}\nImportance (1-10) :"
        )
        raw = self._call_llm("importance", agent, sys_prompt, user_prompt, tick, salt, 16, errors)
        if raw is None:
            return heuristic, "heuristic"
        parsed = _parse_importance(raw)
        if parsed is None:
            errors.append(_error_record("importance", agent, tick, f"unparseable importance: {raw!r}"))
            return heuristic, "heuristic"
        return _clamp(parsed, 1.0, 10.0), "llm"

    @staticmethod
    def _heuristic_importance(
        kind: str,
        *,
        walked_out: bool = False,
        affinity_delta: float = 0.0,
        opinion_shift: float = 0.0,
        agent: dict | None = None,
    ) -> float:
        base = {
            "observation": 3.0,
            "plan": 3.0,
            "conversation": 5.0,
            "refusal": 6.0,
            "reflection": 7.0,
        }.get(kind, 4.0)
        if walked_out:
            base += 3.0
        base += min(2.0, abs(affinity_delta) * 25.0)
        base += min(1.5, abs(opinion_shift) * 10.0)

        scores = extract_ocean_scores(agent)
        o_dev = scores["O"] - _OCEAN_NEUTRAL
        c_dev = scores["C"] - _OCEAN_NEUTRAL
        e_dev = scores["E"] - _OCEAN_NEUTRAL
        a_dev = scores["A"] - _OCEAN_NEUTRAL
        n_dev = scores["N"] - _OCEAN_NEUTRAL

        is_negative = walked_out or kind == "refusal" or affinity_delta < 0.0
        if is_negative:
            base += n_dev * 0.6
        if walked_out:
            base += n_dev * 0.3
        if kind == "refusal" or walked_out or affinity_delta < -0.01:
            base += a_dev * 0.4
        if kind == "conversation":
            base += e_dev * 0.25
        if kind == "reflection" or abs(opinion_shift) > 0.01:
            base += o_dev * 0.35
        if kind == "plan":
            base += c_dev * 0.35

        return _clamp(round(base, 1), 1.0, 10.0)

    def add_memory(
        self,
        agent_id: int,
        tick: int,
        kind: str,
        content: str,
        importance: float,
        *,
        actors: list[int] | None = None,
        topic_id: str | None = None,
        evidence_ids: list[str] | None = None,
        importance_source: str = "heuristic",
    ) -> MemoryRecord:
        state = self.state_for(agent_id)
        if kind not in VALID_MEMORY_KINDS:
            kind = "observation"
        mem_id = f"m{state.next_mem_no}"
        state.next_mem_no += 1
        rec = MemoryRecord(
            id=mem_id,
            tick=max(0, int(tick)),
            sim_minute=max(0, int(tick)) * self.config.minutes_per_tick,
            kind=kind,
            content=str(content).strip(),
            importance=_clamp(importance, 1.0, 10.0),
            last_accessed_tick=max(0, int(tick)),
            actors=sorted({int(a) for a in (actors or [])}),
            topic_id=str(topic_id) if topic_id else None,
            evidence_ids=[str(eid) for eid in (evidence_ids or []) if str(eid).strip()],
            importance_source=importance_source if importance_source in ("llm", "heuristic") else "heuristic",
        )
        state.memories.append(rec)
        if kind in ACCUMULATED_KINDS:
            state.importance_accumulator += rec.importance
        if len(state.memories) > self.config.max_memories_per_agent:
            self._prune_memories(state)
        return rec

    def _prune_memories(self, state: AgentCognition) -> None:
        limit = self.config.max_memories_per_agent
        if len(state.memories) <= limit:
            return
        # Prefer retaining reflections (priority 1) over raw records (priority 0),
        # breaking ties by importance then last_accessed_tick then numeric id.
        ranked_for_keep = sorted(
            state.memories,
            key=lambda m: (
                1 if m.kind == "reflection" else 0,
                m.importance,
                m.last_accessed_tick,
                _mem_numeric_id(m.id),
            ),
            reverse=True,
        )
        keep_ids = {m.id for m in ranked_for_keep[:limit]}
        state.memories = [m for m in state.memories if m.id in keep_ids]

    # ----- three-factor retrieval

    def retrieve(
        self,
        agent_id: int,
        query: str,
        current_tick: int,
        *,
        k: int | None = None,
        actors: list[int] | None = None,
        topic_id: str | None = None,
        touch: bool = True,
    ) -> list[MemoryRecord]:
        state = self.state_for(agent_id)
        if not state.memories:
            return []
        top_k = self.config.retrieval_k if k is None else max(1, int(k))
        candidates = state.memories
        query_tokens = _tokenize(query)
        doc_tokens = [_tokenize(m.content) for m in candidates]
        df = _doc_frequencies(doc_tokens)
        n_docs = len(candidates)
        query_actors = {int(a) for a in (actors or [])}

        raw_recency: list[float] = []
        raw_importance: list[float] = []
        raw_relevance: list[float] = []

        for mem, tokens in zip(candidates, doc_tokens):
            delta_hours = max(0.0, (int(current_tick) - mem.last_accessed_tick) * self.config.minutes_per_tick / 60.0)
            raw_recency.append(self.config.recency_decay ** delta_hours)
            raw_importance.append((mem.importance - 1.0) / 9.0)
            raw_relevance.append(
                _compute_relevance(query_tokens, mem, tokens, df, n_docs, query_actors, topic_id)
            )

        norm_rec = _normalize_factors(raw_recency)
        norm_imp = _normalize_factors(raw_importance)
        norm_rel = _normalize_factors(raw_relevance)

        scored: list[tuple[float, int, int, MemoryRecord]] = []
        for idx, mem in enumerate(candidates):
            score = (
                self.config.w_recency * norm_rec[idx]
                + self.config.w_importance * norm_imp[idx]
                + self.config.w_relevance * norm_rel[idx]
            )
            scored.append((score, mem.tick, _mem_numeric_id(mem.id), mem))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        selected = [item[3] for item in scored[:top_k]]
        if touch:
            for mem in selected:
                mem.last_accessed_tick = max(mem.last_accessed_tick, int(current_tick))
        return selected

    # ----- reflection

    def maybe_reflect(
        self,
        agent: dict,
        tick: int,
        errors: list[dict],
    ) -> list[MemoryRecord]:
        """Run reflection when accumulated importance crosses `reflect_threshold`."""
        aid = int(agent["id"])
        state = self.state_for(aid)
        if state.importance_accumulator < self.config.reflect_threshold or len(state.memories) < 3:
            return []

        recent = state.memories[-self.config.reflect_recent_n :]
        questions = self._generate_focal_questions(agent, recent, tick, errors)
        created: list[MemoryRecord] = []

        for q_idx, question in enumerate(questions):
            retrieved = self.retrieve(aid, question, tick, k=self.config.retrieval_k, touch=False)
            if not retrieved:
                continue
            insight_text, evidence_ids = self._synthesize_reflection(
                agent, question, retrieved, tick, errors, salt=200 + q_idx * 13
            )
            if not insight_text:
                continue
            importance, imp_src = self.score_importance(
                agent, insight_text, "reflection", tick, errors, salt=300 + q_idx * 13
            )
            rec = self.add_memory(
                aid,
                tick,
                "reflection",
                insight_text,
                importance,
                actors=sorted({a for m in retrieved for a in m.actors if a != aid}),
                evidence_ids=evidence_ids,
                importance_source=imp_src,
            )
            created.append(rec)

        state.importance_accumulator = 0.0
        return created

    def _generate_focal_questions(
        self,
        agent: dict,
        recent: list[MemoryRecord],
        tick: int,
        errors: list[dict],
    ) -> list[str]:
        limit = self.config.reflect_questions
        fallback = self._heuristic_focal_questions(int(agent["id"]), recent, limit)
        if self.llm_caller is None:
            return fallback

        lines = [f"[{m.id}] ({m.kind}) {m.content}" for m in recent[-15:]]
        sys_prompt = (
            "Tu aides un personnage à réfléchir sur ses expériences récentes. "
            f"Propose au plus {limit} questions de fond concises, une par ligne, sans préambule."
        )
        ocean_summary = _format_ocean_summary(agent)
        ocean_block = f"{ocean_summary}\n" if ocean_summary else ""
        user_prompt = f"{ocean_block}Souvenirs récents :\n" + "\n".join(lines) + "\nQuestions :"
        raw = self._call_llm("reflection_questions", agent, sys_prompt, user_prompt, tick, 100, 120, errors)
        if raw is None:
            return fallback
        parsed = _parse_questions(raw, limit)
        if not parsed:
            errors.append(_error_record("reflection_questions", agent, tick, f"unparseable questions: {raw!r}"))
            return fallback
        return parsed

    def _heuristic_focal_questions(
        self,
        agent_id: int,
        recent: list[MemoryRecord],
        limit: int,
    ) -> list[str]:
        questions: list[str] = []
        actor_counts: Counter[int] = Counter()
        for mem in recent:
            for other in mem.actors:
                if other != agent_id:
                    actor_counts[other] += 1
        if actor_counts:
            top_actor, _ = actor_counts.most_common(1)[0]
            other_name = self.agent_names.get(top_actor, f"agent #{top_actor}")
            questions.append(f"Que retiens-je de mes échanges récents avec {other_name} ?")
        if any(m.kind == "reflection" for m in recent):
            questions.append("Comment mes réflexions précédentes évoluent-elles avec les nouveaux événements ?")
        questions.append("Quelle tendance générale se dégage de mes interactions récentes ?")
        return questions[:limit]

    def _synthesize_reflection(
        self,
        agent: dict,
        question: str,
        retrieved: list[MemoryRecord],
        tick: int,
        errors: list[dict],
        *,
        salt: int,
    ) -> tuple[str, list[str]]:
        valid_ids = {m.id for m in retrieved}
        fallback = self._heuristic_reflection(int(agent["id"]), retrieved)
        if self.llm_caller is None:
            return fallback

        evidence_block = "\n".join(f"[{m.id}] ({m.kind}) {m.content}" for m in retrieved)
        sys_prompt = (
            "Tu es ce personnage. Formule une réflexion concise (1 à 2 phrases) à la première personne "
            "qui synthétise ces souvenirs, en citant leurs identifiants entre crochets (ex: [m2, m5])."
        )
        ocean_summary = _format_ocean_summary(agent)
        ocean_block = f"{ocean_summary}\n" if ocean_summary else ""
        user_prompt = f"{ocean_block}Question : {question}\nSouvenirs :\n{evidence_block}\nRéflexion :"
        raw = self._call_llm("reflection", agent, sys_prompt, user_prompt, tick, salt, 140, errors)
        if raw is None:
            return fallback
        parsed = _parse_reflection(raw, valid_ids)
        if parsed is None:
            errors.append(_error_record("reflection", agent, tick, f"unparseable reflection: {raw!r}"))
            return fallback
        insight, cited = parsed
        # Always guarantee non-empty, verified provenance
        evidence_ids = cited if cited else [m.id for m in retrieved[:3]]
        return _truncate_text(insight, 260), evidence_ids

    def _heuristic_reflection(
        self,
        agent_id: int,
        retrieved: list[MemoryRecord],
    ) -> tuple[str, list[str]]:
        evidence_ids = [m.id for m in retrieved[:3]]
        refs = ", ".join(evidence_ids)
        has_prior_reflection = any(m.kind == "reflection" for m in retrieved)
        refusals = sum(1 for m in retrieved if m.kind == "refusal")
        conflicts = sum(
            1 for m in retrieved
            if "désaccord" in m.content.lower() or "refus" in m.content.lower()
        )
        actor_counts: Counter[int] = Counter()
        for mem in retrieved:
            for other in mem.actors:
                if other != agent_id:
                    actor_counts[other] += 1
        who = ""
        if actor_counts:
            top_actor, _ = actor_counts.most_common(1)[0]
            who = f" avec {self.agent_names.get(top_actor, f'agent #{top_actor}')}"

        if has_prior_reflection:
            text = (
                f"En reliant mes réflexions antérieures aux nouveaux faits{who}, "
                f"ma position devient plus nuancée et cohérente [{refs}]."
            )
        elif refusals >= 2 or conflicts >= 2:
            text = f"Mes échanges récents{who} restent tendus ; je dois garder mes distances ou mieux argumenter [{refs}]."
        else:
            text = f"Mes échanges récents{who} m'aident à clarifier mes priorités et mes relations [{refs}]."
        return text, evidence_ids

    # ----- hierarchical planning & dynamic reacting

    def ensure_daily_plan(
        self,
        agent: dict,
        tick: int,
        rng: random.Random,
        errors: list[dict],
    ) -> DailyPlan:
        aid = int(agent["id"])
        state = self.state_for(aid)
        day, _ = _sim_day_and_minute(tick, self.config.minutes_per_tick)
        if state.current_plan is not None and state.current_plan.day == day:
            return state.current_plan

        plan = self._build_daily_plan(agent, day, tick, rng, errors)
        state.current_plan = plan
        summary = ", ".join(f"{_format_minute(it.start_minute)} {it.activity}" for it in plan.items[:4])
        self.add_memory(
            aid,
            tick,
            "plan",
            f"Programme du jour {day + 1} : {summary}.",
            importance=3.0,
            importance_source=plan.source,
        )
        return plan

    def _build_daily_plan(
        self,
        agent: dict,
        day: int,
        tick: int,
        rng: random.Random,
        errors: list[dict],
    ) -> DailyPlan:
        reflections = [m.content for m in self.state_for(int(agent["id"])).memories if m.kind == "reflection"][-2:]
        fallback = self._heuristic_daily_plan(agent, day, rng, reflections)
        if self.llm_caller is None:
            return fallback

        ocean_summary = _format_ocean_summary(agent)
        ocean_block = f"\n{ocean_summary}" if ocean_summary else ""
        refl_block = ("\nRéflexions récentes : " + " | ".join(reflections)) if reflections else ""
        sys_prompt = (
            "Tu établis le planning journalier réaliste d'un habitant. "
            "Réponds avec 4 à 6 lignes au format : "
            "HH:MM | durée_min | lieu | activité | détail | étape 1 ; étape 2"
        )
        user_prompt = (
            f"Jour {day + 1}. Profil : {_truncate_text(str(agent.get('persona') or ''), 320)}"
            f"{ocean_block}{refl_block}\nPlanning :"
        )
        raw = self._call_llm("daily_plan", agent, sys_prompt, user_prompt, tick, 400 + day, 320, errors)
        if raw is None:
            return fallback
        items = _parse_daily_plan(raw)
        if len(items) < 2:
            errors.append(_error_record("daily_plan", agent, tick, f"unparseable plan: {raw!r}"))
            return fallback
        return DailyPlan(day=day, items=items, source="llm")

    @staticmethod
    def _heuristic_daily_plan(agent: dict, day: int, rng: random.Random, reflections: list[str]) -> DailyPlan:
        attrs = agent.get("attributes") if isinstance(agent.get("attributes"), dict) else {}
        age_val = str(attrs.get("A9") or "")
        scores = extract_ocean_scores(agent)
        openness = scores["O"]
        conscientiousness = scores["C"]
        extraversion = scores["E"]
        agreeableness = scores["A"]
        neuroticism = scores["N"]

        # C (conscientiousness) controls schedule jitter & structure:
        # C=5.0 -> 0 min jitter, C=3.0 -> +/-15 min, C=1.0 -> +/-30 min.
        jitter_bound = max(0, round((5.0 - conscientiousness) * 7.5))
        jitter = rng.randint(-jitter_bound, jitter_bound)

        if age_val == "v2" or attrs.get("classe_age") == "60 ans et plus":
            morning_activity = "courses au marché et lecture"
            morning_loc = "place du marché"
            if conscientiousness >= 3.8:
                morning_steps = ["Suivre la liste de courses", "Lire au calme à heure fixe"]
            elif conscientiousness <= 2.4:
                morning_steps = ["Flâner sur le marché selon l'envie", "Feuilleter un journal au gré du temps"]
            else:
                morning_steps = ["Faire les courses", "Lire au calme"]
        else:
            morning_activity = "travail ou démarches personnelles"
            morning_loc = "bureau"
            if conscientiousness >= 3.8:
                morning_steps = ["Vérifier le planning du jour", "Traiter chaque priorité dans l'ordre"]
            elif conscientiousness <= 2.4:
                morning_steps = ["Commencer par ce qui attire l'attention", "Adapter les tâches au fil de la matinée"]
            else:
                morning_steps = ["Lister les tâches du jour", "Traiter la priorité du matin"]

        # E (extraversion) selects social café vs quiet park; O (openness) adds day-to-day variety.
        if extraversion >= 3.5:
            afternoon_loc = "café du quartier"
            if openness >= 3.8:
                social_variants = (
                    (
                        "débat d'idées avec des voisins au café",
                        ["Lancer une discussion sur un sujet nouveau", "Échanger des points de vue variés"],
                    ),
                    (
                        "rencontre associative et échanges au café",
                        ["Découvrir un projet local avec des voisins", "Noter des idées à explorer"],
                    ),
                    (
                        "discussion culturelle avec des voisins au café",
                        ["Partager une lecture ou découverte récente", "Écouter les recommandations du quartier"],
                    ),
                )
                afternoon_activity, afternoon_steps = social_variants[day % len(social_variants)]
            elif openness <= 2.4:
                afternoon_activity = "retrouver ses habitués au café"
                afternoon_steps = ["S'installer à sa table habituelle", "Parler des nouvelles familières du quartier"]
            else:
                afternoon_activity = "retrouver des voisins au café"
                afternoon_steps = ["Prendre des nouvelles des voisins", "Discuter de la vie du quartier"]
        else:
            afternoon_loc = "parc"
            if openness >= 3.8:
                quiet_variants = (
                    (
                        "promenade exploratoire et carnet d'idées",
                        ["Emprunter un nouvel itinéraire dans le parc", "Noter des observations originales"],
                    ),
                    (
                        "lecture d'essai et réflexion au parc",
                        ["Découvrir un nouveau chapitre sur un banc", "Relier ces idées à son quotidien"],
                    ),
                    (
                        "marche créative et croquis au parc",
                        ["Observer les détails du parc", "Esquisser ou écrire quelques impressions"],
                    ),
                )
                afternoon_activity, afternoon_steps = quiet_variants[day % len(quiet_variants)]
            elif openness <= 2.4:
                afternoon_activity = "promenade habituelle sur le même parcours"
                afternoon_steps = ["Suivre son circuit familier", "Se reposer sur un banc calme"]
            else:
                afternoon_activity = "marche calme et lectures personnelles"
                afternoon_steps = ["Marcher dans le parc", "Lire sur un banc"]

        if openness >= 3.8:
            evening_variants = (
                ("dîner et découverte culturelle", ["Préparer le dîner", "Regarder un documentaire ou essai nouveau"]),
                ("dîner et lecture exploratoire", ["Préparer le dîner", "Explorer un livre sur un thème inédit"]),
                ("dîner et activité créative", ["Préparer le dîner", "Consacrer la soirée à un projet personnel"]),
            )
            evening_activity, evening_steps = evening_variants[day % len(evening_variants)]
        elif openness <= 2.4:
            evening_activity = "dîner habituel et soirée calme"
            evening_steps = ["Préparer un repas familier", "Suivre sa routine habituelle du soir"]
        else:
            evening_activity = "dîner et détente"
            evening_steps = ["Préparer le dîner", "Se détendre après le repas"]

        evening_steps = list(evening_steps)
        if neuroticism >= 3.8:
            evening_steps.append("Prendre un temps calme pour relâcher la pression")
        elif agreeableness >= 3.8:
            evening_steps.append("Prendre des nouvelles d'un proche")

        items = [
            PlanItem(480 + jitter, 60, "petit-déjeuner et préparation", "domicile",
                     steps=["Prendre le petit-déjeuner", "Se préparer à sortir"]),
            PlanItem(570 + jitter, 180 - jitter, morning_activity, morning_loc, steps=morning_steps),
            PlanItem(750, 75, "déjeuner et pause", "domicile",
                     steps=["Préparer le déjeuner", "Se reposer après le repas"]),
            PlanItem(870, 150, afternoon_activity, afternoon_loc, steps=afternoon_steps),
        ]
        if reflections:
            items.append(PlanItem(
                1050, 30, "Donner suite aux réflexions récentes", "domicile",
                detail=_truncate_text(" | ".join(reflections), 140),
                steps=["Relire les réflexions", "Choisir une action à essayer demain"],
            ))
        items.append(PlanItem(1140, 120, evening_activity, "domicile", steps=evening_steps))
        return DailyPlan(day=day, items=items, source="heuristic")

    def current_activity(self, agent_id: int, tick: int) -> PlanItem | None:
        """Update statuses for the agent's current daily plan and return the active item."""
        state = self.state_for(agent_id)
        plan = state.current_plan
        if plan is None or not plan.items:
            return None
        day, mod = _sim_day_and_minute(tick, self.config.minutes_per_tick)
        if plan.day != day:
            return None
        active: PlanItem | None = None
        for item in plan.items:
            end = item.start_minute + item.duration_minutes
            if item.status == "skipped":
                continue
            if mod >= end:
                if item.status != "adjusted":
                    item.status = "completed"
            elif item.start_minute <= mod < end:
                if item.status != "adjusted":
                    item.status = "active"
                active = item
            else:
                if item.status != "adjusted":
                    item.status = "planned"
        return active

    def react_to_event(
        self,
        agent: dict,
        event_summary: str,
        tick: int,
        *,
        actors: list[int] | None = None,
        topic_id: str | None = None,
        walked_out: bool = False,
        affinity_delta: float = 0.0,
        is_refusal: bool = False,
        errors: list[dict],
    ) -> dict | None:
        aid = int(agent["id"])
        active = self.current_activity(aid, tick)
        if active is None:
            return None
        decision = self._decide_reaction(
            agent, active, event_summary, tick,
            actors=actors, topic_id=topic_id,
            walked_out=walked_out, affinity_delta=affinity_delta,
            is_refusal=is_refusal,
            errors=errors,
        )
        if decision is None or decision[0] != "ADJUST":
            return None
        _, new_activity, reason = decision
        old_activity = active.activity
        active.activity = new_activity
        active.status = "adjusted"
        active.detail = reason
        active.steps.clear()
        note = f"J'adapte mon programme ({old_activity} -> {new_activity}) : {reason or 'suite à un échange récent'}."
        self.add_memory(
            aid,
            tick,
            "plan",
            note,
            importance=4.5 if walked_out else 3.5,
            actors=actors,
            topic_id=topic_id,
            importance_source="llm" if self.llm_caller is not None else "heuristic",
        )
        return {
            "agent": aid,
            "tick": tick,
            "old_activity": old_activity,
            "new_activity": new_activity,
            "reason": reason,
        }

    def _decide_reaction(
        self,
        agent: dict,
        active: PlanItem,
        event_summary: str,
        tick: int,
        *,
        actors: list[int] | None,
        topic_id: str | None,
        walked_out: bool,
        affinity_delta: float,
        is_refusal: bool = False,
        errors: list[dict],
    ) -> tuple[str, str, str] | None:
        fallback = self._heuristic_reaction(
            walked_out=walked_out,
            affinity_delta=affinity_delta,
            agent=agent,
            is_refusal=is_refusal,
        )
        if self.llm_caller is None:
            return fallback

        recalled = self.retrieve(
            int(agent["id"]), event_summary, tick, k=3, actors=actors, topic_id=topic_id, touch=False
        )
        mem_lines = "\n".join(f"- [{m.id}] {m.content}" for m in recalled)
        sys_prompt = (
            "Tu décides si le personnage maintient ou adapte son activité actuelle suite à un événement. "
            "Réponds exactement par `CONTINUE` ou `ADJUST | nouvelle activité | raison courte`."
        )
        ocean_summary = _format_ocean_summary(agent)
        ocean_block = f"{ocean_summary}\n" if ocean_summary else ""
        user_prompt = (
            f"{ocean_block}"
            f"Activité en cours : {active.activity} ({active.location})\n"
            f"Événement : {event_summary}\n"
            f"Souvenirs liés :\n{mem_lines}\nDécision :"
        )
        raw = self._call_llm("react", agent, sys_prompt, user_prompt, tick, 500, 80, errors)
        if raw is None:
            return fallback
        parsed = _parse_reaction(raw)
        if parsed is None:
            errors.append(_error_record("react", agent, tick, f"unparseable reaction: {raw!r}"))
            return fallback
        return parsed

    @staticmethod
    def _heuristic_reaction(
        *,
        walked_out: bool,
        affinity_delta: float,
        agent: dict | None = None,
        is_refusal: bool = False,
    ) -> tuple[str, str, str]:
        scores = extract_ocean_scores(agent)
        o_dev = scores["O"] - _OCEAN_NEUTRAL
        c_dev = scores["C"] - _OCEAN_NEUTRAL
        e_dev = scores["E"] - _OCEAN_NEUTRAL
        a_dev = scores["A"] - _OCEAN_NEUTRAL
        n_dev = scores["N"] - _OCEAN_NEUTRAL

        # Negative / conflict / refusal pressure vs C-driven schedule resistance,
        # lowered by N (emotional reactivity) and A (interpersonal conflict sensitivity).
        neg_pressure = (
            (0.045 if walked_out else 0.0)
            + max(0.0, -affinity_delta)
            + (0.015 if is_refusal else 0.0)
        )
        neg_threshold = max(0.01, 0.03 + c_dev * 0.012 - n_dev * 0.010 - a_dev * 0.006)
        if neg_pressure > 0.0 and neg_pressure >= neg_threshold:
            if scores["N"] >= 3.8:
                return (
                    "ADJUST",
                    "faire une pause au calme pour décompresser",
                    "forte tension ressentie après un échange difficile",
                )
            if scores["A"] >= 3.8:
                return (
                    "ADJUST",
                    "prendre du recul pour apaiser la relation",
                    "souhait d'éviter l'escalade après un échange tendu",
                )
            if scores["A"] <= 2.4:
                return (
                    "ADJUST",
                    "passer à une autre activité seul",
                    "peu enclin aux compromis après ce frottement",
                )
            return ("ADJUST", "prendre l'air seul et réfléchir", "besoin de recul après un échange tendu")

        # Positive interaction: high E/O readily extend conversation, high C resists deviating.
        pos_threshold = max(0.02, 0.05 + c_dev * 0.012 - e_dev * 0.008 - o_dev * 0.006)
        if affinity_delta >= pos_threshold:
            if scores["O"] >= 3.8:
                return (
                    "ADJUST",
                    "prolonger la discussion et explorer de nouvelles pistes",
                    "échange stimulant et ouvert",
                )
            return ("ADJUST", "prolonger la discussion au calme", "échange particulièrement constructif")

        return ("CONTINUE", "", "")

    # ----- prompt context & event integration

    def build_context_note(
        self,
        agent: dict,
        participants: list[dict],
        topic: dict,
        tick: int,
        *,
        rng: random.Random,
        errors: list[dict],
        max_chars: int = 600,
    ) -> str:
        """Build a compact French context block with active plan and top-K memories."""
        aid = int(agent["id"])
        self.agent_names[aid] = _agent_label(agent, aid)
        other_ids: list[int] = []
        for other in participants:
            oid = int(other["id"])
            self.agent_names[oid] = _agent_label(other, oid)
            if oid != aid:
                other_ids.append(oid)

        parts: list[str] = []
        if self.config.plan_enabled:
            self.ensure_daily_plan(agent, tick, rng, errors)
            active = self.current_activity(aid, tick)
            if active is not None:
                day, mod = _sim_day_and_minute(tick, self.config.minutes_per_tick)
                parts.append(
                    f"Moment : jour {day + 1}, {_format_minute(mod)} — "
                    f"activité en cours : {active.activity} ({active.location})."
                )
                if active.steps:
                    parts.append(f"Étapes : {' ; '.join(active.steps)}.")
                if active.detail:
                    parts.append(f"Détail : {active.detail}")

        topic_text = str(topic.get("text") or "")
        topic_id = topic.get("id")
        recalled = self.retrieve(
            aid, topic_text, tick, k=self.config.retrieval_k, actors=other_ids, topic_id=topic_id, touch=True
        )
        if recalled:
            mem_lines = [f"- [{m.id}] {_truncate_text(m.content, 110)}" for m in recalled]
            parts.append("Souvenirs utiles :\n" + "\n".join(mem_lines))

        if not parts:
            return ""
        note = "\n" + "\n".join(parts)
        return _truncate_text(note, max_chars) if len(note) > max_chars else note

    def record_conversation(
        self,
        event: dict,
        people: list[dict],
        tick: int,
        *,
        rng: random.Random,
    ) -> dict:
        """Record a finished conversation for all participants, run reflection and planning."""
        topic = event.get("topic") or {}
        topic_id = topic.get("id")
        topic_text = str(topic.get("text") or "sujet inconnu")
        end_reason = str(event.get("end_reason") or "")
        walked_out = end_reason == "désaccord"
        affinity_delta = float(event.get("affinity_delta") or 0.0)
        opinions_before = event.get("opinions_before") or {}
        opinions_after = event.get("opinions_after") or {}

        for p in people:
            self.agent_names[int(p["id"])] = _agent_label(p, int(p["id"]))

        memories_added = 0
        reflections: list[dict] = []
        plan_adjustments: list[dict] = []
        errors: list[dict] = []

        for person in people:
            aid = int(person["id"])
            others = [p for p in people if int(p["id"]) != aid]
            other_names = ", ".join(_agent_label(o, int(o["id"])) for o in others) or "personne"
            other_ids = [int(o["id"]) for o in others]
            op_before = float(opinions_before.get(str(aid), 0.5))
            op_after = float(opinions_after.get(str(aid), op_before))
            opinion_shift = op_after - op_before

            outcome = "désaccord net" if walked_out else (
                end_reason if end_reason else "échange terminé"
            )
            summary = (
                f"Discussion avec {other_names} sur « {_truncate_text(topic_text, 90)} » "
                f"({outcome}, affinité {affinity_delta:+.2f})."
            )
            importance, imp_src = self.score_importance(
                person, summary, "conversation", tick, errors,
                walked_out=walked_out, affinity_delta=affinity_delta,
                opinion_shift=opinion_shift, salt=11,
            )
            self.add_memory(
                aid,
                tick,
                "conversation",
                summary,
                importance,
                actors=other_ids,
                topic_id=topic_id,
                importance_source=imp_src,
            )
            memories_added += 1

            new_reflections = self.maybe_reflect(person, tick, errors)
            for ref in new_reflections:
                memories_added += 1
                reflections.append({
                    "agent": aid,
                    "id": ref.id,
                    "content": ref.content,
                    "evidence_ids": ref.evidence_ids,
                })

            if self.config.plan_enabled:
                self.ensure_daily_plan(person, tick, rng, errors)
                adj = self.react_to_event(
                    person, summary, tick,
                    actors=other_ids, topic_id=topic_id,
                    walked_out=walked_out, affinity_delta=affinity_delta,
                    errors=errors,
                )
                if adj is not None:
                    memories_added += 1
                    plan_adjustments.append(adj)

        return {
            "memories_added": memories_added,
            "reflections": reflections,
            "plan_adjustments": plan_adjustments,
            "errors": errors,
        }

    def record_refusal(
        self,
        event: dict,
        initiator: dict,
        partner: dict,
        tick: int,
        *,
        rng: random.Random,
    ) -> dict:
        """Record a refusal memory for both initiator and refuser."""
        reason = str(event.get("reason") or "indisponible")
        affinity_delta = float(event.get("affinity_delta") or -0.02)
        init_id = int(initiator["id"])
        part_id = int(partner["id"])
        self.agent_names[init_id] = _agent_label(initiator, init_id)
        self.agent_names[part_id] = _agent_label(partner, part_id)

        memories_added = 0
        reflections: list[dict] = []
        plan_adjustments: list[dict] = []
        errors: list[dict] = []

        pairs = [
            (
                initiator,
                [part_id],
                f"{_agent_label(partner, part_id)} a refusé de discuter avec moi ({reason}).",
                True,
            ),
            (
                partner,
                [init_id],
                f"J'ai refusé de discuter avec {_agent_label(initiator, init_id)} ({reason}).",
                False,
            ),
        ]
        for person, other_ids, summary, was_rejected in pairs:
            aid = int(person["id"])
            importance, imp_src = self.score_importance(
                person, summary, "refusal", tick, errors,
                walked_out=was_rejected, affinity_delta=affinity_delta, salt=23,
            )
            self.add_memory(
                aid,
                tick,
                "refusal",
                summary,
                importance,
                actors=other_ids,
                importance_source=imp_src,
            )
            memories_added += 1

            for ref in self.maybe_reflect(person, tick, errors):
                memories_added += 1
                reflections.append({
                    "agent": aid,
                    "id": ref.id,
                    "content": ref.content,
                    "evidence_ids": ref.evidence_ids,
                })

            if self.config.plan_enabled:
                self.ensure_daily_plan(person, tick, rng, errors)
                adj = self.react_to_event(
                    person, summary, tick,
                    actors=other_ids,
                    walked_out=was_rejected,
                    affinity_delta=affinity_delta,
                    is_refusal=True,
                    errors=errors,
                )
                if adj is not None:
                    memories_added += 1
                    plan_adjustments.append(adj)

        return {
            "memories_added": memories_added,
            "reflections": reflections,
            "plan_adjustments": plan_adjustments,
            "errors": errors,
        }

    # ----- persistence

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "config": {
                "recency_decay": self.config.recency_decay,
                "minutes_per_tick": self.config.minutes_per_tick,
                "w_recency": self.config.w_recency,
                "w_importance": self.config.w_importance,
                "w_relevance": self.config.w_relevance,
                "retrieval_k": self.config.retrieval_k,
                "reflect_threshold": self.config.reflect_threshold,
                "reflect_recent_n": self.config.reflect_recent_n,
                "reflect_questions": self.config.reflect_questions,
                "max_memories_per_agent": self.config.max_memories_per_agent,
                "plan_enabled": self.config.plan_enabled,
            },
            "agents": {
                str(aid): state.to_dict()
                for aid, state in sorted(self.states.items())
            },
        }

    def load_dict(self, data: dict) -> None:
        """Load persisted cognition state, ignoring malformed entries gracefully."""
        if not isinstance(data, dict):
            return
        agents_data = data.get("agents")
        if not isinstance(agents_data, dict):
            return
        loaded: dict[int, AgentCognition] = {}
        for key, raw_state in agents_data.items():
            if not isinstance(raw_state, dict):
                continue
            try:
                aid = int(key)
            except (TypeError, ValueError):
                continue
            loaded[aid] = AgentCognition.from_dict(aid, raw_state)
        self.states = loaded
