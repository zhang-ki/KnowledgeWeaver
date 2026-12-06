from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from knowledge_weaver.models import (
    Action,
    ActionTool,
    CandidateScore,
    Decision,
    InvestigationState,
    Observation,
    StopReason,
)

from .features import (
    duplicate_risk,
    feature_vector,
    stable_action_key,
)
from .weights import SegrPolicyWeights


def _fingerprint(name: str, config: Mapping[str, Any] | None = None) -> str:
    payload = json.dumps(
        {"name": name, "config": dict(config or {})},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _history_has_retrieval(state: InvestigationState) -> bool:
    successful = state.policy_memory.get("successful_retrievals", 0)
    if isinstance(successful, int) and successful > 0:
        return True
    return any(record.action.tool is not ActionTool.rerank for record in state.history)


def _soft_stop(
    state: InvestigationState,
    *,
    threshold: float,
    best_utility: float | None = None,
    enable_sufficiency: bool = True,
    enable_dynamic: bool = True,
) -> StopReason | None:
    if state.policy_memory.get("cancelled") is True:
        return StopReason.cancelled
    if state.policy_memory.get("budget_exhausted") is True:
        return StopReason.budget_exhausted
    if not enable_dynamic:
        return None
    if enable_sufficiency and state.policy_memory.get("sufficient_evidence") is True:
        return StopReason.sufficient_evidence
    if _history_has_retrieval(state) and state.no_gain_count >= 2:
        return StopReason.repeated_no_gain
    if _history_has_retrieval(state) and best_utility is not None and best_utility <= threshold:
        return StopReason.low_expected_gain
    return None


def _stop_decision(
    reason: StopReason,
    fingerprint: str,
    scores: list[CandidateScore] | None = None,
) -> Decision:
    return Decision(
        stop_reason=reason,
        candidate_scores=scores or [],
        policy_fingerprint=fingerprint,
    )


class _StatePolicy:
    def __init__(self, name: str, config: Mapping[str, Any] | None = None) -> None:
        self.policy_fingerprint = _fingerprint(name, config)

    def _observe(
        self,
        state: InvestigationState,
        observation: Observation,
        *,
        update_ema: bool,
    ) -> InvestigationState:
        memory = dict(state.policy_memory)
        memory["observations_seen"] = int(memory.get("observations_seen", 0)) + 1
        state_no_gain = state.no_gain_count + 1 if observation.reward <= 0.0 else 0
        if update_ema:
            ema = dict(memory.get("gain_ema", {}))
            family = observation.action.tool.value
            previous = float(ema.get(family, 0.0))
            ema[family] = 0.5 * previous + 0.5 * observation.reward
            memory["gain_ema"] = ema
        return state.model_copy(update={"policy_memory": memory, "no_gain_count": state_no_gain})


class SegrPolicy(_StatePolicy):
    """Offline Ridge weight utility calculator for B06/B07 training artifacts (not used for live Q&A routing)."""

    def __init__(
        self,
        weights: SegrPolicyWeights | None = None,
        *,
        enable_source_features: bool = True,
        enable_learned_gain: bool = True,
        enable_cost: bool = True,
        enable_dynamic_stop: bool = True,
        enable_sufficiency_stop: bool = True,
        lambda_cost: float | None = None,
        stop_threshold: float | None = None,
    ) -> None:
        self.weights = weights
        self.enable_source_features = enable_source_features
        self.enable_learned_gain = enable_learned_gain
        self.enable_cost = enable_cost
        self.enable_dynamic_stop = enable_dynamic_stop
        self.enable_sufficiency_stop = enable_sufficiency_stop
        self.lambda_cost = lambda_cost if lambda_cost is not None else (weights.lambda_cost if weights else 0.3)
        self.stop_threshold = stop_threshold if stop_threshold is not None else (weights.stop_threshold if weights else 0.05)
        profile = "prior" if weights is None or not enable_learned_gain else weights.policy_mode
        super().__init__(
            "segr",
            {
                "weights": weights.policy_fingerprint if weights else "published_prior_v1",
                "profile": profile,
                "source_features": enable_source_features,
                "learned_gain": enable_learned_gain,
                "cost": enable_cost,
                "dynamic_stop": enable_dynamic_stop,
                "sufficiency_stop": enable_sufficiency_stop,
                "lambda_cost": self.lambda_cost,
                "stop_threshold": self.stop_threshold,
            },
        )
        self.profile = profile

    def _estimate_cost(self, action: Action, remaining_tokens: int, remaining_ms: int) -> float:
        token_denominator = max(1, remaining_tokens)
        time_denominator = max(1, remaining_ms)
        return 0.5 * action.estimated_tokens / token_denominator + 0.5 * action.estimated_ms / time_denominator

    def _predicted_gain(self, state: InvestigationState, action: Action, vector: list[float]) -> tuple[float, str]:
        family = action.tool.value
        weights = self.weights
        if self.enable_learned_gain and weights and family in weights.action_coefficients:
            theta = weights.action_coefficients[family]
            linear = sum(coefficient * value for coefficient, value in zip(theta, vector, strict=True))
            ema_values = state.policy_memory.get("gain_ema", {})
            ema = float(ema_values.get(family, 0.0)) if isinstance(ema_values, Mapping) else 0.0
            return max(-1.0, min(1.0, 0.8 * linear + 0.2 * ema)), "learned"

        if not self.enable_source_features:
            gain = 0.2
        elif vector[8] >= 0.5 and action.tool is ActionTool.symbol:
            gain = 0.6
        elif vector[2] >= 0.8 and action.tool is not ActionTool.rerank:
            gain = 0.4
        else:
            gain = 0.2
        ema_values = state.policy_memory.get("gain_ema", {})
        if (
            self.enable_learned_gain
            and isinstance(ema_values, Mapping)
            and family in ema_values
        ):
            gain = 0.8 * gain + 0.2 * float(ema_values[family])
        return max(-1.0, min(1.0, gain)), "prior"

    def choose(self, state: InvestigationState, candidates: list[Action]) -> Decision:
        if not candidates:
            return _stop_decision(StopReason.actions_exhausted, self.policy_fingerprint)
        remaining_tokens = max(0, state.remaining_budget.max_total_tokens)
        initial_ms = max(1, int(state.policy_memory.get("initial_budget_ms", state.remaining_budget.max_steps * 10_000)))
        remaining_ms = max(1, int(state.policy_memory.get("remaining_budget_ms", initial_ms)))
        scores_by_id: dict[str, CandidateScore] = {}
        for action in candidates:
            vector = feature_vector(state, action, enable_source_features=self.enable_source_features)
            predicted, profile = self._predicted_gain(state, action, vector)
            estimated_cost = self._estimate_cost(action, remaining_tokens, remaining_ms)
            risk = duplicate_risk(state, action) if self.enable_source_features else 0.0
            cost_penalty = self.lambda_cost if self.enable_cost else 0.0
            utility = predicted - cost_penalty * estimated_cost - 0.1 * risk
            scores_by_id[action.id] = CandidateScore(
                action_id=action.id,
                predicted_gain=predicted,
                estimated_cost=estimated_cost,
                utility=utility,
                reason=(
                    f"profile={profile};family={action.tool.value};"
                    f"risk={risk:.3f};lambda_cost={cost_penalty:.3f};"
                    f"features={','.join(f'{value:.3f}' for value in vector)}"
                ),
            )
        ranked = sorted(
            candidates,
            key=lambda action: (-scores_by_id[action.id].utility, stable_action_key(action)),
        )
        best = ranked[0]
        reason = _soft_stop(
            state,
            threshold=self.stop_threshold,
            best_utility=scores_by_id[best.id].utility,
            enable_sufficiency=self.enable_sufficiency_stop,
            enable_dynamic=self.enable_dynamic_stop,
        )
        if reason:
            return _stop_decision(
                reason,
                self.policy_fingerprint,
                [scores_by_id[item.id] for item in sorted(candidates, key=stable_action_key)],
            )
        return Decision(
            action=best,
            candidate_scores=[scores_by_id[item.id] for item in sorted(candidates, key=stable_action_key)],
            policy_fingerprint=self.policy_fingerprint,
        )

    def observe(self, state: InvestigationState, observation: Observation) -> InvestigationState:
        return self._observe(
            state,
            observation,
            update_ema=self.enable_learned_gain,
        )
