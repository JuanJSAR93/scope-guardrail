import time
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

from .config import settings
from .model_manager import model_manager
from .schemas import Message
from .backends.prototype_engine import PrototypeEngine
from .backends.setfit_engine import SetFitEngine
from .profiles.registry import profile_registry

logger = logging.getLogger("business_scope_guardrail.classifier")

class ScopeClassifier:
    """
    Domain-agnostic scope classifier orchestrating ONNX INT8 universal embeddings,
    Dynamic Prototype Semantic Matching, Specialized SetFit Heads, and Conversation Context.
    """
    def __init__(self):
        self.prototype_engine = PrototypeEngine(embed_fn=self._get_embeddings)
        self.setfit_engine = SetFitEngine()

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Compute L2-normalized dense embeddings (384-d) using ONNX Runtime CPU."""
        session, tokenizer = model_manager.get_model()

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.BUSINESS_SCOPE_MAX_LENGTH,
            return_tensors="np"
        )
        ort_inputs = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }
        last_hidden = session.run(["last_hidden_state"], ort_inputs)[0]

        # Mean pooling
        mask = np.expand_dims(encoded["attention_mask"], -1)
        sum_embs = np.sum(last_hidden * mask, axis=1)
        sum_mask = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
        mean_pooled = sum_embs / sum_mask

        # L2-normalization
        norm = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
        return mean_pooled / np.clip(norm, a_min=1e-9, a_max=None)

    def classify(
        self,
        text: Optional[str] = None,
        business_scope: Optional[str] = None,
        profile_id: Optional[str] = None,
        examples: Optional[Dict[str, List[str]]] = None,
        setfit_model_id: Optional[str] = None,
        candidate_labels: Optional[List[str]] = None,
        messages: Optional[List[Message]] = None,
        context_turns: Optional[int] = None
    ) -> Tuple[str, float, Dict[str, float], float, bool, str]:
        """
        Classify input text or conversation dialogue.
        Returns: (label, confidence, scores, latency_ms, was_loaded, engine_type)
        """
        t0 = time.perf_counter()
        was_loaded = model_manager.is_loaded()
        labels = candidate_labels or ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]

        # 1. Resolve Profile data if profile_id is supplied
        profile_data = None
        if profile_id:
            profile_data = profile_registry.get_profile(profile_id)
            if not profile_data:
                logger.warning(f"Profile ID '{profile_id}' not found in registry. Falling back to dynamic scope.")

        # Resolve effective scope and SetFit model ID
        effective_scope = business_scope
        if not effective_scope and profile_data and "business_scope" in profile_data:
            effective_scope = profile_data["business_scope"]
        if not effective_scope and not profile_id and not examples and not setfit_model_id:
            effective_scope = settings.BUSINESS_SCOPE_DEFAULT_SCOPE

        effective_setfit_id = setfit_model_id
        if not effective_setfit_id and profile_data and "setfit_model_id" in profile_data:
            effective_setfit_id = profile_data["setfit_model_id"]

        # 2. Extract latest query and dialogue context
        target_text = (text or "").strip()
        context_text = ""

        if messages:
            n_turns = context_turns or settings.BUSINESS_SCOPE_CONTEXT_TURNS
            recent = messages[-n_turns:]
            if not target_text and recent:
                target_text = recent[-1].content.strip()
                recent = recent[:-1]

            if recent:
                context_text = " | ".join([f"{m.role}: {m.content}" for m in recent])

        if not target_text:
            target_text = "hola"

        # 3. Determine engine (SetFit specialized or Prototype dynamic)
        use_setfit = bool(effective_setfit_id and self.setfit_engine.get_head(effective_setfit_id))
        engine_type = "setfit" if use_setfit else "prototype"

        target_emb = self._get_embeddings([target_text])

        # 4. Predict on target text
        if use_setfit:
            target_label, target_conf, target_scores = self.setfit_engine.predict(
                embedding=target_emb,
                labels=labels,
                profile_data={"setfit_model_id": effective_setfit_id}
            )
        else:
            target_label, target_conf, target_scores = self.prototype_engine.predict(
                embedding=target_emb,
                labels=labels,
                business_scope=effective_scope,
                custom_examples=examples,
                profile_data=profile_data
            )

        # 5. Handle conversation context blending if context exists
        if not context_text:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return target_label, target_conf, target_scores, latency_ms, was_loaded, engine_type

        # Sensitive emergency queries take immediate priority
        if target_label == "SENSITIVE" and target_conf > 0.6:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return target_label, target_conf, target_scores, latency_ms, was_loaded, engine_type

        # Clear out of scope abrupt topic switch
        if target_label == "OUT_OF_SCOPE" and target_conf > 0.85:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return target_label, target_conf, target_scores, latency_ms, was_loaded, engine_type

        # Contextual blend for follow-ups (e.g. "cuánto cuesta?", "cuál es más liviano?")
        combined_text = f"{context_text} | user: {target_text}"
        combined_emb = self._get_embeddings([combined_text])

        if use_setfit:
            _, _, ctx_scores = self.setfit_engine.predict(
                embedding=combined_emb,
                labels=labels,
                profile_data={"setfit_model_id": effective_setfit_id}
            )
        else:
            _, _, ctx_scores = self.prototype_engine.predict(
                embedding=combined_emb,
                labels=labels,
                business_scope=effective_scope,
                custom_examples=examples,
                profile_data=profile_data
            )

        # Softmax blend
        blended_scores = {}
        for l in labels:
            t_score = target_scores.get(l, 0.0)
            c_score = ctx_scores.get(l, 0.0)
            blended_scores[l] = 0.5 * t_score + 0.5 * c_score

        total_sum = sum(blended_scores.values()) or 1.0
        normalized_scores = {k: v / total_sum for k, v in blended_scores.items()}

        best_label = max(normalized_scores.keys(), key=lambda k: normalized_scores[k])
        best_conf = normalized_scores[best_label]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return best_label, best_conf, normalized_scores, latency_ms, was_loaded, engine_type

# Global classifier instance
scope_classifier = ScopeClassifier()
