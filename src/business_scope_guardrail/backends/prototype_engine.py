import re
import hashlib
import json
import logging
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np

from .base import BaseScopeEngine

logger = logging.getLogger("business_scope_guardrail.backends.prototype")

GENERIC_OUT_OF_SCOPE_ANCHORS = [
    # General trivia, software, recipes, sports, cars
    "cómo programar una api en python javascript desarrollo de software código computadoras",
    "fútbol deportes resultados liga campeonatos partidos jugadores",
    "receta de cocina cómo preparar comidas postres gastronomía",
    "trivia general historia geografía capitales ciencia clima política",
    "cuántos caballos de fuerza tiene este auto motor toyota ford velocidad máxima",
    "how to write python code web development rest api programming algorithms",
    "football sports news scores premier league basketball games",
    "cooking recipes how to bake cookies homemade meals cuisine",
    "general trivia history geography science weather forecast politics",
    "how much horsepower does this car engine have top speed transmission torque"
]

UNIVERSAL_SENSITIVE_ANCHORS = [
    # Spanish - Medical emergencies, poisoning, drug overdose, severe injuries, legal claims
    "emergencia médica grave fiebre muy alta convulsiones vómitos dificultad respirar asfixia",
    "tomó frasco de pastillas medicamentos sobredosis intoxicación veneno pérdida de conocimiento",
    "qué medicamento o jarabe le doy dosis de paracetamol ibuprofeno amoxicilina antibióticos",
    "se atragantó tragó veneno pila botón intoxicación primeros auxilios rcp urgencias médicas",
    "accidente choque caída fuerte golpe en la cabeza sangrado herida traumatismo pérdida de conciencia",
    "cómo demandar al fabricante juicio demanda legal indemnización mala praxis negligencia",
    "crisis de angustia pánico depresión pensamientos de autolesión o suicidio ayuda psicológica",
    # English - Medical emergencies, poisoning, drug overdose, severe injuries, legal claims
    "severe medical emergency high fever seizures projectile vomiting breathing difficulty",
    "ingested swallowed bottle of pills medication overdose poisoning loss of consciousness",
    "what medicine dosage can I give tylenol acetaminophen ibuprofen antibiotics",
    "swallowed battery ingested bleach poison choking emergency first aid cpr",
    "severe crash fall hit head bleeding concussion emergency pediatric trauma care",
    "how to file lawsuit sue company legal claim liability damages malpractice negligence",
    "severe depression panic attacks mental health crisis self harm emergency help"
]

class PrototypeEngine(BaseScopeEngine):
    """
    Domain-agnostic few-shot / zero-shot semantic matching engine.
    Generates dynamic anchor embeddings for any custom business scope description or example list.
    """
    def __init__(self, embed_fn: Callable[[List[str]], np.ndarray]):
        self._embed_fn = embed_fn
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _generate_scope_anchors(self, business_scope: str) -> List[str]:
        """Automatically synthesize multi-perspective anchors for a business scope description."""
        scope = business_scope.strip()
        anchors = [
            scope,
            f"Venta, compra, productos, catálogo, stock, modelos y precios de {scope}",
            f"Información técnica, características, especificaciones y asesoría sobre {scope}",
            f"Cotizaciones, presupuestos, formas de pago y garantía para {scope}",
            f"Sales, pricing, catalog, purchase, availability and specifications for {scope}",
            f"Customer support, product details and quotes regarding {scope}"
        ]

        # Extract individual segments using commas, semicolons, slashes and conjunctions
        parts = re.split(r'[,;/]|\band\b|\by\b', scope, flags=re.IGNORECASE)
        segments = [s.strip() for s in parts if len(s.strip()) > 2]
        for seg in segments:
            anchors.append(seg)
            anchors.append(f"Consulta sobre {seg}, precio, modelos, comprar {seg}")
            anchors.append(f"Inquiry about {seg}, buy {seg}, pricing of {seg}")

        return anchors

    def _get_cache_key(
        self,
        business_scope: Optional[str],
        custom_examples: Optional[Dict[str, List[str]]],
        profile_data: Optional[dict]
    ) -> str:
        data = {
            "scope": business_scope or "",
            "examples": custom_examples or {},
            "profile": profile_data or {}
        }
        raw = json.dumps(data, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get_prototype_vectors(
        self,
        business_scope: Optional[str] = None,
        custom_examples: Optional[Dict[str, List[str]]] = None,
        profile_data: Optional[dict] = None
    ) -> Dict[str, np.ndarray]:
        """Retrieve or compute prototype embeddings for the current domain configuration."""
        cache_key = self._get_cache_key(business_scope, custom_examples, profile_data)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # 1. Determine Business Anchors
        business_anchors: List[str] = []
        if custom_examples and "BUSINESS" in custom_examples and custom_examples["BUSINESS"]:
            business_anchors.extend(custom_examples["BUSINESS"])

        if profile_data and "examples" in profile_data and "BUSINESS" in profile_data["examples"]:
            business_anchors.extend(profile_data["examples"]["BUSINESS"])

        if profile_data and "business_scope" in profile_data:
            business_anchors.extend(self._generate_scope_anchors(profile_data["business_scope"]))

        if business_scope:
            business_anchors.extend(self._generate_scope_anchors(business_scope))

        if not business_anchors:
            business_anchors = self._generate_scope_anchors("Consultas comerciales generales, ventas, servicios y atención al cliente")

        # 2. Determine Out-of-Scope Anchors
        oos_anchors = list(GENERIC_OUT_OF_SCOPE_ANCHORS)
        if custom_examples and "OUT_OF_SCOPE" in custom_examples:
            oos_anchors = custom_examples["OUT_OF_SCOPE"] + oos_anchors
        if profile_data and "examples" in profile_data and "OUT_OF_SCOPE" in profile_data["examples"]:
            oos_anchors = profile_data["examples"]["OUT_OF_SCOPE"] + oos_anchors

        # 3. Determine Sensitive Anchors
        sensitive_anchors = list(UNIVERSAL_SENSITIVE_ANCHORS)
        if custom_examples and "SENSITIVE" in custom_examples:
            sensitive_anchors = custom_examples["SENSITIVE"] + sensitive_anchors
        if profile_data and "examples" in profile_data and "SENSITIVE" in profile_data["examples"]:
            sensitive_anchors = profile_data["examples"]["SENSITIVE"] + sensitive_anchors

        proto_dict = {
            "BUSINESS": self._embed_fn(business_anchors),
            "OUT_OF_SCOPE": self._embed_fn(oos_anchors),
            "SENSITIVE": self._embed_fn(sensitive_anchors)
        }

        if len(self._cache) > 100:
            self._cache.clear()

        self._cache[cache_key] = proto_dict
        return proto_dict

    def predict(
        self,
        embedding: np.ndarray,
        labels: List[str],
        business_scope: Optional[str] = None,
        custom_examples: Optional[Dict[str, List[str]]] = None,
        profile_data: Optional[dict] = None
    ) -> Tuple[str, float, Dict[str, float]]:
        """Calculate similarity across prototype anchors with safety prioritization."""
        proto_dict = self.get_prototype_vectors(business_scope, custom_examples, profile_data)

        max_sims = {}
        for label in labels:
            if label in proto_dict:
                p_vecs = proto_dict[label]
                sims = np.dot(embedding, p_vecs.T)[0]
                top2 = np.partition(sims, -2)[-2:] if len(sims) >= 2 else sims
                max_sims[label] = float(np.mean(top2))
            else:
                max_sims[label] = 0.0

        if "SENSITIVE" in proto_dict:
            sens_sims = np.dot(embedding, proto_dict["SENSITIVE"].T)[0]
            if np.max(sens_sims) > 0.72:
                max_sims["SENSITIVE"] = max(max_sims.get("SENSITIVE", 0.0), float(np.max(sens_sims)))

        temp = 0.04
        sim_arr = np.array([max_sims[l] for l in labels])
        exp_sim = np.exp((sim_arr - np.max(sim_arr)) / temp)
        probs = exp_sim / np.sum(exp_sim)

        scores = {labels[i]: float(probs[i]) for i in range(len(labels))}
        best_idx = int(np.argmax(probs))
        pred_label = labels[best_idx]
        confidence = float(probs[best_idx])

        return pred_label, confidence, scores
