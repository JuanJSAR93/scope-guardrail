import os
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import onnxruntime as ort

try:
    import joblib
except ImportError:
    joblib = None

from .base import BaseScopeEngine

logger = logging.getLogger("business_scope_guardrail.backends.setfit")

class SetFitHead:
    """Represents a loaded linear/logistic SetFit classification head."""
    def __init__(
        self,
        weights: np.ndarray,
        bias: np.ndarray,
        labels: List[str],
        name: str = "custom_setfit"
    ):
        self.weights = weights  # shape (dim, num_classes)
        self.bias = bias        # shape (num_classes,)
        self.labels = labels
        self.name = name

    def predict_proba(self, embedding: np.ndarray) -> np.ndarray:
        """
        Compute softmax probabilities for an input embedding vector (1, dim).
        Logits = embedding @ weights + bias
        """
        logits = np.dot(embedding, self.weights) + self.bias  # shape (1, num_classes)
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        return probs[0]

class ONNXHead:
    """Represents a loaded ONNX classification head graph."""
    def __init__(self, session: ort.InferenceSession, labels: List[str], name: str):
        self.session = session
        self.labels = labels
        self.name = name
        self.input_name = session.get_inputs()[0].name

    def predict_proba(self, embedding: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: embedding.astype(np.float32)})[0]
        exp_out = np.exp(out - np.max(out, axis=-1, keepdims=True))
        probs = exp_out / np.sum(exp_out, axis=-1, keepdims=True)
        return probs[0]

class SetFitEngine(BaseScopeEngine):
    """
    Multi-format inference engine for specialized SetFit classification heads.
    Supports: .json, .npz, .joblib, .pkl/.pickle, and .onnx.
    """
    def __init__(self, models_dir: Optional[str] = None):
        self._models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "assets" / "setfit_models"
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_heads: Dict[str, Any] = {}
        self._load_existing_heads()

    def _load_existing_heads(self) -> None:
        """Scan models directory for pre-compiled SetFit heads."""
        if not self._models_dir.exists():
            return

        # 1. JSON
        for file_path in self._models_dir.glob("*.json"):
            try:
                head = self.load_head_from_json(file_path)
                self._loaded_heads[head.name] = head
                logger.info(f"Loaded SetFit head '{head.name}' from {file_path.name}")
            except Exception as e:
                logger.warning(f"Could not load SetFit head {file_path.name}: {e}")

        # 2. NPZ (NumPy Compressed)
        for file_path in self._models_dir.glob("*.npz"):
            try:
                head = self.load_head_from_npz(file_path)
                self._loaded_heads[head.name] = head
                logger.info(f"Loaded SetFit head '{head.name}' from {file_path.name}")
            except Exception as e:
                logger.warning(f"Could not load SetFit head {file_path.name}: {e}")

        # 3. Joblib / PKL (Scikit-Learn models)
        for ext in ["*.joblib", "*.pkl", "*.pickle"]:
            for file_path in self._models_dir.glob(ext):
                try:
                    head = self.load_head_from_joblib_or_pkl(file_path)
                    self._loaded_heads[head.name] = head
                    logger.info(f"Loaded SetFit head '{head.name}' from {file_path.name}")
                except Exception as e:
                    logger.warning(f"Could not load SetFit head {file_path.name}: {e}")

        # 4. Standalone ONNX Head
        for file_path in self._models_dir.glob("*.onnx"):
            try:
                head = self.load_head_from_onnx(file_path)
                self._loaded_heads[head.name] = head
                logger.info(f"Loaded ONNX SetFit head '{head.name}' from {file_path.name}")
            except Exception as e:
                logger.warning(f"Could not load ONNX SetFit head {file_path.name}: {e}")

    def load_head_from_json(self, file_path: Path) -> SetFitHead:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        weights = np.array(data["weights"], dtype=np.float32)
        bias = np.array(data.get("bias", [0.0] * weights.shape[1]), dtype=np.float32)
        labels = data.get("labels", ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"])
        name = data.get("name", file_path.stem)
        return SetFitHead(weights, bias, labels, name=name)

    def load_head_from_npz(self, file_path: Path) -> SetFitHead:
        data = np.load(file_path, allow_pickle=True)
        weights = data["weights"].astype(np.float32)
        bias = data["bias"].astype(np.float32) if "bias" in data else np.zeros(weights.shape[1], dtype=np.float32)
        labels = list(data["labels"]) if "labels" in data else ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]
        name = str(data["name"]) if "name" in data else file_path.stem
        return SetFitHead(weights, bias, labels, name=name)

    def load_head_from_joblib_or_pkl(self, file_path: Path) -> SetFitHead:
        if joblib and file_path.suffix == ".joblib":
            clf = joblib.load(file_path)
        else:
            with open(file_path, "rb") as f:
                clf = pickle.load(f)

        # Extract coef_ and intercept_ from scikit-learn model
        if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
            weights = clf.coef_.T.astype(np.float32)
            bias = clf.intercept_.astype(np.float32)
            labels = list(getattr(clf, "classes_", ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]))
            if isinstance(labels[0], (int, np.integer)):
                labels = ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"][:len(labels)]
            return SetFitHead(weights, bias, labels, name=file_path.stem)
        else:
            raise ValueError("Provided model object does not contain 'coef_' and 'intercept_'.")

    def load_head_from_onnx(self, file_path: Path) -> ONNXHead:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(file_path), opts, providers=["CPUExecutionProvider"])
        labels = ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]
        return ONNXHead(session, labels, name=file_path.stem)

    def register_head(
        self,
        name: str,
        weights: np.ndarray,
        bias: np.ndarray,
        labels: List[str]
    ) -> SetFitHead:
        """Register a SetFit head in memory and persist it to disk as JSON."""
        head = SetFitHead(weights, bias, labels, name=name)
        self._loaded_heads[name] = head

        save_path = self._models_dir / f"{name}.json"
        data = {
            "name": name,
            "weights": weights.tolist(),
            "bias": bias.tolist(),
            "labels": labels
        }
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return head

    def list_available_heads(self) -> List[str]:
        return list(self._loaded_heads.keys())

    def get_head(self, name: str) -> Optional[Any]:
        return self._loaded_heads.get(name)

    def predict(
        self,
        embedding: np.ndarray,
        labels: List[str],
        business_scope: Optional[str] = None,
        custom_examples: Optional[Dict[str, List[str]]] = None,
        profile_data: Optional[dict] = None
    ) -> Tuple[str, float, Dict[str, float]]:
        """Run SetFit classification head inference."""
        model_id = None
        if profile_data and "setfit_model_id" in profile_data:
            model_id = profile_data["setfit_model_id"]

        if not model_id or model_id not in self._loaded_heads:
            if self._loaded_heads:
                model_id = list(self._loaded_heads.keys())[0]
            else:
                raise ValueError(f"SetFit head '{model_id}' not found and no default SetFit heads are registered.")

        head = self._loaded_heads[model_id]
        probs = head.predict_proba(embedding)

        scores = {head.labels[i]: float(probs[i]) for i in range(len(head.labels))}
        best_idx = int(np.argmax(probs))
        pred_label = head.labels[best_idx]
        confidence = float(probs[best_idx])

        return pred_label, confidence, scores
