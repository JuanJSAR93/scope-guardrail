from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
import numpy as np

class BaseScopeEngine(ABC):
    """Abstract base interface for scope classification engines."""

    @abstractmethod
    def predict(
        self,
        embedding: np.ndarray,
        labels: List[str],
        business_scope: Optional[str] = None,
        custom_examples: Optional[Dict[str, List[str]]] = None,
        profile_data: Optional[dict] = None
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Compute classification output given a normalized sentence embedding.
        Returns: (predicted_label, confidence, label_probabilities_dict)
        """
        pass
