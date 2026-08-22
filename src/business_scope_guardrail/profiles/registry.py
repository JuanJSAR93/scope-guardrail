import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger("business_scope_guardrail.profiles")

class ProfileRegistry:
    """
    Thread-safe registry for managing business domain profiles.
    Supports in-memory caching and JSON persistence.
    """
    def __init__(self, storage_path: Optional[str] = None):
        self._lock = threading.Lock()
        self._profiles: Dict[str, Dict[str, Any]] = {}
        self._storage_path = Path(storage_path) if storage_path else Path(__file__).resolve().parent / "default_profiles.json"
        self._load_profiles()

    def _load_profiles(self) -> None:
        """Load profiles from JSON file."""
        if not self._storage_path.exists():
            return

        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._profiles = data
            logger.info(f"Loaded {len(self._profiles)} domain profiles from {self._storage_path.name}")
        except Exception as e:
            logger.error(f"Error loading profiles: {e}", exc_info=True)

    def _save_profiles(self) -> None:
        """Save current profiles to JSON file."""
        try:
            with open(self._storage_path, "w", encoding="utf-8") as f:
                json.dump(self._profiles, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving profiles: {e}", exc_info=True)

    def get_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a profile by its ID."""
        with self._lock:
            return self._profiles.get(profile_id)

    def list_profiles(self) -> List[Dict[str, Any]]:
        """List all registered profiles."""
        with self._lock:
            return list(self._profiles.values())

    def register_profile(
        self,
        profile_id: str,
        name: str,
        business_scope: str,
        examples: Optional[Dict[str, List[str]]] = None,
        setfit_model_id: Optional[str] = None,
        persist: bool = True
    ) -> Dict[str, Any]:
        """Register or update a business domain profile."""
        with self._lock:
            profile_data = {
                "id": profile_id,
                "name": name,
                "business_scope": business_scope,
                "examples": examples or {},
                "setfit_model_id": setfit_model_id
            }
            self._profiles[profile_id] = profile_data
            if persist:
                self._save_profiles()
            logger.info(f"Registered profile: '{profile_id}' ({name})")
            return profile_data

    def delete_profile(self, profile_id: str, persist: bool = True) -> bool:
        """Delete a profile by ID."""
        with self._lock:
            if profile_id in self._profiles:
                del self._profiles[profile_id]
                if persist:
                    self._save_profiles()
                logger.info(f"Deleted profile: '{profile_id}'")
                return True
            return False

# Global registry instance
profile_registry = ProfileRegistry()
