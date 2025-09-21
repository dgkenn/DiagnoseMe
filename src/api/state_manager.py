#!/usr/bin/env python3
"""
State Management for DiagnoseME
Prevents stale case memory from polluting new requests
"""

import time
import threading
from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

@dataclass
class CaseState:
    """Per-case transient state"""
    case_id: str
    created_at: float
    last_accessed: float
    features: Dict[str, Any] = field(default_factory=dict)
    clarify_history: List[Dict[str, Any]] = field(default_factory=list)
    partial_answers: Dict[str, Any] = field(default_factory=dict)
    embeddings: Dict[str, Any] = field(default_factory=dict)
    rank_state: Dict[str, Any] = field(default_factory=dict)
    ddx_results: List[Dict[str, Any]] = field(default_factory=list)

class StateManager:
    """
    Manages per-case transient state with TTL and collision policies
    Prevents stale notes/case memory from polluting requests
    """

    def __init__(self, ttl_minutes: int = 60):
        self.ttl_minutes = ttl_minutes
        self.ttl_seconds = ttl_minutes * 60
        self._states: Dict[str, CaseState] = {}
        self._lock = threading.RLock()
        self._cleanup_thread = None
        self._start_cleanup_thread()

    def _start_cleanup_thread(self):
        """Start background thread for TTL cleanup"""
        def cleanup_expired():
            while True:
                try:
                    self._cleanup_expired_states()
                    time.sleep(300)  # Check every 5 minutes
                except Exception as e:
                    logger.error(f"State cleanup error: {e}")

        self._cleanup_thread = threading.Thread(target=cleanup_expired, daemon=True)
        self._cleanup_thread.start()

    def _cleanup_expired_states(self):
        """Remove expired states based on TTL"""
        current_time = time.time()
        cutoff_time = current_time - self.ttl_seconds

        with self._lock:
            expired_cases = [
                case_id for case_id, state in self._states.items()
                if state.last_accessed < cutoff_time
            ]

            for case_id in expired_cases:
                del self._states[case_id]
                logger.debug(f"Expired case state: {case_id}")

    def reset_case(self, case_id: str) -> Dict[str, List[str]]:
        """
        Reset all transient state for a case_id

        Returns:
            Dictionary of cleared state categories
        """
        with self._lock:
            cleared_categories = []

            if case_id in self._states:
                state = self._states[case_id]

                # Track what we're clearing
                if state.features:
                    cleared_categories.append("features")
                if state.clarify_history:
                    cleared_categories.append("clarify_history")
                if state.partial_answers:
                    cleared_categories.append("partial_answers")
                if state.embeddings:
                    cleared_categories.append("embeddings")
                if state.rank_state:
                    cleared_categories.append("rank_state")
                if state.ddx_results:
                    cleared_categories.append("ddx_results")

                # Complete reset
                del self._states[case_id]

            logger.info(f"Reset case {case_id}: cleared {cleared_categories}")

            return {
                "case_id": case_id,
                "cleared": cleared_categories,
                "timestamp": datetime.now().isoformat()
            }

    def get_or_create_state(self, case_id: str, reset: bool = False) -> CaseState:
        """
        Get existing state or create new one

        Args:
            case_id: Case identifier
            reset: If True, force reset before returning

        Returns:
            CaseState object
        """
        with self._lock:
            current_time = time.time()

            # Reset if requested
            if reset:
                self.reset_case(case_id)

            # Get or create state
            if case_id not in self._states:
                self._states[case_id] = CaseState(
                    case_id=case_id,
                    created_at=current_time,
                    last_accessed=current_time
                )
                logger.debug(f"Created new state for case: {case_id}")
            else:
                # Update access time
                self._states[case_id].last_accessed = current_time

            return self._states[case_id]

    def update_features(self, case_id: str, features: Dict[str, Any], append: bool = True):
        """Update parsed features for a case"""
        with self._lock:
            state = self.get_or_create_state(case_id)

            if append and state.features:
                # Merge with existing features
                state.features.update(features)
            else:
                # Replace features
                state.features = features.copy()

    def update_clarify_history(self, case_id: str, clarify_entry: Dict[str, Any]):
        """Add clarification turn to history"""
        with self._lock:
            state = self.get_or_create_state(case_id)
            state.clarify_history.append(clarify_entry)

    def update_ddx_results(self, case_id: str, ddx_results: List[Dict[str, Any]]):
        """Update DDX results for a case"""
        with self._lock:
            state = self.get_or_create_state(case_id)
            state.ddx_results = ddx_results.copy()

    def get_features(self, case_id: str) -> Dict[str, Any]:
        """Get parsed features for a case"""
        with self._lock:
            state = self.get_or_create_state(case_id)
            return state.features.copy()

    def get_clarify_history(self, case_id: str) -> List[Dict[str, Any]]:
        """Get clarification history for a case"""
        with self._lock:
            state = self.get_or_create_state(case_id)
            return state.clarify_history.copy()

    def scrub_prior_note_references(self, text: str) -> Tuple[str, List[str]]:
        """
        Remove prior note references from text

        Returns:
            Tuple of (cleaned_text, list_of_scrubbed_references)
        """
        # Patterns for prior note references
        patterns = [
            r'\bas\s+above\b',
            r'\bper\s+last\s+visit\b',
            r'\bper\s+previous\s+note\b',
            r'\bsee\s+previous\s+note\b',
            r'\bas\s+previously\s+noted\b',
            r'\bas\s+documented\s+above\b',
            r'\bper\s+chart\s+review\b',
            r'\brefer\s+to\s+previous\b'
        ]

        scrubbed_refs = []
        cleaned_text = text

        for pattern in patterns:
            import re
            matches = re.finditer(pattern, cleaned_text, re.IGNORECASE)
            for match in matches:
                scrubbed_refs.append(match.group())
                # Replace with "[PRIOR_NOTE_REF_REMOVED]"
                cleaned_text = cleaned_text.replace(match.group(), "[PRIOR_NOTE_REF_REMOVED]")

        return cleaned_text, scrubbed_refs

    def get_state_summary(self) -> Dict[str, Any]:
        """Get summary of all managed states"""
        with self._lock:
            current_time = time.time()

            summary = {
                "total_cases": len(self._states),
                "ttl_minutes": self.ttl_minutes,
                "cases": []
            }

            for case_id, state in self._states.items():
                age_seconds = current_time - state.created_at
                summary["cases"].append({
                    "case_id": case_id,
                    "age_minutes": age_seconds / 60,
                    "has_features": bool(state.features),
                    "clarify_turns": len(state.clarify_history),
                    "has_ddx_results": bool(state.ddx_results)
                })

            return summary

# Global state manager instance
state_manager = StateManager(ttl_minutes=60)