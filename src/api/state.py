# app/state.py
from collections import defaultdict
from time import time

TTL_MINUTES = 60

class CaseStore:
    def __init__(self):
        self._cases = defaultdict(dict)
        self._ts = {}

    def clear(self, case_id: str):
        self._cases[case_id] = {
            "features": {},          # parsed variables + answers
            "answers": [],           # CP-3 Q/A history
            "embeddings": None,      # retrieval cache per case (if any)
            "rank_state": None       # last ddx output internals
        }
        self._ts[case_id] = time()

    def get(self, case_id: str):
        return self._cases.get(case_id, {})

CASE_STORE = CaseStore()