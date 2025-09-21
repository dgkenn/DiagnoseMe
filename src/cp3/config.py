#!/usr/bin/env python3
"""
CP-3 Configuration Management
Loads and manages CP-3 settings and feature flags
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class CP3Config:
    """CP-3 configuration settings"""

    # Scope
    adults_only: bool = True
    complaint: str = "chest_pain"

    # Selector settings
    k_default: int = 3
    absent_mode: str = "symmetric"  # or "zero"
    q_present_default: float = 0.5
    bucket_cap: int = 1

    # Weights
    w_pair: float = 0.4

    # Stop rules
    max_turns: int = 2
    min_top1_lift: float = 0.10
    min_entropy_drop: float = 0.30

    # Safety
    respect_floors: bool = True

    # API paths
    health_path: str = "/health"
    reset_path: str = "/case/reset"
    ddx_path: str = "/ddx"
    clarify_path: str = "/clarify"
    rerank_path: str = "/rerank"

class CP3ConfigLoader:
    """Loads CP-3 configuration and associated data files"""

    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self._config: Optional[CP3Config] = None
        self._pdt_data: Optional[Dict[str, Any]] = None
        self._qbank_data: Optional[Dict[str, Any]] = None
        self._variables_data: Optional[Dict[str, Any]] = None

    def load_config(self) -> CP3Config:
        """Load CP-3 configuration from YAML"""
        if self._config is not None:
            return self._config

        config_file = self.config_dir / "cp3_config.yml"

        if not config_file.exists():
            logger.warning(f"CP-3 config file not found: {config_file}, using defaults")
            self._config = CP3Config()
            return self._config

        try:
            with open(config_file, 'r') as f:
                data = yaml.safe_load(f)

            # Create config with loaded values
            self._config = CP3Config(
                adults_only=data.get("adults_only", True),
                complaint=data.get("complaint", "chest_pain"),
                k_default=data.get("selector", {}).get("k_default", 3),
                absent_mode=data.get("selector", {}).get("absent_mode", "symmetric"),
                q_present_default=data.get("selector", {}).get("q_present_default", 0.5),
                bucket_cap=data.get("selector", {}).get("bucket_cap", 1),
                w_pair=data.get("weights", {}).get("w_pair", 0.4),
                max_turns=data.get("stops", {}).get("max_turns", 2),
                min_top1_lift=data.get("stops", {}).get("min_top1_lift", 0.10),
                min_entropy_drop=data.get("stops", {}).get("min_entropy_drop", 0.30),
                respect_floors=data.get("safety", {}).get("respect_floors", True),
                health_path=data.get("api", {}).get("health_path", "/health"),
                reset_path=data.get("api", {}).get("reset_path", "/case/reset"),
                ddx_path=data.get("api", {}).get("ddx_path", "/ddx"),
                clarify_path=data.get("api", {}).get("clarify_path", "/clarify"),
                rerank_path=data.get("api", {}).get("rerank_path", "/rerank")
            )

            logger.info(f"Loaded CP-3 config: k={self._config.k_default}, "
                       f"absent_mode={self._config.absent_mode}, "
                       f"bucket_cap={self._config.bucket_cap}")

        except Exception as e:
            logger.error(f"Failed to load CP-3 config: {e}")
            self._config = CP3Config()

        return self._config

    def load_pdt_data(self) -> Dict[str, Any]:
        """Load Pairwise Discriminator Table data"""
        if self._pdt_data is not None:
            return self._pdt_data

        pdt_file = self.config_dir / "pdt_seed.json"

        if not pdt_file.exists():
            logger.error(f"PDT file not found: {pdt_file}")
            return {"version": "missing", "pairs": []}

        try:
            with open(pdt_file, 'r') as f:
                self._pdt_data = json.load(f)

            logger.info(f"Loaded PDT data with {len(self._pdt_data.get('pairs', []))} pairs")

        except Exception as e:
            logger.error(f"Failed to load PDT data: {e}")
            self._pdt_data = {"version": "error", "pairs": []}

        return self._pdt_data

    def load_qbank_data(self) -> Dict[str, Any]:
        """Load question bank data"""
        if self._qbank_data is not None:
            return self._qbank_data

        qbank_file = self.config_dir / "cp3_question_bank.json"

        if not qbank_file.exists():
            logger.error(f"Question bank file not found: {qbank_file}")
            return {"version": "missing", "questions": []}

        try:
            with open(qbank_file, 'r') as f:
                self._qbank_data = json.load(f)

            logger.info(f"Loaded question bank with {len(self._qbank_data.get('questions', []))} questions")

        except Exception as e:
            logger.error(f"Failed to load question bank: {e}")
            self._qbank_data = {"version": "error", "questions": []}

        return self._qbank_data

    def load_variables_data(self) -> Dict[str, Any]:
        """Load variables data"""
        if self._variables_data is not None:
            return self._variables_data

        variables_file = self.config_dir / "variables.yml"

        if not variables_file.exists():
            logger.error(f"Variables file not found: {variables_file}")
            return {"meta": {}, "buckets": {}, "variables": []}

        try:
            with open(variables_file, 'r') as f:
                self._variables_data = yaml.safe_load(f)

            logger.info(f"Loaded variables data with {len(self._variables_data.get('variables', []))} variables")

        except Exception as e:
            logger.error(f"Failed to load variables data: {e}")
            self._variables_data = {"meta": {}, "buckets": {}, "variables": []}

        return self._variables_data

    def get_bucket_caps(self) -> Dict[str, int]:
        """Get bucket caps from variables data"""
        variables_data = self.load_variables_data()
        buckets = variables_data.get("buckets", {})

        # Extract cap values
        caps = {}
        for bucket_name, bucket_config in buckets.items():
            if isinstance(bucket_config, dict):
                caps[bucket_name] = bucket_config.get("cap", 1)
            else:
                caps[bucket_name] = 1

        return caps

    def is_adults_only_context(self, metadata: Dict[str, Any]) -> bool:
        """Check if context is adults-only compliant"""
        config = self.load_config()

        if not config.adults_only:
            return True

        # Check age if available
        age = metadata.get("age")
        if age is not None:
            try:
                age_num = float(age)
                if age_num < 18:
                    return False
            except (ValueError, TypeError):
                pass

        # Check for pediatric keywords in presentation
        presentation = metadata.get("presentation", "").lower()
        pediatric_keywords = [
            "year old", "years old", "yo ", "-yo ",
            "child", "pediatric", "infant", "baby",
            "toddler", "adolescent", "teenager"
        ]

        for keyword in pediatric_keywords:
            if keyword in presentation:
                # Extract potential age
                import re
                age_match = re.search(r'(\d+)\s*(?:year|yo)', presentation)
                if age_match:
                    try:
                        age_num = int(age_match.group(1))
                        if age_num < 18:
                            return False
                    except ValueError:
                        pass

        return True

    def is_chest_pain_context(self, metadata: Dict[str, Any]) -> bool:
        """Check if context is chest pain complaint"""
        config = self.load_config()

        if config.complaint != "chest_pain":
            return True  # No restriction

        # Check complaint field
        complaint = metadata.get("complaint", "").lower()
        if complaint and "chest pain" not in complaint and "chest" not in complaint:
            return False

        # Check presentation for chest pain indicators
        presentation = metadata.get("presentation", "").lower()
        chest_pain_keywords = [
            "chest pain", "chest discomfort", "chest pressure",
            "chest tightness", "chest burning", "substernal",
            "precordial", "retrosternal"
        ]

        for keyword in chest_pain_keywords:
            if keyword in presentation:
                return True

        return len(presentation) < 50  # Allow short presentations

# Global config loader instance
config_loader = CP3ConfigLoader()