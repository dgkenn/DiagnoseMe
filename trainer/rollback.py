"""
Checkpoint management and rollback system for DiagnoseMe recursive trainer
Atomic file operations with state persistence and recovery
"""

import json
import shutil
import sqlite3
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
import hashlib

from .config import TrainerConfig


@dataclass
class Checkpoint:
    """Single checkpoint record"""
    checkpoint_id: str
    iteration: int
    timestamp: str
    config_hash: str
    config_path: str
    metrics_path: str
    description: str
    parent_checkpoint_id: Optional[str] = None
    is_baseline: bool = False
    is_active: bool = False


class CheckpointManager:
    """Manages configuration checkpoints and rollback operations"""

    def __init__(self, config: TrainerConfig):
        self.config = config
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize checkpoint database
        self.db_path = self.checkpoint_dir / "checkpoints.db"
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database for checkpoint tracking"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    iteration INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    config_path TEXT NOT NULL,
                    metrics_path TEXT NOT NULL,
                    description TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    is_baseline BOOLEAN DEFAULT 0,
                    is_active BOOLEAN DEFAULT 0,
                    FOREIGN KEY (parent_checkpoint_id) REFERENCES checkpoints (checkpoint_id)
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_iteration ON checkpoints (iteration)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp ON checkpoints (timestamp)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_active ON checkpoints (is_active)
            """)

    def create_checkpoint(self, iteration: int, config: TrainerConfig,
                         metrics: Any, description: str = None) -> str:
        """Create a new checkpoint with atomic file operations"""

        timestamp = datetime.utcnow().isoformat()
        checkpoint_id = self._generate_checkpoint_id(iteration, timestamp)

        if description is None:
            description = f"Iteration {iteration} checkpoint"

        # Prepare file paths
        config_filename = f"{checkpoint_id}_config.json"
        metrics_filename = f"{checkpoint_id}_metrics.json"
        config_path = self.checkpoint_dir / config_filename
        metrics_path = self.checkpoint_dir / metrics_filename

        # Create temporary files first (atomic operation)
        temp_config_path = config_path.with_suffix('.tmp')
        temp_metrics_path = metrics_path.with_suffix('.tmp')

        try:
            # Write configuration to temp file
            config_data = asdict(config)
            config_hash = self._compute_hash(config_data)

            with open(temp_config_path, 'w') as f:
                json.dump(config_data, f, indent=2)

            # Write metrics to temp file
            metrics_data = metrics.__dict__ if hasattr(metrics, '__dict__') else metrics
            with open(temp_metrics_path, 'w') as f:
                json.dump(metrics_data, f, indent=2)

            # Atomic move operations
            shutil.move(str(temp_config_path), str(config_path))
            shutil.move(str(temp_metrics_path), str(metrics_path))

            # Get parent checkpoint (current active one)
            parent_checkpoint_id = self.get_active_checkpoint_id()

            # Create checkpoint record
            checkpoint = Checkpoint(
                checkpoint_id=checkpoint_id,
                iteration=iteration,
                timestamp=timestamp,
                config_hash=config_hash,
                config_path=str(config_path),
                metrics_path=str(metrics_path),
                description=description,
                parent_checkpoint_id=parent_checkpoint_id,
                is_baseline=(iteration == 0),
                is_active=True
            )

            # Store in database
            with sqlite3.connect(self.db_path) as conn:
                # Deactivate current active checkpoint
                if parent_checkpoint_id:
                    conn.execute(
                        "UPDATE checkpoints SET is_active = 0 WHERE checkpoint_id = ?",
                        (parent_checkpoint_id,)
                    )

                # Insert new checkpoint
                conn.execute("""
                    INSERT INTO checkpoints (
                        checkpoint_id, iteration, timestamp, config_hash, config_path,
                        metrics_path, description, parent_checkpoint_id, is_baseline, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    checkpoint.checkpoint_id, checkpoint.iteration, checkpoint.timestamp,
                    checkpoint.config_hash, checkpoint.config_path, checkpoint.metrics_path,
                    checkpoint.description, checkpoint.parent_checkpoint_id,
                    checkpoint.is_baseline, checkpoint.is_active
                ))

            return checkpoint_id

        except Exception as e:
            # Clean up temp files on error
            for temp_path in [temp_config_path, temp_metrics_path]:
                if temp_path.exists():
                    temp_path.unlink()
            raise RuntimeError(f"Failed to create checkpoint: {str(e)}")

    def rollback_to_checkpoint(self, checkpoint_id: str) -> TrainerConfig:
        """Rollback to a specific checkpoint"""

        checkpoint = self.get_checkpoint(checkpoint_id)
        if not checkpoint:
            raise ValueError(f"Checkpoint not found: {checkpoint_id}")

        # Verify checkpoint files exist
        config_path = Path(checkpoint.config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Checkpoint config file not found: {config_path}")

        try:
            # Load configuration from checkpoint
            with open(config_path, 'r') as f:
                config_data = json.load(f)

            config = TrainerConfig._from_dict(config_data)

            # Update active checkpoint
            with sqlite3.connect(self.db_path) as conn:
                # Deactivate all checkpoints
                conn.execute("UPDATE checkpoints SET is_active = 0")

                # Activate target checkpoint
                conn.execute(
                    "UPDATE checkpoints SET is_active = 1 WHERE checkpoint_id = ?",
                    (checkpoint_id,)
                )

            return config

        except Exception as e:
            raise RuntimeError(f"Failed to rollback to checkpoint {checkpoint_id}: {str(e)}")

    def rollback_to_parent(self) -> Optional[TrainerConfig]:
        """Rollback to the parent of the current active checkpoint"""

        active_checkpoint = self.get_active_checkpoint()
        if not active_checkpoint or not active_checkpoint.parent_checkpoint_id:
            return None

        return self.rollback_to_checkpoint(active_checkpoint.parent_checkpoint_id)

    def rollback_to_baseline(self) -> TrainerConfig:
        """Rollback to the baseline checkpoint (iteration 0)"""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT checkpoint_id FROM checkpoints WHERE is_baseline = 1 LIMIT 1"
            )
            row = cursor.fetchone()

        if not row:
            raise ValueError("No baseline checkpoint found")

        return self.rollback_to_checkpoint(row[0])

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Checkpoint]:
        """Get checkpoint by ID"""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,)
            )
            row = cursor.fetchone()

        if not row:
            return None

        return self._row_to_checkpoint(row)

    def get_active_checkpoint(self) -> Optional[Checkpoint]:
        """Get the currently active checkpoint"""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM checkpoints WHERE is_active = 1 LIMIT 1"
            )
            row = cursor.fetchone()

        if not row:
            return None

        return self._row_to_checkpoint(row)

    def get_active_checkpoint_id(self) -> Optional[str]:
        """Get the ID of the currently active checkpoint"""

        checkpoint = self.get_active_checkpoint()
        return checkpoint.checkpoint_id if checkpoint else None

    def list_checkpoints(self, limit: int = 50) -> List[Checkpoint]:
        """List all checkpoints, most recent first"""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM checkpoints ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()

        return [self._row_to_checkpoint(row) for row in rows]

    def get_checkpoint_lineage(self, checkpoint_id: str) -> List[Checkpoint]:
        """Get the lineage (ancestry) of a checkpoint"""

        lineage = []
        current_id = checkpoint_id

        while current_id:
            checkpoint = self.get_checkpoint(current_id)
            if not checkpoint:
                break

            lineage.append(checkpoint)
            current_id = checkpoint.parent_checkpoint_id

        return lineage

    def get_metrics_for_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """Load metrics for a specific checkpoint"""

        checkpoint = self.get_checkpoint(checkpoint_id)
        if not checkpoint:
            return None

        metrics_path = Path(checkpoint.metrics_path)
        if not metrics_path.exists():
            return None

        try:
            with open(metrics_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    def cleanup_old_checkpoints(self, keep_count: int = 10):
        """Clean up old checkpoints, keeping the most recent ones"""

        with sqlite3.connect(self.db_path) as conn:
            # Get checkpoints to delete (excluding baseline and active)
            cursor = conn.execute("""
                SELECT checkpoint_id, config_path, metrics_path
                FROM checkpoints
                WHERE is_baseline = 0 AND is_active = 0
                ORDER BY timestamp DESC
                LIMIT -1 OFFSET ?
            """, (keep_count,))

            checkpoints_to_delete = cursor.fetchall()

            for checkpoint_id, config_path, metrics_path in checkpoints_to_delete:
                # Delete files
                for file_path in [config_path, metrics_path]:
                    path = Path(file_path)
                    if path.exists():
                        path.unlink()

                # Delete database record
                conn.execute(
                    "DELETE FROM checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,)
                )

    def verify_checkpoint_integrity(self, checkpoint_id: str) -> Tuple[bool, List[str]]:
        """Verify the integrity of a checkpoint"""

        checkpoint = self.get_checkpoint(checkpoint_id)
        if not checkpoint:
            return False, ["Checkpoint not found in database"]

        errors = []

        # Check config file exists
        config_path = Path(checkpoint.config_path)
        if not config_path.exists():
            errors.append(f"Config file missing: {config_path}")
        else:
            # Verify config hash
            try:
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                current_hash = self._compute_hash(config_data)
                if current_hash != checkpoint.config_hash:
                    errors.append("Config file hash mismatch - file may be corrupted")
            except Exception as e:
                errors.append(f"Cannot read config file: {str(e)}")

        # Check metrics file exists
        metrics_path = Path(checkpoint.metrics_path)
        if not metrics_path.exists():
            errors.append(f"Metrics file missing: {metrics_path}")
        else:
            # Try to load metrics
            try:
                with open(metrics_path, 'r') as f:
                    json.load(f)
            except Exception as e:
                errors.append(f"Cannot read metrics file: {str(e)}")

        return len(errors) == 0, errors

    def export_checkpoint_history(self, output_path: str):
        """Export checkpoint history to JSON file"""

        checkpoints = self.list_checkpoints(limit=1000)
        history = []

        for checkpoint in checkpoints:
            metrics = self.get_metrics_for_checkpoint(checkpoint.checkpoint_id)
            history.append({
                "checkpoint": asdict(checkpoint),
                "metrics": metrics
            })

        with open(output_path, 'w') as f:
            json.dump({
                "export_timestamp": datetime.utcnow().isoformat(),
                "checkpoint_count": len(history),
                "history": history
            }, f, indent=2)

    def _generate_checkpoint_id(self, iteration: int, timestamp: str) -> str:
        """Generate a unique checkpoint ID"""
        hash_input = f"{iteration}_{timestamp}_{self.config.endpoint}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]

    def _compute_hash(self, data: Dict[str, Any]) -> str:
        """Compute hash of configuration data"""
        # Sort keys for consistent hashing
        json_str = json.dumps(data, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(json_str.encode()).hexdigest()[:16]

    def _row_to_checkpoint(self, row) -> Checkpoint:
        """Convert database row to Checkpoint object"""
        return Checkpoint(
            checkpoint_id=row[0],
            iteration=row[1],
            timestamp=row[2],
            config_hash=row[3],
            config_path=row[4],
            metrics_path=row[5],
            description=row[6],
            parent_checkpoint_id=row[7],
            is_baseline=bool(row[8]),
            is_active=bool(row[9])
        )

    def get_checkpoint_summary(self) -> Dict[str, Any]:
        """Get summary of checkpoint system status"""

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM checkpoints")
            total_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM checkpoints WHERE is_baseline = 1")
            baseline_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT checkpoint_id FROM checkpoints WHERE is_active = 1")
            active_row = cursor.fetchone()
            active_id = active_row[0] if active_row else None

        return {
            "total_checkpoints": total_count,
            "baseline_checkpoints": baseline_count,
            "active_checkpoint_id": active_id,
            "checkpoint_dir": str(self.checkpoint_dir),
            "database_path": str(self.db_path)
        }