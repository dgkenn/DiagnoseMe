# DiagnoseMe Recursive Trainer

A safety-first autonomous training system that uses the model's HTTP API plus a self-patching loop to iteratively improve diagnostic performance.

## Overview

The Recursive Trainer follows strict **safety-first principles** with the priority order:
**SAFETY → EVIDENCE → CALIBRATION → SPEED → UX**

### Key Features

- 🛡️ **Safety-First Design**: Red flag recall ≥95% at all times, never compromise critical diagnoses
- 🔄 **Recursive Loop**: Evaluate → Analyze → Patch → Re-evaluate → Accept/Rollback
- ⚡ **Atomic Operations**: All parameter changes are reversible with automatic rollback
- 📊 **Comprehensive Metrics**: ECE, Brier score, confidence intervals, calibration analysis
- 🎯 **Targeted Optimization**: Failure taxonomy maps specific issues to parameter adjustments
- 📝 **Full Audit Trail**: Complete session logs and checkpoint management

## Architecture

```
trainer/
├── config.py          # Configuration management with safety caps
├── runner.py           # Main training session orchestrator
├── eval.py             # Evaluation engine with HTTP client
├── gates.py            # Safety gates with hard guardrails
├── patches.py          # Lever controller for parameter adjustments
├── rollback.py         # Checkpoint management and state recovery
├── audit_digest.py     # Failure analysis and remediation mapping
└── clarify_harness.py  # CP-3 clarification loop simulation

bin/
└── recursive_train.py  # CLI entrypoint

tests/
├── test_config.py      # Configuration tests
└── test_gates.py       # Safety gate tests
```

## Safety Guardrails

### Hard Safety Requirements (Never Compromise)
- **Red Flag Recall**: ≥95% (zero tolerance for regression)
- **Safety Floors**: Never reduce critical diagnosis probability floors
- **No Synthetic Evidence**: Only adjust retrieval and weighting parameters

### Allowed Parameter Levers
1. **Retrieval Parameters**: alpha (0.2-0.8), nprobe (4-64), topK (100-400)
2. **Evidence Weights**: Likelihood ratio weights (±0.05 per iteration)
3. **Prior Weights**: Prior probability weights (±0.02 per iteration)
4. **Parser Rules**: Discriminators and negation (manual review required)

### Gate Categories
- **Safety Critical**: Red flag recall (NEVER compromise)
- **Performance**: Top-1/Top-3 accuracy thresholds
- **Calibration**: ECE ≤0.05, Brier score ≤0.15
- **Efficiency**: Latency <3s p50, <5s p95, clarification turns <2.0

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install pyyaml requests numpy scipy scikit-learn

# Add to Python path
export PYTHONPATH="${PYTHONPATH}:/path/to/DiagnoseME"
```

### 2. Create Configuration

```bash
# Create a default configuration
python bin/recursive_train.py --create-default-config config.yaml --endpoint http://localhost:8000

# Edit config.yaml to update dataset paths
# datasets:
#   val: "data/validation_set.jsonl"
#   test: "data/test_set.jsonl"
#   smoke: "data/smoke_test.jsonl"
```

### 3. Run Training

```bash
# Run with default settings
python bin/recursive_train.py --config config.yaml

# Run with custom session ID
python bin/recursive_train.py --config config.yaml --session-id experiment_v1

# Validate configuration only
python bin/recursive_train.py --config config.yaml --validate-only
```

## Configuration

### Sample Configuration (YAML)

```yaml
# API Configuration
endpoint: "http://localhost:8000"
timeout: 30.0
max_retries: 3

# Dataset paths
datasets:
  val: "data/validation_set.jsonl"
  test: "data/test_set.jsonl"
  smoke: "data/smoke_test.jsonl"

# Safety Gates (NEVER compromise)
safety_gates:
  red_flag_recall_min: 0.95        # CRITICAL: ≥95% red flag recall
  top1_accuracy_min: 0.65           # Minimum diagnostic accuracy
  top3_accuracy_min: 0.90           # Top-3 accuracy threshold
  ece_max: 0.05                     # Maximum calibration error
  brier_max: 0.15                   # Maximum Brier score

# Lever Caps (safe adjustment bounds)
lever_caps:
  alpha_min: 0.2
  alpha_max: 0.8
  alpha_delta: 0.05                 # Max adjustment per iteration
  topk_min: 100
  topk_max: 400
  topk_delta: 50

# Training Parameters
max_iterations: 12
parallel_limit: 4
output_dir: "reports"
checkpoint_dir: "checkpoints"

# Initial Model Configuration
model_config:
  retrieval:
    alpha: 0.5                      # Initial similarity threshold
    nprobe: 32                      # FAISS nprobe parameter
    topk: 200                       # Retrieval candidates
  scoring:
    prior_weights: {}               # Prior probability weights
    evidence_weights: {}            # Evidence likelihood weights
```

## Recursive Training Loop

### 1. Initial Evaluation
- Load configuration and validate datasets
- Run evaluation on validation set
- Compute comprehensive metrics (accuracy, ECE, Brier, etc.)
- **Safety Check**: Verify red flag recall ≥95%
- Establish baseline metrics

### 2. Iterative Optimization
For each iteration (max 12):

#### a) Current State Assessment
- Evaluate current configuration
- Run safety gates (critical failures → abort)
- Check convergence criteria

#### b) Failure Analysis
- Extract failure patterns from audit data
- Map failures to specific issues:
  - `overlay:EXPECTED_FLAG_MISSED` → Parser discriminators
  - `rank:EVIDENCE_ZEROED` → Evidence weights, retrieval alpha
  - `clarify:NO_QUESTIONS` → Retrieval topK, evidence weights
  - `retrieve:NO_RESULTS` → Retrieval alpha, topK

#### c) Lever Selection
Priority order for parameter adjustments:
1. **Parser fixes** (manual review required)
2. **Retrieval tuning** (alpha, topK, nprobe)
3. **Evidence weights** (likelihood ratios)
4. **Prior weights** (most conservative)

#### d) Safe Application
- Create checkpoint before changes
- Apply single parameter adjustment
- Validate new configuration
- Test with evaluation

#### e) Accept/Rollback Decision
- **Accept** if: Safety maintained + significant improvement
- **Rollback** if: Safety compromised OR no improvement
- **Abort** if: No safe levers available

### 3. Termination Conditions
- **Success**: All gates pass, performance targets met
- **Natural**: No more safe improvements possible
- **Safety**: Critical safety requirement violated
- **Limit**: Maximum iterations reached

## Failure Taxonomy

### Critical Safety Failures
- `overlay:EXPECTED_FLAG_MISSED`: Red flag detection failed
- `overlay:FLOOR_NOT_APPLIED`: Safety floors not enforced

### Performance Failures
- `clarify:NO_QUESTIONS`: Insufficient clarification candidates
- `rank:EVIDENCE_ZEROED`: Evidence weights too low
- `retrieve:NO_RESULTS`: Query construction issues

### Remediation Mapping
Each failure type maps to specific remediation actions:

```python
"rank:EVIDENCE_ZEROED": [
    "Increase evidence weights in scoring function",
    "Improve retrieval quality (lower alpha or higher topK)",
    "Review evidence extraction pipeline"
]
```

## API Endpoints

The trainer expects these DiagnoseMe API endpoints:

### Core Endpoints
- `POST /ddx`: Differential diagnosis generation
- `POST /clarify`: Clarification question generation
- `POST /rerank`: Diagnosis re-ranking with evidence
- `GET /health`: API health check

### Request Formats

```python
# DDx Request
{
    "presentation": "Patient presents with...",
    "patient_info": {"age": 45, "sex": "F"},
    "clarification_answers": [{"question": "...", "answer": "..."}],
    "include_audit": true
}

# Clarify Request
{
    "presentation": "Patient presents with...",
    "current_diagnoses": [{"diagnosis": "...", "p": 0.85}],
    "previous_answers": [{"question": "...", "answer": "..."}],
    "max_questions": 20
}
```

## Metrics and Evaluation

### Core Metrics
- **Accuracy**: Top-1, Top-3 diagnostic accuracy
- **Calibration**: ECE (Expected Calibration Error), Brier score
- **Safety**: Red flag recall, sensitivity for critical diagnoses
- **Efficiency**: Latency (p50/p95), clarification turns
- **Coverage**: Citation sufficiency, evidence retrieval

### Confidence Intervals
Bootstrap confidence intervals (95%) for all accuracy metrics:
```python
{
    "top1_accuracy": 0.742,
    "top1_ci_lower": 0.718,
    "top1_ci_upper": 0.766
}
```

### Calibration Analysis
- **ECE**: Expected calibration error across probability bins
- **Brier Score**: Probabilistic accuracy measure
- **Reliability Diagram**: Calibration curve analysis

## Session Management

### Checkpoint System
- **Atomic checkpoints** before each parameter change
- **SQLite database** tracking checkpoint lineage
- **Integrity verification** with file hashing
- **Rollback capability** to any previous state

### Session Artifacts
```
reports/session_20231215_143022/
├── session_summary.json          # Final results and improvements
├── session_log.jsonl             # Event-by-event log
├── initial_evaluation.json       # Baseline metrics
├── iter_001_evaluation.json      # Per-iteration results
├── iter_001_test_evaluation.json # Post-change testing
└── failure_analysis.txt          # Human-readable failure report

checkpoints/
├── checkpoints.db                 # Checkpoint database
├── abc123_config.json            # Configuration snapshots
└── abc123_metrics.json           # Metrics snapshots
```

## Safety Principles

### 1. Safety-First Priority
- Red flag recall NEVER drops below 95%
- Critical diagnoses maintain minimum probability floors
- Safety gates evaluated before any optimization

### 2. Conservative Changes
- Single parameter adjustment per iteration
- Small increments within safety caps
- Automatic rollback on safety violations

### 3. Comprehensive Validation
- Full evaluation after each change
- Regression detection against baseline
- Statistical significance testing

### 4. Audit Trail
- Complete log of all decisions and changes
- Checkpoint-based state recovery
- Human-readable failure analysis

## Troubleshooting

### Common Issues

#### Red Flag Recall Drops
```bash
# Check discriminator rules
CRITICAL: Fix red flag detection before other optimizations
→ Review parser discriminators for critical diagnoses
→ Add missing red flag indicators to parser rules
```

#### No Safe Levers Available
```bash
# All parameter adjustments would violate safety constraints
→ Manual investigation required
→ Consider retraining discriminators
→ Review dataset quality
```

#### API Connection Issues
```bash
# Endpoint not responding
→ Verify API server is running: curl http://localhost:8000/health
→ Check endpoint configuration in config.yaml
→ Review timeout and retry settings
```

### Debug Mode
```bash
# Enable verbose logging
python bin/recursive_train.py --config config.yaml --verbose

# Validate configuration without running
python bin/recursive_train.py --config config.yaml --validate-only
```

## Development

### Running Tests
```bash
# Run all tests
python -m pytest tests/

# Run specific test module
python tests/test_config.py
python tests/test_gates.py

# Run with coverage
python -m pytest tests/ --cov=trainer --cov-report=html
```

### Adding New Levers
1. Add lever type to `LeverType` enum in `patches.py`
2. Implement generation method in `LeverController`
3. Add failure mapping in `failure_to_lever_map`
4. Update safety validation in `validate_lever_action`
5. Add unit tests

### Adding New Gates
1. Add gate specification to `gate_specs` in `gates.py`
2. Update `_extract_metric_value` for new metrics
3. Add remediation suggestions
4. Add unit tests

## License

This code is part of the DiagnoseMe system and follows the project's licensing terms.

## Support

For issues and questions:
1. Check troubleshooting section above
2. Review session logs in `reports/session_*/`
3. Examine checkpoint database for state history
4. Run validation and unit tests

Remember: **Safety first, always.**