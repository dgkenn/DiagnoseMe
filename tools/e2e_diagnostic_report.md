# DiagnoseME E2E Diagnostic Report

**Generated**: 2025-09-21T07:12:25Z
**Base URL**: http://localhost:8000
**Version**: v1.0

## Executive Summary

- **Artifact Checks**: 1/7 passed
- **API Checks**: 1/5 passed
- **Latency**: P95 = 0ms

## Performance

| Metric | Value |
|--------|-------|

## Artifact Validation

| Check | Status | Details |
|-------|--------|---------|
| lr_cache_ok | ❌ FAIL |  |
| coverage_ok | ❌ FAIL |  |
| calibration_ok | ❌ FAIL |  |
| conformal_ok | ❌ FAIL |  |
| pdt_ok | ❌ FAIL |  |
| dependency_graph_ok | ❌ FAIL |  |
| conflicts_ok | ✅ PASS |  |

## API Validation

| Check | Status | Details |
|-------|--------|---------|
| health_ok | ✅ PASS | Health: ok |
| state_reset_ok | ❌ FAIL | Reset: Reset failed: 404 |
| ddx_ok | ❌ FAIL | DDX failed: DDX failed: 500 |
| clarify_ok | ❌ FAIL | Cannot test clarify: DDX failed |
| rerank_ok | ❌ FAIL | Cannot test rerank: DDX failed |

## Notes

⚠️ **Warning**: /case/reset endpoint not available; using mock for tests
