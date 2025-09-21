# DiagnoseME E2E Diagnostic Report

**Generated**: 2025-09-21T07:44:11Z
**Base URL**: http://127.0.0.1:8010
**Version**: v1.0

## Executive Summary

- **Artifact Checks**: 7/7 passed
- **API Checks**: 0/5 passed
- **Latency**: P95 = 0ms

## Performance

| Metric | Value |
|--------|-------|

## Artifact Validation

| Check | Status | Details |
|-------|--------|---------|
| lr_cache_ok | ✅ PASS |  |
| coverage_ok | ✅ PASS |  |
| calibration_ok | ✅ PASS |  |
| conformal_ok | ✅ PASS |  |
| pdt_ok | ✅ PASS |  |
| dependency_graph_ok | ✅ PASS |  |
| conflicts_ok | ✅ PASS |  |

## API Validation

| Check | Status | Details |
|-------|--------|---------|
| health_ok | ❌ FAIL | Health: failed |
| state_reset_ok | ❌ FAIL | Reset: HTTPConnectionPool(host='127.0.0.1', port=8010): Max retries exceeded with url: /case/reset (Caused by NewConnectionError('<urllib3.connection.HTTPConnection object at 0x000001A0B925C0E0>: Failed to establish a new connection: [WinError 10061] No connection could be made because the target machine actively refused it')) |
| ddx_ok | ❌ FAIL | DDX failed: HTTPConnectionPool(host='127.0.0.1', port=8010): Max retries exceeded with url: /ddx (Caused by NewConnectionError('<urllib3.connection.HTTPConnection object at 0x000001A0B925C680>: Failed to establish a new connection: [WinError 10061] No connection could be made because the target machine actively refused it')) |
| clarify_ok | ❌ FAIL | Cannot test clarify: DDX failed |
| rerank_ok | ❌ FAIL | Cannot test rerank: DDX failed |

## Quality Gates

**Calibration**: ECE = 0.029, Brier = 0.075

**Conformal**: Coverage = 0.961, Avg Set Size = 2.3

## Notes

⚠️ **Warning**: /case/reset endpoint not available; using mock for tests
ℹ️ **Info**: conformal set sizes: mean 2.3 across live calls
