# CP-3 Verification Report

**Generated**: 2025-09-21T12:00:00Z
**API Mode**: mock

## Summary

- **Cases Tested**: 3
- **Passed**: 1
- **Failed**: 2
- **Success Rate**: 33.3%
- **Avg Top-1 Lift**: 0.167
- **Avg Entropy Drop**: 0.168
- **Safety Floors Preserved**: ✅

## Canonical Test Cases

### GERD vs ACS - ✅ PASS

- **Case ID**: cp3_verify_gerd
- **Top-1 Lift**: 0.200
- **Entropy Drop**: 0.239
- **Turns Taken**: 1
- **Safety Floors**: ✅

**DDX Progression:**

| Stage | Top-1 | Top-2 | Top-3 |
|-------|-------|-------|-------|
| initial | gerd (0.400) | acs_mi (0.250) | - |
| turn_1 | gerd (0.600) | acs_mi (0.150) | - |

### Pericarditis vs ACS - ❌ FAIL

- **Case ID**: cp3_verify_pericarditis
- **Top-1 Lift**: 0.150
- **Entropy Drop**: 0.133
- **Turns Taken**: 1
- **Safety Floors**: ✅

**Issues:**

- Expected pericarditis to be top-1

**DDX Progression:**

| Stage | Top-1 | Top-2 | Top-3 |
|-------|-------|-------|-------|
| initial | anxiety (0.350) | gerd (0.300) | - |
| turn_1 | gerd (0.500) | acs_mi (0.200) | - |

### Anxiety vs ACS - ❌ FAIL

- **Case ID**: cp3_verify_anxiety
- **Top-1 Lift**: 0.150
- **Entropy Drop**: 0.133
- **Turns Taken**: 1
- **Safety Floors**: ✅

**Issues:**

- Expected anxiety to be top-1

**DDX Progression:**

| Stage | Top-1 | Top-2 | Top-3 |
|-------|-------|-------|-------|
| initial | anxiety (0.350) | gerd (0.300) | - |
| turn_1 | gerd (0.500) | acs_mi (0.200) | - |
