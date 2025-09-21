# Model Accuracy Comparison Report

**Generated**: 2025-09-21T12:00:00Z
**Baseline**: ..\artifacts\baseline
**Candidate**: ..\artifacts\candidate
**Sample Size**: 3

## Executive Summary

**Recommendation**: **CONDITIONAL_PROMOTE**

## Performance Metrics

| Metric | Baseline | Candidate | Improvement | Status |
|--------|----------|-----------|-------------|---------|
| Top-1 Accuracy | 0.667 | 1.000 | +0.333 | ✅ |
| Top-3 Accuracy | 1.000 | 1.000 | +0.000 | ✅ |
| Safety Recall@3 | 1.000 | 1.000 | +0.000 | ✅ |
| ECE | 0.045 | 0.038 | +0.007 | ✅ |
| Brier Score | 0.085 | 0.072 | +0.013 | ✅ |

## Statistical Significance

| Test | Metric | p-value | Significant |
|------|--------|---------|-------------|
| McNemar | Mcnemar Top1 | 1.0000 | ❌ |
| Paired Bootstrap | Bootstrap Top3 | 1.0000 | ❌ |
| Wilcoxon Signed-Rank | Wilcoxon Safety | 1.0000 | ❌ |

## Promotion Gates

| Gate | Required | Actual | Status |
|------|----------|--------|--------|
| Top1 Improvement | candidate > baseline | 0.333 | ✅ PASS |
| Top1 Significance | p < 0.05 | 1.000 | ❌ FAIL |
| Top3 Threshold | ≥ 0.90 | 1.000 | ✅ PASS |
| Safety Recall | ≥ 0.95 (no regression) | 1.000 | ✅ PASS |
| Calibration Ece | ≤ 0.05 | 0.038 | ✅ PASS |
| Calibration Brier | ≤ 0.10 | 0.072 | ✅ PASS |

**All Gates Passed**: ❌
**Critical Gates Passed**: ✅

## Recommendation Details

⚠️ **CONDITIONAL PROMOTE** - Critical gates passed but some quality metrics need attention.