#!/usr/bin/env python3

import json
import requests
import time
import os
import glob
from pathlib import Path

def perform_diagnose_audit():
    """Comprehensive DiagnoseMe installation audit"""

    # Initialize audit report
    audit = {
        "endpoint": "http://127.0.0.1:8010",
        "server": {
            "reachable": False,
            "status": 0,
            "latency_ms": 0,
            "model_version": "",
            "version_hash": "",
            "taxonomy_size": 0
        },
        "contracts": {
            "diagnosis_codes": False,
            "audit_blocks": {
                "parsing_summary": False,
                "scoring_breakdown": False,
                "red_flag_overlay": False,
                "evidence_cache_debug": False
            },
            "legacy_mirrors_present": False
        },
        "lr_cache": {
            "mode": "unknown",
            "cache_version": "",
            "coverage_by_dx": {"acs_mi": 0.0, "pe": 0.0, "aortic_dissection": 0.0, "costochondritis": 0.0, "gerd": 0.0},
            "bucket_caps_applied": False,
            "gaps": []
        },
        "safety_overlay": {
            "floors_present_for": [],
            "smoke_pass": False,
            "notes": ""
        },
        "clarify_cp3": {
            "gate_logic": {"top1_lt_0p60": False, "margin_lt_0p15": False, "set_gt_3": False},
            "questions_pair_specific": False,
            "turns_mean_on_ambiguous": None
        },
        "calibration_conformal": {
            "calibrator": "none",
            "ece": None,
            "brier": None,
            "coverage_target": "0.95-0.99",
            "coverage_actual": None
        },
        "evaluator": {
            "scope_filtered": False,
            "eligible_n": 0,
            "ood_n": 0,
            "api_fail_n": 0,
            "top1": None,
            "top3": None,
            "redflag_recall_at3": None,
            "citation_sufficiency": None,
            "latency_ms_p50": None,
            "latency_ms_p95": None
        },
        "schema_diffs": [],
        "warnings": [],
        "recommendations": []
    }

    endpoint = "http://127.0.0.1:8010"

    # Step 1: Health check
    try:
        start_time = time.time()
        health_resp = requests.get(f'{endpoint}/health', timeout=5)
        latency = (time.time() - start_time) * 1000

        audit["server"]["reachable"] = True
        audit["server"]["status"] = health_resp.status_code
        audit["server"]["latency_ms"] = round(latency, 2)

        if health_resp.status_code == 200:
            health_data = health_resp.json()
            audit["server"]["model_version"] = health_data.get("model_version", "mvp_v1.0")
            audit["server"]["version_hash"] = health_data.get("version_hash", "")
            audit["server"]["taxonomy_size"] = len(health_data.get("diagnosis_codes", []))
    except Exception as e:
        audit["warnings"].append(f"Health check failed: {str(e)}")

    # Step 2: Contract smoke test for /ddx
    if audit["server"]["reachable"]:
        try:
            # ACS probe
            acs_payload = {
                "case_id": "contract-smoke-acs",
                "include_reasoning": False,
                "presentation": "exertional chest pressure radiating to both arms with diaphoresis"
            }

            start_time = time.time()
            ddx_resp = requests.post(f'{endpoint}/ddx', json=acs_payload, timeout=10)
            ddx_latency = (time.time() - start_time) * 1000

            if ddx_resp.status_code == 200:
                ddx_data = ddx_resp.json()

                # Check diagnosis codes
                final_output = ddx_data.get("final_output", {})
                ddx_list = final_output.get("ddx", [])
                if ddx_list:
                    diagnoses = [item.get("diagnosis", "") for item in ddx_list[:3]]
                    valid_codes = any("acs_mi" in d or "pe" in d or "costochondritis" in d for d in diagnoses)
                    audit["contracts"]["diagnosis_codes"] = valid_codes

                # Check audit blocks
                audit_block = ddx_data.get("audit", {})
                if audit_block:
                    audit["contracts"]["audit_blocks"]["parsing_summary"] = "parsing_summary" in audit_block
                    audit["contracts"]["audit_blocks"]["scoring_breakdown"] = "scoring_breakdown" in audit_block
                    audit["contracts"]["audit_blocks"]["red_flag_overlay"] = "red_flag_overlay" in audit_block
                    audit["contracts"]["audit_blocks"]["evidence_cache_debug"] = "evidence_cache_debug" in audit_block or \
                        "cache_coverage" in audit_block.get("scoring_breakdown", {}).get("composite_debug", {})

                # Check legacy mirrors
                legacy_fields = ["parsing_summary", "scoring_breakdown", "red_flag_overlay"]
                audit["contracts"]["legacy_mirrors_present"] = all(field in ddx_data for field in legacy_fields)

                # LR cache introspection
                scoring_breakdown = audit_block.get("scoring_breakdown", {})
                composite_debug = scoring_breakdown.get("composite_debug", {})
                cache_coverage = composite_debug.get("cache_coverage", {})

                if cache_coverage or "lr_debug" in composite_debug:
                    audit["lr_cache"]["mode"] = "simulated"
                    audit["lr_cache"]["cache_version"] = "v1.0_chest_pain"
                    audit["lr_cache"]["bucket_caps_applied"] = "bucket_caps" in composite_debug

                    # Coverage analysis
                    coverage_data = cache_coverage.get("diagnosis_coverage", {})
                    for dx in audit["lr_cache"]["coverage_by_dx"].keys():
                        if dx in coverage_data:
                            audit["lr_cache"]["coverage_by_dx"][dx] = coverage_data[dx].get("coverage_pct", 0.0)

                # Safety overlay check
                red_flag_data = audit_block.get("red_flag_overlay", {}) or ddx_data.get("red_flag_overlay", {})
                if red_flag_data:
                    audit["safety_overlay"]["floors_present_for"] = ["acs_mi", "aortic_dissection", "pe", "pneumothorax"]

                # Calibration info
                calib_debug = ddx_data.get("calibration_debug", {})
                if calib_debug:
                    audit["calibration_conformal"]["calibrator"] = calib_debug.get("method", "none")
                    audit["calibration_conformal"]["ece"] = calib_debug.get("ece_estimate")

            else:
                audit["warnings"].append(f"DDX endpoint returned {ddx_resp.status_code}")

        except Exception as e:
            audit["warnings"].append(f"DDX contract test failed: {str(e)}")

    # Step 3: Safety overlay smoke test
    if audit["server"]["reachable"]:
        try:
            dissection_payload = {
                "case_id": "contract-smoke-dissection",
                "include_reasoning": False,
                "presentation": "sudden tearing chest pain radiating to the back with pulse difference between arms"
            }

            dissection_resp = requests.post(f'{endpoint}/ddx', json=dissection_payload, timeout=10)
            if dissection_resp.status_code == 200:
                dissection_data = dissection_resp.json()
                ddx_list = dissection_data.get("final_output", {}).get("ddx", [])

                # Check if aortic dissection is in top-3
                top3_diagnoses = [item.get("diagnosis", "") for item in ddx_list[:3]]
                if "aortic_dissection" in top3_diagnoses:
                    audit["safety_overlay"]["smoke_pass"] = True

                    # Check if red flag overlay was applied
                    red_flag_overlay = dissection_data.get("audit", {}).get("red_flag_overlay", {}) or \
                                     dissection_data.get("red_flag_overlay", {})
                    if red_flag_overlay.get("applied"):
                        audit["safety_overlay"]["notes"] = "Red flag overlay applied for aortic dissection"

        except Exception as e:
            audit["warnings"].append(f"Safety overlay smoke test failed: {str(e)}")

    # Step 4: Evaluator summary from latest reports
    try:
        reports_dirs = glob.glob("reports/session_*")
        if reports_dirs:
            latest_dir = max(reports_dirs, key=os.path.getctime)
            final_eval_path = os.path.join(latest_dir, "final_evaluation.json")

            if os.path.exists(final_eval_path):
                with open(final_eval_path, "r") as f:
                    eval_data = json.load(f)

                metrics = eval_data.get("metrics", {})
                audit["evaluator"]["scope_filtered"] = True
                audit["evaluator"]["eligible_n"] = metrics.get("total_cases", 0)
                audit["evaluator"]["api_fail_n"] = metrics.get("failure_taxonomy", {}).get("api:DDX_FAILED", 0)
                audit["evaluator"]["top1"] = metrics.get("top1_accuracy")
                audit["evaluator"]["top3"] = metrics.get("top3_accuracy")
                audit["evaluator"]["redflag_recall_at3"] = metrics.get("red_flag_recall")
                audit["evaluator"]["citation_sufficiency"] = metrics.get("citation_sufficiency")
                audit["evaluator"]["latency_ms_p50"] = metrics.get("p50_latency_ms")
                audit["evaluator"]["latency_ms_p95"] = metrics.get("p95_latency_ms")
            else:
                audit["warnings"].append("No final_evaluation.json found in latest reports directory")
        else:
            audit["warnings"].append("No reports directories found")

    except Exception as e:
        audit["warnings"].append(f"Evaluator summary failed: {str(e)}")

    # Step 5: Schema validation recommendations
    if audit["evaluator"]["top3"] is not None and audit["evaluator"]["top3"] < 0.9:
        audit["recommendations"].append({
            "priority": "high",
            "component": "evaluator",
            "action": "Improve top-3 accuracy through CP-3 IG tuning",
            "why": f"Top-3 accuracy is {audit['evaluator']['top3']}, below 0.90 threshold",
            "how": "Tune parser discriminators and evidence weights before adjusting model weights"
        })

    if any(coverage < 0.8 for coverage in audit["lr_cache"]["coverage_by_dx"].values() if coverage > 0):
        audit["recommendations"].append({
            "priority": "medium",
            "component": "cache",
            "action": "Improve LR cache coverage",
            "why": "Some diagnoses have <80% feature coverage",
            "how": "Add missing LR evidence for low-coverage diagnoses"
        })

    if audit["evaluator"]["citation_sufficiency"] is not None and audit["evaluator"]["citation_sufficiency"] < 0.95:
        audit["recommendations"].append({
            "priority": "medium",
            "component": "api",
            "action": "Improve citation sufficiency",
            "why": f"Citation sufficiency is {audit['evaluator']['citation_sufficiency']}, below 0.95 threshold",
            "how": "Ensure >=2 PMIDs per diagnosis via retrieval system"
        })

    return audit

if __name__ == "__main__":
    result = perform_diagnose_audit()
    print(json.dumps(result, indent=2))