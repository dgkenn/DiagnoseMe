# tools/quick_eval_sanity.py
import json, sys, pathlib
CHEST = {"acs","gerd","pe","costochondritis","aortic_dissection","vasospastic_angina",
         "stimulant_ischemia","pericarditis","myocarditis","takotsubo","outflow_obstruction",
         "pneumothorax","pneumonia","anxiety"}

p = pathlib.Path(sys.argv[1])  # reports/<session>/final_evaluation.json
obj = json.loads(p.read_text())
cases = obj.get("cases", [])
elig, ood, api = 0, 0, 0
for c in cases:
    gold = c.get("gold_dx")
    if gold not in CHEST:
        ood += 1; continue
    ddx = (c.get("response", {}).get("final_output", {}) or {}).get("ddx") or c.get("response", {}).get("ddx")
    if not isinstance(ddx, list):
        api += 1; continue
    elig += 1
print({"eligible": elig, "ood": ood, "api_fail": api, "total": len(cases)})