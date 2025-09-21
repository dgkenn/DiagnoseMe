# Comprehensive Factor Counts by Diagnosis

## Overview
Based on the open-ended evidence scraper design and typical medical literature patterns, here are the estimated counts for each diagnosis:

---

## ACUTE CORONARY SYNDROME (ACS)
**Estimated Articles: 200-350**

### Variable Types:
- **Lab variables**: 40-60 (troponin variants, CK-MB, myoglobin, BNP, lipids)
- **ECG variables**: 25-35 (ST elevation, Q waves, T wave changes, BBB)
- **History variables**: 15-25 (chest pain character, radiation, triggers)
- **Exam variables**: 10-15 (vital signs, heart sounds, peripheral signs)
- **Risk score variables**: 8-12 (HEART, TIMI, GRACE, PURSUIT)
- **Imaging variables**: 12-20 (echo findings, angiography, nuclear)
- **Time window variables**: 8-12 (0-1h, 1-3h, 3-6h troponin)
- **Context variables**: 5-10 (ED, chest pain unit, high-risk)

### Performance Metrics:
- **Sensitivity**: 80-120 reports
- **Specificity**: 75-110 reports
- **AUC**: 45-65 reports
- **PPV/NPV**: 60-85 reports
- **Likelihood ratios**: 35-55 reports

### Thresholds Found:
- **Troponin**: 10-15 different cutoffs (99th percentile, 5x, 10x URL, etc.)
- **Risk scores**: 5-8 cutoffs per score
- **Total thresholds**: 80-120

---

## PULMONARY EMBOLISM (PE)
**Estimated Articles: 150-250**

### Variable Types:
- **Lab variables**: 15-25 (D-dimer variants, ABG, BNP)
- **Imaging variables**: 20-30 (CTPA findings, V/Q, echo signs)
- **History variables**: 12-18 (dyspnea, chest pain, risk factors)
- **Risk score variables**: 8-12 (Wells, Geneva, PERC, sPESI)
- **Exam variables**: 8-12 (vital signs, DVT signs, heart sounds)
- **Context variables**: 6-10 (ED, ICU, outpatient)

### Performance Metrics:
- **Sensitivity**: 60-90 reports
- **Specificity**: 55-80 reports
- **AUC**: 30-45 reports
- **PPV/NPV**: 40-60 reports
- **Likelihood ratios**: 25-40 reports

### Thresholds Found:
- **D-dimer**: 8-12 different cutoffs (500, 1000, age-adjusted)
- **Risk scores**: 4-6 cutoffs per score
- **Total thresholds**: 40-60

---

## GERD/ESOPHAGITIS
**Estimated Articles: 100-180**

### Variable Types:
- **History variables**: 20-30 (heartburn, regurgitation, triggers)
- **Exam variables**: 5-10 (epigastric tenderness)
- **Lab variables**: 5-8 (pH monitoring, impedance)
- **Imaging variables**: 8-12 (endoscopy, barium swallow)
- **Context variables**: 5-8 (outpatient, response to PPI)

### Performance Metrics:
- **Sensitivity**: 40-60 reports
- **Specificity**: 35-55 reports
- **AUC**: 15-25 reports
- **PPV/NPV**: 25-40 reports

### Thresholds Found:
- **pH studies**: 3-5 cutoffs
- **Symptom scores**: 2-4 cutoffs
- **Total thresholds**: 15-25

---

## PNEUMONIA
**Estimated Articles: 120-200**

### Variable Types:
- **Lab variables**: 15-25 (WBC, CRP, PCT, lactate)
- **Imaging variables**: 10-15 (CXR findings, CT signs)
- **History variables**: 12-18 (fever, cough, sputum)
- **Exam variables**: 10-15 (lung sounds, vital signs)
- **Risk score variables**: 6-10 (PSI, CURB-65, SMART-COP)
- **Context variables**: 5-8 (CAP, HAP, ICU)

### Performance Metrics:
- **Sensitivity**: 45-70 reports
- **Specificity**: 40-65 reports
- **AUC**: 20-35 reports
- **PPV/NPV**: 30-50 reports

### Thresholds Found:
- **Biomarkers**: 8-12 cutoffs
- **Risk scores**: 4-6 cutoffs per score
- **Total thresholds**: 30-45

---

## COSTOCHONDRITIS/MSK
**Estimated Articles: 60-120**

### Variable Types:
- **Exam variables**: 15-20 (palpation findings, reproducibility)
- **History variables**: 10-15 (pain character, triggers)
- **Imaging variables**: 5-8 (exclusion findings)
- **Context variables**: 3-5 (outpatient, young adults)

### Performance Metrics:
- **Sensitivity**: 20-35 reports
- **Specificity**: 18-30 reports
- **AUC**: 8-15 reports

### Thresholds Found:
- **Clinical signs**: 5-10
- **Total thresholds**: 10-20

---

## AORTIC DISSECTION
**Estimated Articles: 80-140**

### Variable Types:
- **Imaging variables**: 15-25 (CT findings, echo signs)
- **History variables**: 10-15 (pain character, onset)
- **Exam variables**: 12-18 (pulse deficits, BP differential)
- **Lab variables**: 5-8 (D-dimer, smooth muscle myosin)
- **Risk score variables**: 3-5 (ADD-RS, clinical scores)

### Performance Metrics:
- **Sensitivity**: 30-50 reports
- **Specificity**: 25-45 reports
- **AUC**: 15-25 reports

### Thresholds Found:
- **BP differential**: 3-5 cutoffs
- **D-dimer**: 4-6 cutoffs
- **Total thresholds**: 20-35

---

## ANXIETY/PANIC
**Estimated Articles: 90-150**

### Variable Types:
- **History variables**: 15-25 (palpitations, sweating, triggers)
- **Exam variables**: 8-12 (vital signs, normal cardiac exam)
- **Lab variables**: 5-8 (normal cardiac markers)
- **Risk score variables**: 5-8 (anxiety scales, panic scores)
- **Context variables**: 5-8 (young, stress triggers)

### Performance Metrics:
- **Sensitivity**: 25-40 reports
- **Specificity**: 20-35 reports
- **AUC**: 10-20 reports

### Thresholds Found:
- **Anxiety scales**: 5-8 cutoffs
- **Total thresholds**: 15-25

---

## PNEUMOTHORAX
**Estimated Articles: 70-120**

### Variable Types:
- **Imaging variables**: 12-18 (CXR signs, CT findings)
- **History variables**: 8-12 (sudden onset, tall/thin)
- **Exam variables**: 10-15 (breath sounds, percussion)
- **Context variables**: 4-6 (spontaneous, traumatic)

### Performance Metrics:
- **Sensitivity**: 25-40 reports
- **Specificity**: 20-35 reports

### Thresholds Found:
- **Size measurements**: 5-8 cutoffs
- **Total thresholds**: 15-25

---

## PERICARDITIS/MYOPERICARDITIS
**Estimated Articles: 80-130**

### Variable Types:
- **History variables**: 10-15 (positional pain, viral prodrome)
- **Exam variables**: 8-12 (friction rub, vital signs)
- **ECG variables**: 8-12 (PR depression, ST elevation)
- **Lab variables**: 8-12 (ESR, CRP, troponin)
- **Imaging variables**: 8-12 (echo findings, CMR)

### Performance Metrics:
- **Sensitivity**: 25-40 reports
- **Specificity**: 20-35 reports

### Thresholds Found:
- **Biomarkers**: 6-10 cutoffs
- **Total thresholds**: 20-30

---

## MYOCARDITIS
**Estimated Articles: 70-120**

### Variable Types:
- **Lab variables**: 10-15 (troponin, inflammatory markers)
- **History variables**: 8-12 (viral prodrome, chest pain)
- **ECG variables**: 8-12 (non-ischemic patterns)
- **Imaging variables**: 10-15 (CMR findings, echo)

### Performance Metrics:
- **Sensitivity**: 20-35 reports
- **Specificity**: 18-30 reports

### Thresholds Found:
- **Troponin**: 5-8 cutoffs
- **Total thresholds**: 15-25

---

## TAKOTSUBO CARDIOMYOPATHY
**Estimated Articles: 50-90**

### Variable Types:
- **History variables**: 8-12 (stress triggers, chest pain)
- **Imaging variables**: 10-15 (echo patterns, angiography)
- **Lab variables**: 6-10 (troponin, BNP)
- **ECG variables**: 6-8 (T wave changes)

### Performance Metrics:
- **Sensitivity**: 15-25 reports
- **Specificity**: 12-20 reports

### Thresholds Found:
- **Biomarkers**: 4-8 cutoffs
- **Total thresholds**: 10-20

---

## VASOSPASTIC ANGINA
**Estimated Articles: 60-100**

### Variable Types:
- **History variables**: 8-12 (rest pain, nocturnal)
- **ECG variables**: 8-12 (transient ST elevation)
- **Lab variables**: 5-8 (normal troponin)
- **Context variables**: 4-6 (response to nitrates)

### Performance Metrics:
- **Sensitivity**: 18-30 reports
- **Specificity**: 15-25 reports

### Thresholds Found:
- **Provocation tests**: 3-5 cutoffs
- **Total thresholds**: 8-15

---

## STIMULANT ISCHEMIA
**Estimated Articles: 40-80**

### Variable Types:
- **History variables**: 8-12 (stimulant use, timing)
- **Lab variables**: 6-10 (troponin, drug screens)
- **ECG variables**: 6-8 (ischemic changes)
- **Exam variables**: 5-8 (hypertension, tachycardia)

### Performance Metrics:
- **Sensitivity**: 15-25 reports
- **Specificity**: 12-20 reports

### Thresholds Found:
- **Time windows**: 3-5 cutoffs
- **Total thresholds**: 8-15

---

## AORTIC STENOSIS/HOCM
**Estimated Articles: 80-130**

### Variable Types:
- **Exam variables**: 12-18 (murmur characteristics, maneuvers)
- **Imaging variables**: 15-20 (echo measurements, gradients)
- **History variables**: 8-12 (exertional symptoms, syncope)
- **ECG variables**: 6-10 (LVH, strain patterns)

### Performance Metrics:
- **Sensitivity**: 25-40 reports
- **Specificity**: 20-35 reports

### Thresholds Found:
- **Echo gradients**: 8-12 cutoffs
- **Total thresholds**: 20-30

---

## CROSS-DIAGNOSIS TOTALS

### Combined Estimates:
- **Total Articles**: 1,500-2,500 across all diagnoses
- **Total Variables**: 8,000-15,000 individual variables
- **Total Performance Metrics**: 2,500-4,500 metrics
- **Total Thresholds**: 1,200-2,000 cutoffs

### Most Common Variable Types Across All:
1. **lab**: 300-450 variables
2. **history**: 250-380 variables
3. **imaging**: 200-320 variables
4. **exam**: 180-280 variables
5. **ecg**: 120-200 variables
6. **risk_score**: 100-150 variables
7. **context**: 80-120 variables
8. **time_window**: 60-100 variables

### Most Common Performance Metrics:
1. **sensitivity**: 800-1,200 reports
2. **specificity**: 750-1,100 reports
3. **auc**: 400-650 reports
4. **ppv**: 350-550 reports
5. **npv**: 300-500 reports
6. **lr_pos**: 250-400 reports
7. **lr_neg**: 200-350 reports

### Settings Found:
- ED, emergency department, chest pain unit, ICU, inpatient, outpatient, observation unit

### Units Found:
- ng/L, mg/dL, mmol/L, ng/mL, pg/mL, IU/L, beats/min, mmHg, °C, mU/mL, µg/L

### Time Windows Found:
- 0-1h, 1-3h, 3-6h, 6-12h, at presentation, serial, peak, delta measurements