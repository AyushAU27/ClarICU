"""
ClarICU: Clinical Guideline Knowledge Base
Curated passages from official clinical guidelines (Sepsis-3, SOFA, qSOFA, NEWS2)
used for Retrieval-Augmented Generation (RAG).
"""

GUIDELINE_CHUNKS = [
    {
        "id": "sepsis3_def_01",
        "title": "Sepsis-3: Consensus Definition of Sepsis",
        "guideline": "Sepsis-3",
        "source": "Singer et al., JAMA 2016; 315(8):801-810. DOI: 10.1001/jama.2016.0287",
        "text": (
            "Sepsis is defined as life-threatening organ dysfunction caused by a dysregulated host response to infection. "
            "For clinical operationalization, organ dysfunction can be identified as an acute change in total SOFA score >= 2 points "
            "consequent to the infection. Even a modest degree of organ dysfunction when infection is first suspected is associated "
            "with an in-hospital mortality in excess of 10%."
        ),
        "tags": ["sepsis", "definition", "organ dysfunction", "mortality"]
    },
    {
        "id": "sepsis3_shock_02",
        "title": "Sepsis-3: Septic Shock Criteria and Hyperlactatemia",
        "guideline": "Sepsis-3",
        "source": "Singer et al., JAMA 2016; 315(8):801-810. DOI: 10.1001/jama.2016.0287",
        "text": (
            "Septic shock is a subset of sepsis in which particularly profound circulatory, cellular, and metabolic abnormalities "
            "are associated with a greater risk of mortality than with sepsis alone. Patients with septic shock can be clinically "
            "identified by a requirement for vasopressors to maintain a mean arterial pressure (MAP) >= 65 mmHg and having a serum "
            "lactate level > 2 mmol/L (18 mg/dL) persisting after adequate fluid resuscitation. This combination is associated with "
            "hospital mortality rates exceeding 40%."
        ),
        "tags": ["septic shock", "lactate", "map", "hypotension", "vasopressors"]
    },
    {
        "id": "sofa_respiratory_03",
        "title": "SOFA Score: Respiration & Oxygenation",
        "guideline": "SOFA",
        "source": "Vincent et al., Intensive Care Med 1996; 22:707-710",
        "text": (
            "The Sequential Organ Failure Assessment (SOFA) respiratory subscore grades acute pulmonary failure using the PaO2/FiO2 ratio: "
            "PaO2/FiO2 < 400 scores 1 point; < 300 scores 2 points; < 200 with respiratory support scores 3 points; < 100 with respiratory support "
            "scores 4 points. In non-intubated patients or continuous SpO2 monitoring, declining SpO2 relative to supplemental oxygen and "
            "tachypnea (respiratory rate > 22-25 breaths/min) are early compensatory indicators of evolving acute lung injury."
        ),
        "tags": ["respiration", "spo2", "resp_rate", "hypoxemia", "sofa"]
    },
    {
        "id": "sofa_cardio_04",
        "title": "SOFA Score: Cardiovascular Dysfunction & MAP",
        "guideline": "SOFA",
        "source": "Vincent et al., Intensive Care Med 1996; 22:707-710",
        "text": (
            "The SOFA cardiovascular score assesses hemodynamic collapse: Mean Arterial Pressure (MAP) < 70 mmHg scores 1 point. "
            "Administration of dopamine <= 5 mcg/kg/min or any dobutamine scores 2 points; dopamine > 5 mcg/kg/min or norepinephrine/epinephrine "
            "<= 0.1 mcg/kg/min scores 3 points; higher doses score 4 points. Persistent hypotension combined with compensatory tachycardia "
            "(heart rate > 100-110 bpm) indicates circulatory hypoperfusion and high deterioration risk."
        ),
        "tags": ["cardiovascular", "map_bp", "sbp", "heart_rate", "hypotension", "tachycardia"]
    },
    {
        "id": "sofa_renal_05",
        "title": "SOFA Score: Renal Function & Serum Creatinine",
        "guideline": "SOFA",
        "source": "Vincent et al., Intensive Care Med 1996; 22:707-710",
        "text": (
            "The SOFA renal score reflects acute kidney injury (AKI): serum creatinine 1.2-1.9 mg/dL (110-170 umol/L) scores 1 point; "
            "2.0-3.4 mg/dL scores 2 points; 3.5-4.9 mg/dL or urine output < 500 mL/day scores 3 points; >= 5.0 mg/dL or urine output < 200 mL/day "
            "scores 4 points. An abrupt rise in creatinine or oliguria in the ICU signifies impaired microvascular renal perfusion."
        ),
        "tags": ["renal", "creatinine", "kidney", "urine output", "sofa"]
    },
    {
        "id": "qsofa_criteria_06",
        "title": "qSOFA (Quick SOFA) Bedside Early Screening",
        "guideline": "qSOFA",
        "source": "Seymour et al., JAMA 2016; 315(8):762-774",
        "text": (
            "qSOFA is a simplified bedside prompt incorporating 3 clinical criteria: (1) Respiratory rate >= 22 breaths/min, "
            "(2) Altered mentation (Glasgow Coma Scale < 15), and (3) Systolic blood pressure <= 100 mmHg. Presence of 2 or more qSOFA "
            "points indicates high risk of deterioration, prolonged ICU stay, or in-hospital death, warranting immediate clinical escalation "
            "and organ dysfunction testing."
        ),
        "tags": ["qsofa", "screening", "resp_rate", "sbp", "triage"]
    },
    {
        "id": "news2_respiratory_07",
        "title": "NEWS2: Respiratory Rate and Oxygen Saturation Triggers",
        "guideline": "NEWS2",
        "source": "Royal College of Physicians, NEWS2 Report, London, 2017",
        "text": (
            "National Early Warning Score 2 (NEWS2) designates respiratory rate as the most sensitive marker of acute deterioration. "
            "Respiratory rate 21-24 breaths/min scores 2 points; >= 25 breaths/min scores 3 points (severe trigger). Oxygen saturation (SpO2) "
            "92-93% scores 2 points; <= 91% scores 3 points. Supplemental oxygen delivery automatically adds 2 points. Combined tachypnea "
            "and desaturation represents an urgent trigger for clinical review."
        ),
        "tags": ["news2", "resp_rate", "spo2", "tachypnea", "hypoxia"]
    },
    {
        "id": "news2_circulation_08",
        "title": "NEWS2: Hemodynamic and Temperature Parameters",
        "guideline": "NEWS2",
        "source": "Royal College of Physicians, NEWS2 Report, London, 2017",
        "text": (
            "Under NEWS2: Heart rate 111-130 bpm scores 2 points; >= 131 bpm scores 3 points; bradycardia 41-50 bpm scores 1 point. "
            "Systolic BP 91-100 mmHg scores 2 points; <= 90 mmHg scores 3 points. Body temperature <= 35.0 C (hypothermia) scores 3 points; "
            "38.1-39.0 C scores 1 point; >= 39.1 C scores 2 points. An aggregate NEWS2 score of 5-6 indicates medium clinical risk requiring "
            "urgent medical review; a score of 7 or higher triggers emergency multi-disciplinary team response."
        ),
        "tags": ["news2", "heart_rate", "sbp", "temp", "fever", "hypothermia", "escalation"]
    },
    {
        "id": "lab_lactate_wbc_09",
        "title": "Laboratory Biomarkers: Lactate Dynamics and Leukocytosis",
        "guideline": "Surviving Sepsis Campaign",
        "source": "Evans et al., Crit Care Med 2021; 49(11):e1063-e1143",
        "text": (
            "Serum lactate is a surrogate marker for tissue hypoperfusion, anaerobic glycolysis, and adrenergic stimulation. "
            "Initial lactate > 2.0 mmol/L warrants resuscitation; lactate clearance (reduction by >= 10-20% over 2-4 hours) is associated "
            "with significantly decreased mortality. White blood cell count (WBC) > 12,000 /uL (leukocytosis) or < 4,000 /uL (leukopenia), "
            "or > 10% immature bands, signals systemic inflammatory response to infection."
        ),
        "tags": ["lactate", "wbc", "biomarkers", "surviving sepsis", "clearance"]
    }
]
