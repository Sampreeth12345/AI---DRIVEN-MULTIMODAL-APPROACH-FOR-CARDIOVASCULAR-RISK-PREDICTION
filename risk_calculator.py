"""
ASCVD 10-Year Risk Calculator
==============================

Implements the 2013 ACC/AHA Pooled Cohort Equations for
predicting 10-year atherosclerotic cardiovascular disease (ASCVD) risk.

Reference:
    Goff DC Jr, et al. 2013 ACC/AHA Guideline on the Assessment of 
    Cardiovascular Risk. Circulation. 2014;129(25 Suppl 2):S49-73.
    DOI: 10.1161/01.cir.0000437741.48606.98

Clinical Risk Stratification:
    - <5%: Low risk
    - 5-7.5%: Borderline risk
    - 7.5-20%: Intermediate risk
    - ≥20%: High risk

Author: CAD Multimodal Fusion Project
License: Research Use Only
"""

import numpy as np
from typing import Dict, Tuple,List
from dataclasses import dataclass


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class PatientData:
    """
    Patient clinical data for ASCVD risk calculation.
    
    All 11 inputs match the NHANES extended feature set
    from the preprocessing pipeline.
    """
    # Required ASCVD calculator inputs
    age: float                    # years (40-79 for validated range)
    sex: str                      # "Male" or "Female"
    race: str                     # "White", "Black", "Other"
    total_cholesterol: float      # mg/dL
    hdl_cholesterol: float        # mg/dL
    systolic_bp: float            # mmHg
    on_bp_medication: bool        # True/False
    diabetes: bool                # True/False
    current_smoker: bool          # True/False
    
    # Extended features (not in standard ASCVD but clinically relevant)
    bmi: float = None             # kg/m²
    hba1c: float = None           # %
    hs_crp: float = None          # mg/L (inflammatory marker)
    
    def validate(self) -> Tuple[bool, str]:
        """Validate input ranges."""
        if not (40 <= self.age <= 79):
            return False, "Age must be 40-79 years (validated ASCVD range)"
        if self.sex not in ["Male", "Female"]:
            return False, "Sex must be 'Male' or 'Female'"
        if self.race not in ["White", "Black", "Other"]:
            return False, "Race must be 'White', 'Black', or 'Other'"
        if not (130 <= self.total_cholesterol <= 320):
            return False, "Total cholesterol must be 130-320 mg/dL"
        if not (20 <= self.hdl_cholesterol <= 100):
            return False, "HDL cholesterol must be 20-100 mg/dL"
        if not (90 <= self.systolic_bp <= 200):
            return False, "Systolic BP must be 90-200 mmHg"
        return True, "Valid"


# ============================================================
# ASCVD RISK CALCULATOR (2013 POOLED COHORT EQUATIONS)
# ============================================================

class ASCVDRiskCalculator:
    """
    Calculates 10-year ASCVD risk using the 2013 ACC/AHA
    Pooled Cohort Equations.
    
    ASCVD is defined as:
    - Nonfatal myocardial infarction
    - CHD death
    - Nonfatal stroke
    - Fatal stroke
    """
    
    # Coefficients from 2013 ACC/AHA guidelines
    # Format: (age, age², total_chol, HDL, treated_BP, untreated_BP, 
    #          current_smoker, diabetes)
    
    COEFFICIENTS = {
        "White_Male": {
            "ln_age": 12.344,
            "ln_age_squared": 0.0,
            "ln_total_chol": 11.853,
            "ln_age_ln_total_chol": -2.664,
            "ln_hdl": -7.990,
            "ln_age_ln_hdl": 1.769,
            "ln_treated_sbp": 1.797,
            "ln_untreated_sbp": 1.764,
            "current_smoker": 7.837,
            "ln_age_smoker": -1.795,
            "diabetes": 0.658,
            "baseline_survival": 0.9144,
            "mean_coefficient_value": 61.18
        },
        "Black_Male": {
            "ln_age": 2.469,
            "ln_age_squared": 0.0,
            "ln_total_chol": 0.302,
            "ln_age_ln_total_chol": 0.0,
            "ln_hdl": -0.307,
            "ln_age_ln_hdl": 0.0,
            "ln_treated_sbp": 1.916,
            "ln_untreated_sbp": 1.809,
            "current_smoker": 0.549,
            "ln_age_smoker": 0.0,
            "diabetes": 0.645,
            "baseline_survival": 0.8954,
            "mean_coefficient_value": 19.54
        },
        "White_Female": {
            "ln_age": -29.799,
            "ln_age_squared": 4.884,
            "ln_total_chol": 13.540,
            "ln_age_ln_total_chol": -3.114,
            "ln_hdl": -13.578,
            "ln_age_ln_hdl": 3.149,
            "ln_treated_sbp": 2.019,
            "ln_untreated_sbp": 1.957,
            "current_smoker": 7.574,
            "ln_age_smoker": -1.665,
            "diabetes": 0.661,
            "baseline_survival": 0.9665,
            "mean_coefficient_value": -29.18
        },
        "Black_Female": {
            "ln_age": 17.114,
            "ln_age_squared": 0.0,
            "ln_total_chol": 0.940,
            "ln_age_ln_total_chol": 0.0,
            "ln_hdl": -18.920,
            "ln_age_ln_hdl": 4.475,
            "ln_treated_sbp": 29.291,
            "ln_age_smoker": 0.0,
            "ln_untreated_sbp": 27.820,
            "current_smoker": 0.691,
            "diabetes": 0.874,
            "baseline_survival": 0.9533,
            "mean_coefficient_value": 86.61
        }
    }
    
    def __init__(self):
        """Initialize ASCVD risk calculator."""
        pass
    
    def calculate_risk(self, patient: PatientData) -> Dict[str, float]:
        """
        Calculate 10-year ASCVD risk.
        
        Args:
            patient: PatientData object with required fields
            
        Returns:
            Dictionary with:
            - risk_percent: 10-year ASCVD risk (%)
            - risk_category: "Low", "Borderline", "Intermediate", or "High"
            - individual_sum: Individual sum from equation
            - mean_sum: Mean coefficient value
            
        Raises:
            ValueError: If patient data is invalid
        """
        
        # Validate input
        valid, message = patient.validate()
        if not valid:
            raise ValueError(f"Invalid patient data: {message}")
        
        # Select coefficient set based on race and sex
        race_key = patient.race if patient.race in ["White", "Black"] else "White"
        coef_key = f"{race_key}_{patient.sex}"
        
        if coef_key not in self.COEFFICIENTS:
            raise ValueError(f"No coefficients available for {coef_key}")
        
        coef = self.COEFFICIENTS[coef_key]
        
        # Calculate natural logs
        ln_age = np.log(patient.age)
        ln_age_squared = ln_age ** 2
        ln_total_chol = np.log(patient.total_cholesterol)
        ln_hdl = np.log(patient.hdl_cholesterol)
        
        # Determine BP term (treated vs untreated)
        if patient.on_bp_medication:
            ln_sbp_term = np.log(patient.systolic_bp) * coef["ln_treated_sbp"]
        else:
            ln_sbp_term = np.log(patient.systolic_bp) * coef["ln_untreated_sbp"]
        
        # Calculate individual sum
        individual_sum = (
            coef["ln_age"] * ln_age +
            coef["ln_age_squared"] * ln_age_squared +
            coef["ln_total_chol"] * ln_total_chol +
            coef["ln_age_ln_total_chol"] * ln_age * ln_total_chol +
            coef["ln_hdl"] * ln_hdl +
            coef["ln_age_ln_hdl"] * ln_age * ln_hdl +
            ln_sbp_term +
            coef["current_smoker"] * (1 if patient.current_smoker else 0) +
            coef["ln_age_smoker"] * ln_age * (1 if patient.current_smoker else 0) +
            coef["diabetes"] * (1 if patient.diabetes else 0)
        )
        
        # Calculate 10-year risk
        baseline_survival = coef["baseline_survival"]
        mean_sum = coef["mean_coefficient_value"]
        
        risk_decimal = 1 - (baseline_survival ** np.exp(individual_sum - mean_sum))
        risk_percent = risk_decimal * 100
        
        # Determine risk category
        if risk_percent < 5:
            category = "Low"
        elif risk_percent < 7.5:
            category = "Borderline"
        elif risk_percent < 20:
            category = "Intermediate"
        else:
            category = "High"
        
        return {
            "risk_percent": round(risk_percent, 2),
            "risk_category": category,
            "individual_sum": round(individual_sum, 4),
            "mean_sum": round(mean_sum, 4)
        }
    
    def calculate_risk_with_modifiers(
        self,
        patient: PatientData
    ) -> Dict[str, any]:
        """
        Calculate ASCVD risk with additional risk modifiers.
        
        Incorporates extended features (HbA1c, hs-CRP, BMI) as risk enhancers
        per 2019 ACC/AHA guidelines.
        
        Args:
            patient: PatientData with extended features
            
        Returns:
            Dictionary with base risk + modifier analysis
        """
        
        # Calculate base ASCVD risk
        base_risk = self.calculate_risk(patient)
        
        # Identify risk enhancers
        enhancers = []
        
        if patient.bmi and patient.bmi >= 30:
            enhancers.append("Obesity (BMI ≥30)")
        
        if patient.hba1c:
            if patient.hba1c >= 6.5:
                enhancers.append("Poor glycemic control (HbA1c ≥6.5%)")
            elif patient.hba1c >= 5.7:
                enhancers.append("Prediabetes (HbA1c 5.7-6.4%)")
        
        if patient.hs_crp and patient.hs_crp >= 2.0:
            enhancers.append("Elevated inflammation (hs-CRP ≥2.0 mg/L)")
        
        # Calculate non-HDL cholesterol
        non_hdl = patient.total_cholesterol - patient.hdl_cholesterol
        if non_hdl >= 160:
            enhancers.append("Elevated non-HDL cholesterol (≥160 mg/dL)")
        
        # LDL estimate (Friedewald if triglycerides available, else non-HDL - 30)
        ldl_estimate = non_hdl - 30
        if ldl_estimate >= 160:
            enhancers.append("Persistently elevated LDL (≥160 mg/dL)")
        
        # Determine if risk enhancers warrant risk escalation
        escalation_warranted = False
        if base_risk["risk_category"] in ["Borderline", "Intermediate"] and enhancers:
            escalation_warranted = True
        
        return {
            **base_risk,
            "risk_enhancers": enhancers,
            "escalation_warranted": escalation_warranted,
            "clinical_interpretation": self._get_clinical_interpretation(
                base_risk, enhancers, escalation_warranted
            )
        }
    
    def _get_clinical_interpretation(
        self,
        base_risk: Dict,
        enhancers: List[str],
        escalation: bool
    ) -> str:
        """Generate clinical interpretation text."""
        
        risk_pct = base_risk["risk_percent"]
        category = base_risk["risk_category"]
        
        interp = f"Patient has a {risk_pct:.1f}% 10-year ASCVD risk ({category} risk). "
        
        if category == "Low":
            interp += "Focus on healthy lifestyle behaviors. Statin therapy generally not indicated unless LDL-C ≥190 mg/dL."
        elif category == "Borderline":
            if enhancers:
                interp += f"Risk enhancers present ({len(enhancers)} identified). Consider moderate-intensity statin therapy and CAC scoring for further risk stratification."
            else:
                interp += "Clinician-patient risk discussion recommended. Consider statin therapy if additional risk factors emerge."
        elif category == "Intermediate":
            interp += "Moderate-intensity statin recommended. Consider CAC scoring if decision uncertain. "
            if enhancers:
                interp += "Risk enhancers support statin initiation."
        else:  # High
            interp += "High-intensity statin therapy strongly recommended. Target ≥50% LDL-C reduction. Consider cardiology referral."
        
        return interp


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

def calculate_ascvd_risk(
    age: float,
    sex: str,
    race: str,
    total_cholesterol: float,
    hdl_cholesterol: float,
    systolic_bp: float,
    on_bp_medication: bool,
    diabetes: bool,
    current_smoker: bool,
    bmi: float = None,
    hba1c: float = None,
    hs_crp: float = None
) -> Dict:
    """
    Convenience function for ASCVD risk calculation.
    
    Args:
        age: Years (40-79)
        sex: "Male" or "Female"
        race: "White", "Black", or "Other"
        total_cholesterol: mg/dL
        hdl_cholesterol: mg/dL
        systolic_bp: mmHg
        on_bp_medication: True/False
        diabetes: True/False
        current_smoker: True/False
        bmi: kg/m² (optional)
        hba1c: % (optional)
        hs_crp: mg/L (optional)
        
    Returns:
        Dictionary with risk calculation results
        
    Example:
        >>> risk = calculate_ascvd_risk(
        ...     age=55, sex="Male", race="White",
        ...     total_cholesterol=200, hdl_cholesterol=45,
        ...     systolic_bp=130, on_bp_medication=False,
        ...     diabetes=False, current_smoker=True
        ... )
        >>> print(f"10-year risk: {risk['risk_percent']}%")
    """
    
    patient = PatientData(
        age=age,
        sex=sex,
        race=race,
        total_cholesterol=total_cholesterol,
        hdl_cholesterol=hdl_cholesterol,
        systolic_bp=systolic_bp,
        on_bp_medication=on_bp_medication,
        diabetes=diabetes,
        current_smoker=current_smoker,
        bmi=bmi,
        hba1c=hba1c,
        hs_crp=hs_crp
    )
    
    calculator = ASCVDRiskCalculator()
    return calculator.calculate_risk_with_modifiers(patient)


def get_risk_category_color(category: str) -> str:
    """Return color code for risk category (for UI visualization)."""
    colors = {
        "Low": "#2ecc71",        # green
        "Borderline": "#f39c12", # orange
        "Intermediate": "#e67e22",  # dark orange
        "High": "#e74c3c"        # red
    }
    return colors.get(category, "#95a5a6")


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("ASCVD 10-YEAR RISK CALCULATOR — EXAMPLE USAGE")
    print("="*60)
    
    # Example 1: Low risk patient
    print("\n--- Example 1: Low Risk Patient ---")
    risk1 = calculate_ascvd_risk(
        age=45,
        sex="Female",
        race="White",
        total_cholesterol=180,
        hdl_cholesterol=60,
        systolic_bp=110,
        on_bp_medication=False,
        diabetes=False,
        current_smoker=False,
        bmi=22.5,
        hba1c=5.2,
        hs_crp=0.8
    )
    print(f"10-year ASCVD risk: {risk1['risk_percent']}%")
    print(f"Risk category: {risk1['risk_category']}")
    print(f"Clinical interpretation: {risk1['clinical_interpretation']}")
    
    # Example 2: High risk patient
    print("\n--- Example 2: High Risk Patient ---")
    risk2 = calculate_ascvd_risk(
        age=65,
        sex="Male",
        race="Black",
        total_cholesterol=240,
        hdl_cholesterol=35,
        systolic_bp=145,
        on_bp_medication=True,
        diabetes=True,
        current_smoker=True,
        bmi=32.0,
        hba1c=7.8,
        hs_crp=3.5
    )
    print(f"10-year ASCVD risk: {risk2['risk_percent']}%")
    print(f"Risk category: {risk2['risk_category']}")
    print(f"Risk enhancers: {', '.join(risk2['risk_enhancers'])}")
    print(f"Clinical interpretation: {risk2['clinical_interpretation']}")
    
    # Example 3: Borderline risk with enhancers
    print("\n--- Example 3: Borderline Risk with Enhancers ---")
    risk3 = calculate_ascvd_risk(
        age=52,
        sex="Female",
        race="White",
        total_cholesterol=220,
        hdl_cholesterol=50,
        systolic_bp=128,
        on_bp_medication=False,
        diabetes=False,
        current_smoker=False,
        bmi=31.0,
        hba1c=6.0,
        hs_crp=2.8
    )
    print(f"10-year ASCVD risk: {risk3['risk_percent']}%")
    print(f"Risk category: {risk3['risk_category']}")
    print(f"Risk enhancers: {', '.join(risk3['risk_enhancers'])}")
    print(f"Escalation warranted: {risk3['escalation_warranted']}")
    print(f"Clinical interpretation: {risk3['clinical_interpretation']}")
    
    print("\n✓ Risk calculator test complete")
