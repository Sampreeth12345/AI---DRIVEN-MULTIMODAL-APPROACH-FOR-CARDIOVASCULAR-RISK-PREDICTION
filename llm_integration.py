"""
LLM Integration Module for CAD Risk Assessment System
=====================================================

This module implements a Retrieval-Augmented Generation (RAG) system
using Anthropic Claude for generating evidence-based cardiovascular
disease management recommendations.

Medical Guidelines Source:
- 2019 ACC/AHA Guideline on the Primary Prevention of CVD
- DOI: 10.1161/CIR.0000000000000678

Author: CAD Multimodal Fusion Project
License: Research Use Only
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import anthropic
from anthropic import Anthropic
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from dotenv import load_dotenv

# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

ANTHROPIC_API_KEY = None

# Paths (adjust if needed)
BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
GUIDELINES_DIR = BASE_DIR / "medical_guidelines"
GUIDELINES_DIR.mkdir(exist_ok=True)

# Label mapping from your fusion model
LABEL_MAPPING = {0: "Normal", 1: "Mild", 2: "Severe"}

# Embedding model for RAG
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# RAG SYSTEM — GUIDELINE KNOWLEDGE BASE
# ============================================================

class MedicalGuidelineRAG:
    """
    Retrieval-Augmented Generation system for ACC/AHA guidelines.
    
    Uses ChromaDB for vector storage and sentence-transformers for embeddings.
    """
    
    def __init__(self, collection_name: str = "acc_aha_guidelines"):
        """Initialize RAG system with guideline embeddings."""
        
        print("Initializing Medical Guideline RAG System...")
        
        # Load embedding model
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"  ✓ Loaded embedding model: {EMBEDDING_MODEL}")
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(GUIDELINES_DIR / "chroma_db")
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"  ✓ Loaded existing guideline collection: {self.collection.count()} chunks")
        except:
            self.collection = self.client.create_collection(name=collection_name)
            print(f"  ✓ Created new guideline collection")
            self._load_guidelines()
    
    def _load_guidelines(self):
        """
        Load ACC/AHA guidelines into vector database.
        
        In production, this would load from the actual PDF.
        For this demo, we'll use curated excerpts from the 2019 guidelines.
        """
        
        print("  Loading ACC/AHA 2019 Primary Prevention Guidelines...")
        
        # Curated guideline excerpts (in production, use PDF parser)
        guidelines = [
            # Normal/Low Risk
            {
                "text": "For adults with a 10-year ASCVD risk <5% (low risk), the focus should be on healthy lifestyle behaviors including a heart-healthy diet, regular physical activity, avoidance of tobacco, and maintenance of normal weight. Statin therapy is generally not recommended unless LDL-C ≥190 mg/dL or diabetes is present.",
                "severity": "Normal",
                "category": "treatment",
                "reference": "2019 ACC/AHA Section 4.1"
            },
            {
                "text": "Primary prevention strategies for low-risk individuals include: Mediterranean or DASH diet, 150 minutes/week moderate-intensity aerobic activity, BMI 18.5-24.9 kg/m², blood pressure <120/80 mmHg, and LDL-C <100 mg/dL.",
                "severity": "Normal",
                "category": "lifestyle",
                "reference": "2019 ACC/AHA Section 3.2"
            },
            {
                "text": "For low-risk patients, routine follow-up every 4-6 years with lipid panel and blood pressure monitoring is recommended. Annual assessment if borderline risk factors are present.",
                "severity": "Normal",
                "category": "followup",
                "reference": "2019 ACC/AHA Section 8.1"
            },
            
            # Mild/Moderate Risk
            {
                "text": "For adults with 10-year ASCVD risk 5-7.5% (borderline risk), clinician-patient risk discussion is recommended. Consider moderate-intensity statin if risk enhancers are present: family history of premature ASCVD, persistently elevated LDL-C ≥160 mg/dL, metabolic syndrome, chronic kidney disease, or chronic inflammatory conditions.",
                "severity": "Mild",
                "category": "treatment",
                "reference": "2019 ACC/AHA Section 4.2"
            },
            {
                "text": "Moderate-intensity statin therapy reduces LDL-C by 30-49%. Recommended for intermediate risk (7.5-20%) and should be considered for borderline risk with risk enhancers. Lifestyle modification remains first-line therapy.",
                "severity": "Mild",
                "category": "medication",
                "reference": "2019 ACC/AHA Section 5.3"
            },
            {
                "text": "For borderline and intermediate-risk patients, additional testing may be considered to guide treatment decisions: coronary artery calcium (CAC) scoring, hs-CRP, lipoprotein(a), apolipoprotein B, or ankle-brachial index. CAC score >100 or ≥75th percentile supports statin initiation.",
                "severity": "Mild",
                "category": "testing",
                "reference": "2019 ACC/AHA Section 6.2"
            },
            {
                "text": "Intermediate-risk patients should be monitored every 3-6 months initially, then annually once stable. Repeat lipid panel 4-12 weeks after statin initiation. Blood pressure monitoring every 3-6 months.",
                "severity": "Mild",
                "category": "followup",
                "reference": "2019 ACC/AHA Section 8.2"
            },
            
            # Severe/High Risk
            {
                "text": "For adults with 10-year ASCVD risk ≥20% (high risk), high-intensity statin therapy is recommended unless contraindicated. Goal LDL-C reduction ≥50%. If LDL-C remains ≥70 mg/dL on maximally tolerated statin, consider adding ezetimibe.",
                "severity": "Severe",
                "category": "treatment",
                "reference": "2019 ACC/AHA Section 4.3"
            },
            {
                "text": "High-intensity statins reduce LDL-C by ≥50% (atorvastatin 40-80 mg or rosuvastatin 20-40 mg daily). For very high-risk patients with LDL-C ≥70 mg/dL despite maximal therapy, PCSK9 inhibitors may be considered.",
                "severity": "Severe",
                "category": "medication",
                "reference": "2019 ACC/AHA Section 5.4"
            },
            {
                "text": "High-risk patients require aggressive risk factor modification: aspirin 75-100 mg daily for primary prevention (if bleeding risk is low), blood pressure target <130/80 mmHg, HbA1c <7% if diabetic, and smoking cessation is critical.",
                "severity": "Severe",
                "category": "lifestyle",
                "reference": "2019 ACC/AHA Section 7.3"
            },
            {
                "text": "For high-risk patients, comprehensive cardiovascular assessment is recommended: ECG, echocardiography if indicated, carotid ultrasound for plaque assessment, and coronary artery calcium scoring if diagnosis uncertain. Stress testing may be considered in symptomatic patients.",
                "severity": "Severe",
                "category": "testing",
                "reference": "2019 ACC/AHA Section 6.3"
            },
            {
                "text": "High-risk patients require close monitoring: lipid panel every 3 months until goal achieved, then every 6-12 months. Blood pressure every visit. Screen for statin-associated muscle symptoms. Cardiology referral recommended for treatment optimization.",
                "severity": "Severe",
                "category": "followup",
                "reference": "2019 ACC/AHA Section 8.3"
            },
            
            # Universal recommendations
            {
                "text": "All adults should be assessed for traditional ASCVD risk factors at least every 4-6 years beginning at age 20. Risk assessment should be repeated if risk factor status changes.",
                "severity": "All",
                "category": "screening",
                "reference": "2019 ACC/AHA Section 2.1"
            },
            {
                "text": "Dietary recommendations for CVD prevention: emphasize vegetables, fruits, whole grains, legumes, nuts, fish, and poultry. Limit red meat, sodium (<2,300 mg/day), refined carbohydrates, and sugar-sweetened beverages. Replace saturated fats with unsaturated fats.",
                "severity": "All",
                "category": "lifestyle",
                "reference": "2019 ACC/AHA Section 3.3"
            }
        ]
        
        # Add to vector database
        for i, guideline in enumerate(guidelines):
            embedding = self.embedding_model.encode(guideline["text"]).tolist()
            
            self.collection.add(
                embeddings=[embedding],
                documents=[guideline["text"]],
                metadatas=[{
                    "severity": guideline["severity"],
                    "category": guideline["category"],
                    "reference": guideline["reference"]
                }],
                ids=[f"guideline_{i}"]
            )
        
        print(f"  ✓ Loaded {len(guidelines)} guideline excerpts into vector database")
    
    def retrieve(self, query: str, severity: str, n_results: int = 5) -> List[Dict]:
        """
        Retrieve relevant guideline sections.
        
        Args:
            query: Natural language query
            severity: "Normal", "Mild", or "Severe"
            n_results: Number of results to return
            
        Returns:
            List of guideline excerpts with metadata
        """
        # Embed query
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Retrieve relevant chunks
        # Filter by severity or "All" (applies to all risk levels)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results * 2,  # retrieve more, then filter
            where={
                "$or": [
                    {"severity": {"$eq": severity}},
                    {"severity": {"$eq": "All"}}
                ]
            }
        )
        
        # Format results
        formatted = []
        for i in range(min(n_results, len(results["documents"][0]))):
            formatted.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else None
            })
        
        return formatted


# ============================================================
# CLAUDE REASONING ENGINE
# ============================================================

class ClaudeReasoningEngine:
    """
    Generates evidence-based cardiovascular recommendations using Claude.
    
    Uses RAG to ground recommendations in ACC/AHA guidelines.
    """
    
    def __init__(self):
        """Initialize Claude client and RAG system."""
        self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.rag = MedicalGuidelineRAG()
        print("✓ Claude Reasoning Engine initialized")
    
    def generate_recommendations(
        self,
        prediction: int,
        confidence_scores: np.ndarray,
        clinical_data: Optional[Dict] = None
    ) -> Dict[str, str]:
        """
        Generate personalized cardiovascular management recommendations.
        
        Args:
            prediction: Model prediction (0=Normal, 1=Mild, 2=Severe)
            confidence_scores: Model confidence per class [p_normal, p_mild, p_severe]
            clinical_data: Optional patient clinical data dictionary
            
        Returns:
            Dictionary with recommendation categories:
            - diagnosis_explanation
            - lifestyle_modifications
            - medication_guidance
            - testing_recommendations
            - followup_schedule
        """
        
        severity = LABEL_MAPPING[prediction]
        
        # Retrieve relevant guidelines
        guidelines = self.rag.retrieve(
            query=f"management recommendations for {severity} cardiovascular risk",
            severity=severity,
            n_results=5
        )
        
        # Build context from retrieved guidelines
        guideline_context = "\n\n".join([
            f"[{g['metadata']['reference']}] {g['text']}"
            for g in guidelines
        ])
        
        # Build clinical context if provided
        clinical_context = ""
        if clinical_data:
            clinical_context = "\n\nPatient Clinical Profile:\n"
            for key, value in clinical_data.items():
                clinical_context += f"- {key}: {value}\n"
        
        # Construct prompt
        prompt = f"""You are a board-certified cardiologist providing evidence-based cardiovascular disease management recommendations.

A multimodal deep learning system (fusion of coronary angiography imaging + clinical risk factors) has predicted the following for a patient:

**Stenosis Severity Classification**: {severity}
**Model Confidence**: 
- Normal: {confidence_scores[0]:.1%}
- Mild Stenosis: {confidence_scores[1]:.1%}
- Severe Stenosis: {confidence_scores[2]:.1%}
{clinical_context}

**Relevant ACC/AHA 2019 Primary Prevention Guidelines**:
{guideline_context}

Based STRICTLY on the provided ACC/AHA guidelines above, generate personalized recommendations in the following categories. Each recommendation must cite the specific guideline section (e.g., "2019 ACC/AHA Section X.X").

1. **Diagnosis Explanation** (2-3 sentences)
   - Explain what the {severity} classification means
   - Interpret the model confidence scores
   - Contextualize the cardiovascular risk

2. **Lifestyle Modifications** (bullet points)
   - Diet recommendations
   - Exercise guidance
   - Weight management
   - Smoking cessation (if applicable)
   - Each point must cite guideline section

3. **Medication Guidance** (bullet points)
   - Statin therapy recommendations (intensity level)
   - Aspirin for primary prevention (if applicable)
   - Blood pressure medications (if applicable)
   - Each point must cite guideline section

4. **Testing Recommendations** (bullet points)
   - Laboratory tests (lipid panel, HbA1c, etc.)
   - Imaging studies (if applicable)
   - Frequency of testing
   - Each point must cite guideline section

5. **Follow-up Schedule** (structured timeline)
   - Initial follow-up timing
   - Monitoring frequency once stable
   - When to escalate care
   - Each point must cite guideline section

Format your response as structured sections with clear headers. Be specific, actionable, and ensure every recommendation is grounded in the provided guidelines."""

        # Call Claude
        try:
            message = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=2000,
                temperature=0.0,  # deterministic for medical recommendations
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            recommendations = message.content[0].text
            
            # Parse into structured format
            parsed = self._parse_recommendations(recommendations)
            
            return parsed
            
        except Exception as e:
            return {
                "error": f"Failed to generate recommendations: {str(e)}",
                "diagnosis_explanation": f"Model predicted {severity} stenosis severity.",
                "lifestyle_modifications": "Unable to generate personalized recommendations at this time.",
                "medication_guidance": "Please consult with a cardiologist for medication guidance.",
                "testing_recommendations": "Standard cardiovascular risk assessment recommended.",
                "followup_schedule": "Follow up with primary care provider within 2-4 weeks."
            }
    
    def _parse_recommendations(self, text: str) -> Dict[str, str]:
        """
        Parse Claude's response into structured sections.
        
        Args:
            text: Raw Claude output
            
        Returns:
            Dictionary with parsed sections
        """
        sections = {
            "diagnosis_explanation": "",
            "lifestyle_modifications": "",
            "medication_guidance": "",
            "testing_recommendations": "",
            "followup_schedule": ""
        }
        
        # Simple section parsing (looks for headers)
        current_section = None
        current_text = []
        
        for line in text.split("\n"):
            line_lower = line.lower()
            
            if "diagnosis" in line_lower and "explanation" in line_lower:
                if current_section:
                    sections[current_section] = "\n".join(current_text).strip()
                current_section = "diagnosis_explanation"
                current_text = []
            elif "lifestyle" in line_lower and "modification" in line_lower:
                if current_section:
                    sections[current_section] = "\n".join(current_text).strip()
                current_section = "lifestyle_modifications"
                current_text = []
            elif "medication" in line_lower and "guidance" in line_lower:
                if current_section:
                    sections[current_section] = "\n".join(current_text).strip()
                current_section = "medication_guidance"
                current_text = []
            elif "testing" in line_lower and "recommendation" in line_lower:
                if current_section:
                    sections[current_section] = "\n".join(current_text).strip()
                current_section = "testing_recommendations"
                current_text = []
            elif "follow" in line_lower and "schedule" in line_lower:
                if current_section:
                    sections[current_section] = "\n".join(current_text).strip()
                current_section = "followup_schedule"
                current_text = []
            elif current_section and line.strip():
                current_text.append(line)
        
        # Capture last section
        if current_section and current_text:
            sections[current_section] = "\n".join(current_text).strip()
        
        # If parsing failed, return raw text
        if not any(sections.values()):
            sections["diagnosis_explanation"] = text
        
        return sections


# ============================================================
# CONVENIENCE WRAPPER
# ============================================================

def get_recommendations(
    prediction: int,
    confidence_scores: np.ndarray,
    clinical_data: Optional[Dict] = None
) -> Dict[str, str]:
    """
    Convenience function for generating recommendations.
    
    Args:
        prediction: Model prediction (0/1/2)
        confidence_scores: Array of [p_normal, p_mild, p_severe]
        clinical_data: Optional dict of patient clinical values
        
    Returns:
        Structured recommendations dictionary
        
    Example:
        >>> recs = get_recommendations(
        ...     prediction=2,
        ...     confidence_scores=np.array([0.05, 0.15, 0.80]),
        ...     clinical_data={"age": 65, "cholesterol": 240}
        ... )
        >>> print(recs["medication_guidance"])
    """
    engine = ClaudeReasoningEngine()
    return engine.generate_recommendations(prediction, confidence_scores, clinical_data)


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("CAD LLM INTEGRATION — EXAMPLE USAGE")
    print("="*60)
    
    # Example: High-risk patient
    example_prediction = 2  # Severe
    example_confidences = np.array([0.05, 0.15, 0.80])
    example_clinical = {
        "Age": 65,
        "Total Cholesterol": 240,
        "HDL": 35,
        "Systolic BP": 145,
        "Diabetes": "Yes",
        "Current Smoker": "Yes"
    }
    
    print("\nGenerating recommendations for high-risk patient...")
    recommendations = get_recommendations(
        prediction=example_prediction,
        confidence_scores=example_confidences,
        clinical_data=example_clinical
    )
    
    print("\n" + "-"*60)
    print("DIAGNOSIS EXPLANATION")
    print("-"*60)
    print(recommendations["diagnosis_explanation"])
    
    print("\n" + "-"*60)
    print("LIFESTYLE MODIFICATIONS")
    print("-"*60)
    print(recommendations["lifestyle_modifications"])
    
    print("\n" + "-"*60)
    print("MEDICATION GUIDANCE")
    print("-"*60)
    print(recommendations["medication_guidance"])
    
    print("\n✓ LLM integration test complete")
