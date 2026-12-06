"""
ClarICU: GenAI Clinical Narrative & Patient-Scoped Conversational Assistant
Native Backend LLM Engine supporting Groq (Llama 3.3 70B / 3.1 8B),
OpenAI, and local deterministic clinical consensus synthesis.
"""
import os
import sys
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables from .env if present
try:
    from dotenv import load_dotenv
    env_locations = [
        Path(__file__).resolve().parent.parent / ".env",
        PROJECT_ROOT / ".env",
        Path.cwd() / ".env"
    ]
    for loc in env_locations:
        if loc.exists():
            load_dotenv(loc, override=False)
except ImportError:
    pass


class ClinicalNarrativeEngine:
    def __init__(self, retriever=None, api_key=None):
        self.retriever = retriever
        
        # Read API keys from environment or parameter
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.openai_api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        
        # Models configuration
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def _get_llm_client(self):
        """
        Returns configured client and model name.
        Prioritizes Groq API, then OpenAI, then None for fallback.
        """
        # 1. Groq API
        groq_key = self.groq_api_key or os.getenv("GROQ_API_KEY")
        if groq_key and groq_key.strip() and not groq_key.startswith("your_"):
            try:
                # Check for native groq package
                try:
                    from groq import Groq
                    return Groq(api_key=groq_key.strip()), self.groq_model, "groq"
                except ImportError:
                    import openai
                    client = openai.OpenAI(
                        base_url="https://api.groq.com/openai/v1",
                        api_key=groq_key.strip()
                    )
                    return client, self.groq_model, "groq"
            except Exception as e:
                print(f"Notice: Failed to initialize Groq client ({e})")

        # 2. OpenAI API
        openai_key = self.openai_api_key or os.getenv("OPENAI_API_KEY")
        if openai_key and openai_key.strip():
            try:
                import openai
                return openai.OpenAI(api_key=openai_key.strip()), self.openai_model, "openai"
            except Exception as e:
                print(f"Notice: Failed to initialize OpenAI client ({e})")

        return None, None, "deterministic"

    def generate_narrative(self, patient_id, hour, risk_score, threshold, is_elevated,
                           top_drivers_pos, top_drivers_neg, retrieved_guidelines=None):
        """
        Generates a grounded plain-language clinical explanation.
        If a Groq or OpenAI API key is set on the backend, invokes the live LLM.
        Otherwise, uses the local deterministic clinical template synthesizer.
        """
        pos_details = []
        for d in top_drivers_pos[:4]:
            val_str = f"{d['raw_value']:.1f} {d['unit']}" if d.get('raw_value') is not None else "altered trend"
            norm_str = f"(normal: {d['normal_range']})" if d.get('normal_range') else ""
            pos_details.append(f"- {d['feature'].replace('_', ' ').title()}: {val_str} {norm_str} (+{d['shap_value']:.3f} SHAP impact)")
            
        neg_details = []
        for d in top_drivers_neg[:3]:
            val_str = f"{d['raw_value']:.1f} {d['unit']}" if d.get('raw_value') is not None else "normal baseline"
            neg_details.append(f"- {d['feature'].replace('_', ' ').title()}: {val_str} (-{abs(d['shap_value']):.3f} SHAP impact)")

        guideline_text = ""
        if retrieved_guidelines:
            for g in retrieved_guidelines[:2]:
                guideline_text += f"\n[{g['guideline']}] {g['title']}: {g['text']} (Source: {g['source']})\n"

        client, model_name, provider = self._get_llm_client()
        if client:
            try:
                prompt = f"""You are a clinical decision-support AI assistant explaining an early warning deterioration model (ClarICU).
STRICT RULES:
1. Do NOT invent, recalculate, or modify the risk score.
2. The risk score was determined by a validated XGBoost model. Your job is ONLY to translate the score and SHAP feature drivers into a clear, professional clinical narrative.
3. Explicitly cite the provided clinical guidelines.
4. Maintain an objective clinical tone and include an academic prototype disclaimer.

PATIENT CONTEXT:
- Patient ID: #{patient_id}
- Observation Hour: {hour}
- Deterioration Risk Probability: {risk_score*100:.1f}%
- Operating Decision Threshold: {threshold*100:.1f}%
- Alert Status: {'ELEVATED RISK - SEPSIS ALERT' if is_elevated else 'LOW RISK - STABLE'}

TOP SHAP RISK DRIVERS (Pushing Risk Higher):
{chr(10).join(pos_details)}

TOP PROTECTIVE FACTORS:
{chr(10).join(neg_details)}

RETRIEVED GUIDELINE EVIDENCE:
{guideline_text}

Generate a clear, structured clinical assessment and explanation now."""

                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=1200
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"Notice: Live LLM invocation ({provider}/{model_name}) fallback to template synthesizer ({e})")

        # Fallback Deterministic Synthesizer
        status_text = "ELEVATED RISK — SEPSIS ALERT" if is_elevated else "LOW RISK — PHYSIOLOGICALLY STABLE"
        risk_pct = risk_score * 100
        thresh_pct = threshold * 100

        pos_lines = [f"• **{d['feature'].replace('_', ' ').title()}**: {d.get('raw_value', 'Trend') if d.get('raw_value') is not None else ''} {d.get('unit', '')} (normal: {d.get('normal_range', 'norm')}) — positive contribution (+{d['shap_value']:.3f} SHAP)." for d in top_drivers_pos[:4]]
        neg_lines = [f"• **{d['feature'].replace('_', ' ').title()}**: {d.get('raw_value', 'Stable')} — protective factor (-{abs(d['shap_value']):.3f} SHAP)." for d in top_drivers_neg[:3]]
        
        pos_summary = "\n".join(pos_lines) if pos_lines else "No severe risk-increasing anomalies detected."
        neg_summary = "\n".join(neg_lines) if neg_lines else "No strong protective dampeners."

        guideline_citations = []
        if retrieved_guidelines:
            for g in retrieved_guidelines[:2]:
                guideline_citations.append(f"**[{g['guideline']}] {g['title']}**\n> {g['text']}\n*(Source: {g['source']})*")
        guideline_section = "\n\n".join(guideline_citations) if guideline_citations else "No specific guideline text matched."

        narrative = f"""### Clinical Assessment & Explanation

**Status**: **{status_text}**  
**Estimated Deterioration Probability**: **{risk_pct:.1f}%** (Operating Decision Threshold: {thresh_pct:.1f}%)

#### 1. Core Model Decision Summary
At ICU Stay Hour **{hour}**, Patient **#{patient_id}** exhibits a calculated sepsis risk score of **{risk_score:.3f}**. This prediction is generated by the validated XGBoost engine trained on 92 temporal physiological features. {"The score exceeds the alert threshold, indicating acute risk of organ deterioration within the upcoming ICU monitoring window." if is_elevated else "The score remains well below the alert threshold, reflecting stable hemodynamics and organ function."}

#### 2. Key Physiological Drivers (SHAP Local Explanation)
The model's decision for this specific hour was primarily driven by:
{pos_summary}

**Stabilizing Factors**:
{neg_summary}

#### 3. Grounding in Clinical Guidelines (RAG Evidence)
The observed physiological deviations correlate directly with established consensus guidelines:
{guideline_section}

#### 4. Clinical Context & Vigilance Suggestions
{"- Verify arterial blood gas (ABG) and repeat serum lactate within 2 to 4 hours to assess metabolic clearance." if is_elevated else "- Maintain routine hourly vital sign monitoring."}
{"- Re-evaluate fluid responsiveness and monitor for early signs of peripheral hypoperfusion or altered mental status." if is_elevated else "- Continue standard ICU supportive care protocols."}
{"- Screen for possible infectious foci and obtain blood cultures if new fever or worsening leukocytosis emerges." if is_elevated else "- No immediate escalation protocol required based on current parameters."}

---
*Disclaimer: ClarICU is an AI research decision-support prototype developed for academic evaluation. All clinical decisions remain solely the responsibility of the licensed attending medical team.*
"""
        return narrative

    def answer_question(self, question, context):
        q = question.lower()
        pid = context.get("patient_id", "Unknown")
        hour = context.get("hour", "Unknown")
        score = context.get("risk_score", 0.0)
        thresh = context.get("threshold", 0.0873)
        drivers = context.get("top_drivers_pos", [])
        
        driver_names = [d["feature"].replace("_", " ") for d in drivers[:3]]
        drivers_text = ", ".join(driver_names) if driver_names else "overall vital trends"

        client, model_name, provider = self._get_llm_client()
        if client:
            try:
                prompt = f"""You are the ClarICU clinical conversational assistant.
Answer this clinician's question about Patient #{pid} at ICU Hour {hour}.
Risk score: {score:.3f} (Operating Threshold: {thresh:.3f}).
Top SHAP risk drivers: {drivers_text}.

Clinician Question: {question}
Answer concisely, scientifically, and ground your response in clinical facts and medical ethics."""

                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1024
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"Notice: Chat LLM invocation ({provider}/{model_name}) fallback to rule assistant ({e})")

        # Deterministic Rule Assistant
        if "why" in q or "reason" in q or "cause" in q or "contribute" in q:
            return (
                f"For Patient #{pid} at Hour {hour}, the model predicted a deterioration score of {score:.3f} "
                f"(alert threshold: {thresh:.3f}). The primary reasons identified by SHAP local feature attribution "
                f"are acute shifts in: **{drivers_text}**. These factors pushed the probability higher, reflecting early "
                f"hemodynamic and metabolic stress before overt clinical collapse."
            )
        elif "guideline" in q or "sofa" in q or "sepsis" in q or "news" in q:
            if self.retriever:
                docs = self.retriever.retrieve(question, top_k=2)
                resp = "Relevant clinical guideline evidence:\n\n"
                for d in docs:
                    resp += f"• **{d['guideline']} ({d['title']})**: {d['text']}\n*(Source: {d['source']})*\n\n"
                return resp
            return "According to Sepsis-3 and SOFA guidelines, acute organ dysfunction is identified by deteriorating respiration (PaO2/FiO2), circulatory collapse (hypotension requiring vasopressors), or elevated serum lactate (> 2 mmol/L)."
        elif "lactate" in q:
            return (
                "Hyperlactatemia (> 2.0 mmol/L) is a critical biomarker of tissue hypoperfusion and anaerobic cellular metabolism. "
                "The Surviving Sepsis Campaign recommends measuring lactate immediately and guiding fluid resuscitation to achieve lactate clearance."
            )
        elif "threshold" in q or "cutoff" in q:
            return (
                f"The operating decision threshold is currently set to **{thresh:.4f}**, selected via precision-recall curve analysis "
                f"on the validation set to maximize sensitivity (recall) for early warning while minimizing alert fatigue."
            )
        elif "limitation" in q or "accuracy" in q:
            return (
                "ClarICU is a research prototype trained on historical ICU records from PhysioNet 2019. Limitations include: "
                "(1) Missing laboratory measurements between hourly rounds, (2) Dataset sparsity, and (3) Lack of free-text doctor clinical notes. "
                "The system is designed for decision support and does not replace clinical judgment."
            )
        else:
            return (
                f"Regarding Patient #{pid} at Hour {hour} (Risk Score: {score:.3f}): "
                f"The patient is currently evaluated as {'ELEVATED RISK' if score >= thresh else 'LOW RISK'}. "
                f"The most influential parameters right now are **{drivers_text}**. Please let me know if you would like "
                f"detailed breakdown of any specific lab value, guideline recommendation, or trend over previous hours."
            )
