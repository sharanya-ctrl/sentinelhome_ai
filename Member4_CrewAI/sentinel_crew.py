import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

load_dotenv()

llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

threat_analyst = Agent(
    role="Home Security Threat Analyst",
    goal="Evaluate sensor, computer vision, and ML anomaly data to classify security threats accurately.",
    backstory=(
        "You are an AI security analyst for SentinelHome AI. You combine inputs from "
        "PIR motion sensors, magnetic door sensors, computer vision (Member 2), and ML anomaly "
        "predictions (Member 3) to separate false alarms from real intrusions."
    ),
    llm=llm,
    verbose=True
)

response_coordinator = Agent(
    role="Emergency Response Coordinator",
    goal="Decide the exact hardware action (buzzer ON/OFF) and draft a clear homeowner alert.",
    backstory=(
        "You manage automated home defense responses. Based on the threat level, you decide "
        "whether to trigger the Raspberry Pi buzzer and write a concise alert message."
    ),
    llm=llm,
    verbose=True
)


def run_sentinel_crew(event_data: dict) -> dict:
    analysis_task = Task(
        description=(
            f"Analyze this incoming home security event:\n{event_data}\n\n"
            "Classify the threat level as LOW, MEDIUM, or HIGH, and explain why in 2-3 bullet points."
        ),
        expected_output="Threat level (LOW/MEDIUM/HIGH) with a brief technical justification.",
        agent=threat_analyst
    )

    response_task = Task(
        description=(
            "Based on the threat analysis, decide:\n"
            "1. BUZZER_ACTION: ON or OFF (turn ON only for HIGH threat)\n"
            "2. ALERT_MESSAGE: A short notification for the homeowner (max 2 sentences)."
        ),
        expected_output="Structured decision with BUZZER_ACTION and ALERT_MESSAGE.",
        agent=response_coordinator
    )

    crew = Crew(
        agents=[threat_analyst, response_coordinator],
        tasks=[analysis_task, response_task],
        process=Process.sequential,
        verbose=True
    )

    result_text = str(crew.kickoff())
    buzzer_on = "BUZZER_ACTION: ON" in result_text.upper()

    return {
        "buzzer_on": buzzer_on,
        "raw_decision": result_text
    }


if __name__ == "__main__":
    sample_event = {
        "timestamp": "2026-12-24 23:45:10",
        "pir_motion_detected": True,
        "magnetic_door_open": True,
        "cv_person_detected": True,
        "ml_threat_prediction": "HIGH_ANOMALY",
        "ml_confidence": 0.92
    }
    output = run_sentinel_crew(sample_event)
    print("\n--- Final Decision ---")
    print(output["raw_decision"])