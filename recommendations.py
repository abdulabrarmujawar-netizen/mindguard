"""Risk-based counseling suggestions and Tele-MANAS 14416 helpline details."""

from __future__ import annotations

from typing import Any

HELPLINE_INFO = {
    "name": "Tele-MANAS",
    "subtitle": "Government of India 24×7 National Tele-Mental Health Helpline",
    "short_number": "14416",
    "toll_free": "1-800-891-4416",
    "availability": "24 hours a day, 7 days a week · Free & Confidential · Multiple Indian languages",
    "disclaimer": (
        "MindGuard is an educational machine learning screening tool, NOT a medical diagnosis. "
        "It cannot replace a qualified mental health professional, counselor, or doctor."
    ),
}

COUNSELING_GUIDE: dict[str, dict[str, Any]] = {
    "Low": {
        "level": "Low",
        "title": "Keep Building Healthy Habits",
        "summary": (
            "Indicators look relatively balanced right now. Continue nurturing the daily habits "
            "that protect teen mental well-being, and check in with yourself regularly."
        ),
        "urgency_note": "Routine self-care & periodic check-ins recommended.",
        "actions": [
            {
                "heading": "Protect your sleep rhythm",
                "detail": "Aim for 8–9 hours of consistent sleep on school nights and keep phones away 30–60 minutes before bed.",
            },
            {
                "heading": "Stay active and nourished",
                "detail": "Regular physical activity (walking, sports, yoga, cycling) and balanced regular meals stabilize mood and energy.",
            },
            {
                "heading": "Nurture safe connections",
                "detail": "Spend offline time with trusted friends, family, or mentors so you have strong support before stressful exams.",
            },
            {
                "heading": "Manage screen balance",
                "detail": "Take short breaks during study/screen time and notice which apps drain or improve your mood.",
            },
        ],
        "helpline_cta": "Even when things feel okay, Tele-MANAS (14416) is available if you ever want to talk confidentially.",
    },
    "Medium": {
        "level": "Medium",
        "title": "Proactive Support & Stress Check-In",
        "summary": (
            "Some lifestyle or emotional stress indicators may be elevated. Taking small, steady steps now "
            "and talking with someone you trust can prevent stress from building up."
        ),
        "urgency_note": "Talk to a trusted adult, school counselor, or helpline if stress persists for more than 2 weeks.",
        "actions": [
            {
                "heading": "Speak with someone you trust",
                "detail": "Share how you have been feeling with a parent, guardian, teacher, older sibling, or school counselor.",
            },
            {
                "heading": "Reset sleep and screen habits",
                "detail": "Create a calming wind-down routine, dim screens after evening, and avoid skipping meals or sleeping hungry.",
            },
            {
                "heading": "Break stress into smaller steps",
                "detail": "Try 4-7-8 breathing, journaling for 5 minutes, and breaking school or personal pressure into one small task at a time.",
            },
            {
                "heading": "Add gentle daily movement",
                "detail": "Even 20–30 minutes of walking, stretching, or outdoor play helps lower stress hormones.",
            },
        ],
        "helpline_cta": "For free, confidential guidance from trained counselors in India, call Tele-MANAS at 14416 (or 1-800-891-4416).",
    },
    "High": {
        "level": "High",
        "title": "Immediate Caring Support Recommended",
        "summary": (
            "Several strong stress or lifestyle risk indicators were flagged. You do not have to carry this alone — "
            "reaching out to a trusted adult and a qualified mental health counselor is an important, positive step."
        ),
        "urgency_note": "Please connect with a counselor, doctor, or Tele-MANAS (14416) promptly. If there is immediate danger, contact emergency services (112) or a trusted adult right away.",
        "actions": [
            {
                "heading": "Call Tele-MANAS (14416) — Free & 24×7",
                "detail": "Trained mental health counselors listen without judgment in multiple Indian languages. Dial 14416 or 1-800-891-4416.",
            },
            {
                "heading": "Reach out to a safe adult today",
                "detail": "Talk to a parent, guardian, relative, teacher, hostel warden, or school counselor so someone is with you.",
            },
            {
                "heading": "Schedule a professional consultation",
                "detail": "A clinical psychologist, pediatrician, or psychiatrist can provide proper assessment and personalized care (this tool is only a screening aid).",
            },
            {
                "heading": "Prioritize basic safety & rest tonight",
                "detail": "Focus on eating a nourishing meal, hydrating, stepping away from distressing online content, and staying around supportive people.",
            },
        ],
        "helpline_cta": "You matter. Help is free, confidential, and available right now at Tele-MANAS: 14416 / 1-800-891-4416.",
    },
}

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def highest_flagged_level(predictions: list[dict[str, Any]]) -> str:
    """Return the highest individual risk label flagged by any model (no averaging/combining).

    Used ONLY to select the most cautious counseling guidance to display first.
    """
    if not predictions:
        return "Low"
    return max(
        (p["predicted_label"] for p in predictions),
        key=lambda label: RISK_ORDER.get(label, 0),
    )
