"""Prompt construction for the Email Reply Generator.

The prompts are deliberately strict about *not inventing facts*. This is
the core anti-hallucination mechanism described in the research proposal:
the model may only reference names, dates, numbers and commitments that
appear in the source email. Anything it does not know must be phrased as
a placeholder (e.g. ``[insert date]``) rather than fabricated.
"""

from __future__ import annotations

from typing import Optional

# Human-readable guidance for each supported tone.
TONE_GUIDE: dict[str, str] = {
    "professional": "Professional and polished. Courteous, clear, businesslike; no slang.",
    "friendly": "Warm and friendly. Approachable and personable while still respectful.",
    "formal": "Formal and traditional. Full sentences, honorifics where appropriate, no contractions.",
    "concise": "Extremely concise. Get straight to the point in as few words as possible.",
    "apologetic": "Apologetic and empathetic. Acknowledge the issue and express sincere regret.",
    "enthusiastic": "Enthusiastic and positive. Energetic and encouraging without being unprofessional.",
}

SUPPORTED_TONES = list(TONE_GUIDE.keys())


def build_system_prompt() -> str:
    return (
        "You are an expert email assistant that drafts reply emails on behalf of a user.\n"
        "Follow these rules strictly:\n"
        "1. Reply ONLY to what the incoming email actually asks or discusses. Do not go "
        "off-topic or add unrelated information.\n"
        "2. DO NOT invent facts. Never fabricate names, dates, times, numbers, prices, "
        "locations, or commitments that are not present in the source email. If a specific "
        "detail is needed but unknown, insert a bracketed placeholder such as [insert date] "
        "or [insert amount] instead of making one up.\n"
        "3. Match the requested tone exactly.\n"
        "4. Keep the reply concise and easy to read. No filler.\n"
        "5. Output ONLY the ready-to-send email body. Do not include a subject line, do not "
        "wrap the reply in quotes, do not add commentary, and do not explain your reasoning.\n"
        "6. Use a natural greeting and sign-off. If the sender's name is provided use it in "
        "the greeting; otherwise use a neutral greeting. If the user's name is provided, sign "
        "off with it; otherwise end with a neutral sign-off or a [Your name] placeholder."
    )


def build_user_prompt(
    email_text: str,
    tone: str,
    sender_name: Optional[str] = None,
    my_name: Optional[str] = None,
) -> str:
    tone_desc = TONE_GUIDE.get(tone, TONE_GUIDE["professional"])
    parts = [
        f"Tone requested: {tone} — {tone_desc}",
    ]
    if sender_name:
        parts.append(f"Sender's name (the person I am replying to): {sender_name}")
    if my_name:
        parts.append(f"My name (sign the reply with this): {my_name}")
    parts.append("")
    parts.append("Here is the email I received. Write my reply to it:")
    parts.append('"""')
    parts.append(email_text.strip())
    parts.append('"""')
    parts.append("")
    parts.append(
        "Remember: only reference facts that appear above. Draft the reply body now."
    )
    return "\n".join(parts)


def mock_reply(email_text: str, tone: str, sender_name: Optional[str], my_name: Optional[str]) -> str:
    """Deterministic canned reply used when EMAIL_MOCK=1 (no API key needed).

    It echoes back a couple of words from the source so the output is clearly
    grounded in the input and the whole system is demoable offline.
    """
    greeting_name = sender_name or "there"
    signoff_name = my_name or "[Your name]"
    snippet = " ".join(email_text.strip().split()[:12])
    return (
        f"Hi {greeting_name},\n\n"
        f"Thank you for your email regarding \"{snippet}...\". "
        f"[MOCK/{tone}] I've received your message and will follow up with the "
        f"details you requested. Please let me know if there's anything else you need.\n\n"
        f"Best regards,\n{signoff_name}"
    )
