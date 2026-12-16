"""A short "are you sure?" text that a client can show before its user posts something."""

# DECISION: one gentle sentence per language; the Urdu wording awaits the team's review.
_WARNING = {
    "en": "This may hurt someone. Are you sure you want to post it?",
    "ur": "یہ بات کسی کو تکلیف دے سکتی ہے۔ کیا آپ واقعی اسے پوسٹ کرنا چاہتے ہیں؟",
    "ur-Latn": "Yeh baat kisi ko takleef de sakti hai. Kya aap waqai isay post karna chahte hain?",
}


def warning_for(action: str, language: str) -> str | None:
    if action == "allow":
        return None
    return _WARNING.get(language, _WARNING["en"])
