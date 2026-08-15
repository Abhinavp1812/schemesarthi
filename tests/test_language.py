"""Reply-language detection.

The model was asked in the prompt to mirror the user's language and did not do
it reliably - an English question came back in Devanagari, which is worse than
useless to a reader who cannot parse that script. Detection is deterministic
here so the prompt can state the answer instead of asking for a judgement.
"""

from __future__ import annotations

import pytest

from app.agent.prompts import detect_reply_language


class TestDetectReplyLanguage:
    @pytest.mark.parametrize("message", [
        "I am a 65 year old widow living in Bihar. Is there any pension for me?",
        "what can I get help with?",
        "scholarship for a girl student in Uttar Pradesh",
        "Are there any housing schemes for me?",
    ])
    def test_english(self, message):
        assert detect_reply_language(message) == "English"

    @pytest.mark.parametrize("message", [
        "meri beti 19 saal ki hai, UP mein rehti hai, college ke liye scholarship chahiye",
        "kisan hoon Maharashtra se, kheti ke liye koi madad milegi kya?",
        "mujhe pension chahiye, main 65 saal ka hoon",
    ])
    def test_hinglish(self, message):
        assert detect_reply_language(message).startswith("Hinglish")

    def test_hinglish_answer_never_asks_for_devanagari(self):
        detected = detect_reply_language("mujhe scholarship chahiye kya")
        assert "Devanagari" in detected  # names the script only to forbid it
        assert "never Devanagari" in detected

    @pytest.mark.parametrize("message", [
        "मुझे पेंशन चाहिए",
        "मेरी बेटी के लिए छात्रवृत्ति",
    ])
    def test_devanagari(self, message):
        assert detect_reply_language(message) == "Hindi, in Devanagari script"

    def test_devanagari_wins_over_latin_markers(self):
        # Mixed input: script is the stronger signal, because someone typing
        # Devanagari can certainly read it back.
        assert detect_reply_language("mujhe मदद chahiye hai") == "Hindi, in Devanagari script"

    def test_a_single_shared_token_is_not_hinglish(self):
        # "so" / "ho" style collisions must not flip an English sentence.
        assert detect_reply_language("Where do I go to apply?") == "English"

    def test_empty_message_defaults_to_english(self):
        assert detect_reply_language("") == "English"
