import os
import unittest
from unittest.mock import patch

from models import configured_asr_language, configured_asr_snapshot, model_components
from multilingual import clean_asr_text, mixed_error_rate, tokenize_multilingual
from server import _sentences


class MultilingualTest(unittest.TestCase):
    def test_clean_asr_text_strips_sensevoice_tags_and_detects_language(self):
        text, lang = clean_asr_text("<|ja|><|NEUTRAL|><|Speech|><|withitn|>こんにちは、世界。")
        self.assertEqual(text, "こんにちは、世界。")
        self.assertEqual(lang, "ja")

        text, lang = clean_asr_text("<|en|><|HAPPY|><|Speech|><|withitn|>Hello, world!")
        self.assertEqual(text, "Hello, world!")
        self.assertEqual(lang, "en")

        text, lang = clean_asr_text("<|zh|><|NEUTRAL|><|Speech|><|withitn|>今天开会讨论 API。")
        self.assertEqual(text, "今天开会讨论 API。")
        self.assertEqual(lang, "zh")

        text, lang = clean_asr_text("<|nospeech|><|EMO_UNKNOWN|>")
        self.assertEqual(text, "")
        self.assertEqual(lang, "nospeech")

        text, lang = clean_asr_text("普通中文句子。")
        self.assertEqual(text, "普通中文句子。")
        self.assertIsNone(lang)

    def test_tokenize_multilingual_handles_zh_en_ja_code_switching(self):
        tokens = tokenize_multilingual("今天我们 review 一下 東京のAPI設計，don't forget v2。")
        self.assertEqual(
            tokens,
            ["今", "天", "我", "们", "review", "一", "下", "東", "京", "の", "api", "設", "計", "don't", "forget", "v2"],
        )

    def test_mixed_error_rate_scores_english_words_and_cjk_chars(self):
        # One English word substitution ("world" -> "word") out of 2 tokens = 0.5 MER.
        en = mixed_error_rate("Hello world!", "hello word")
        self.assertEqual(en["edits"], 1)
        self.assertEqual(en["reference_tokens"], 2)
        self.assertAlmostEqual(en["mer"], 0.5)

        # Japanese Hiragana + Kanji + Katakana exact match with SenseVoice tags stripped.
        ja = mixed_error_rate("会議のテストです。", "<|ja|><|NEUTRAL|><|Speech|>会議のテストです")
        self.assertEqual(ja["edits"], 0)
        self.assertEqual(ja["mer"], 0.0)

    def test_asr_profile_supports_sensevoice_small_and_language_selection(self):
        with patch.dict(os.environ, {"RECORDER_ASR_MODEL": "sensevoice-small", "RECORDER_ASR_LANGUAGE": "ja"}, clear=False):
            asr = configured_asr_snapshot()
            self.assertEqual(asr.identity, ("iic/SenseVoiceSmall", "master"))
            self.assertEqual(configured_asr_language(), "ja")
            comps = model_components()
            self.assertEqual(comps["model"], ("iic/SenseVoiceSmall", "master"))
            self.assertNotIn("punc_model", comps)

    def test_server_sentences_cleans_sensevoice_tags_and_preserves_language(self):
        result = [{
            "sentence_info": [
                {"start": 0, "end": 1800, "sentence": "<|ja|><|NEUTRAL|><|Speech|><|withitn|>おはようございます。", "spk": 0},
                {"start": 2000, "end": 3900, "sentence": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Good morning everyone.", "spk": 1},
            ]
        }]
        parsed = _sentences(result, 4000, None)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0]["text"], "おはようございます。")
        self.assertEqual(parsed[0][0]["language"], "ja")
        self.assertEqual(parsed[1][0]["text"], "Good morning everyone.")
        self.assertEqual(parsed[1][0]["language"], "en")


if __name__ == "__main__":
    unittest.main()
