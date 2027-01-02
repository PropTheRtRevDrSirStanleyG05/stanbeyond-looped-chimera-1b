"""Code-safe translator tests: pure stdlib, no network, no argos."""
import unittest
from unittest import mock

from chimera1b.translator import (
    ArgosBackend, PassthroughBackend, Translator, TranslatorError,
    WebBackend, detect_language, restore, segment_text, shield,
)


class UpperBackend:
    """Fake backend that mangles prose (uppercases) but, like a real
    translator, leaves placeholder tokens alone."""
    name = "upper"

    def translate(self, text, source, target):
        return text.upper().replace("⟦CHIMERA_PROTECTED_",
                                    "⟦CHIMERA_PROTECTED_")


class DroppingBackend:
    name = "dropping"

    def translate(self, text, source, target):
        return "translated prose with placeholders dropped"


class ReorderingBackend:
    name = "reordering"

    def translate(self, text, source, target):
        return text.replace("⟦CHIMERA_PROTECTED_0⟧", "TMP") \
                   .replace("⟦CHIMERA_PROTECTED_1⟧",
                            "⟦CHIMERA_PROTECTED_0⟧") \
                   .replace("TMP", "⟦CHIMERA_PROTECTED_1⟧")


CODE_SAMPLE = (
    "Here is the fix for `parse_header(buf, 0x40)` in "
    "chimera1b/tokenizer.py (see https://example.com/docs/spec.html):\n"
    "```python\n"
    "def parse_header(buf):\n"
    "    magic = 0xDEADBEEF  # no traducir\n"
    "    return {\"ok\": True, \"path\": \"/home/user/data.json\"}\n"
    "```\n"
    "Check <calc>0x10 + 0x20 = 48</calc> and <verify>sum ok</verify> "
    "<cite>doc-1</cite> <fim_prefix>code<fim_suffix>tail\n"
    "mov eax, 0x2A\n"
    "push rbp\n"
    "ret\n"
    "Config: {\"lr\": 0.001, \"tags\": [\"a\", \"b\"]} done."
)


class TestShielding(unittest.TestCase):
    def assertShielded(self, text, expected_span):
        shielded, spans = shield(text)
        self.assertIn(expected_span, spans)
        self.assertNotIn(expected_span, shielded)
        self.assertEqual(restore(shielded, spans, text), text)

    def test_fenced_code(self):
        self.assertShielded("antes\n```python\nx = 'hola'  # 0xFF\n```\ndespués",
                            "```python\nx = 'hola'  # 0xFF\n```")

    def test_unclosed_fence(self):
        shielded, spans = shield("texto\n```\ncode without end 0x1")
        self.assertEqual(spans, ["```\ncode without end 0x1"])
        self.assertEqual(restore(shielded, spans), "texto\n```\ncode without end 0x1")

    def test_inline_code(self):
        self.assertShielded("usa `x = 0x10` aquí", "`x = 0x10`")

    def test_hex_literal(self):
        self.assertShielded("el valor 0xDEADBEEF importa", "0xDEADBEEF")

    def test_url(self):
        self.assertShielded("mira https://example.com/a?b=1. gracias",
                            "https://example.com/a?b=1")

    def test_file_paths(self):
        self.assertShielded("en chimera1b/translator.py está",
                            "chimera1b/translator.py")
        self.assertShielded("en /home/user/data.json está",
                            "/home/user/data.json")
        self.assertShielded(r"en C:\Users\stan\file.txt está",
                            r"C:\Users\stan\file.txt")

    def test_tool_tags_and_contents(self):
        self.assertShielded("resultado <calc>2+2=4</calc> bien",
                            "<calc>2+2=4</calc>")
        self.assertShielded("ver <verify>ok</verify> y <cite>doc</cite>",
                            "<verify>ok</verify>")
        self.assertShielded("a <fim_prefix>b <fim_middle>c <fim_suffix>d",
                            "<fim_prefix>")

    def test_assembly_lines(self):
        shielded, spans = shield("mov eax, 0x10\npush rbp\nret\n"
                                 "add the eggs, then stir well")
        self.assertEqual(spans, ["mov eax, 0x10", "push rbp", "ret"])
        self.assertIn("add the eggs", shielded)

    def test_json_block(self):
        self.assertShielded('datos {"clave": "valor", "n": [1, 2]} fin',
                            '{"clave": "valor", "n": [1, 2]}')

    def test_prose_braces_not_shielded(self):
        _shielded, spans = shield("hello {name}, [see the note] please")
        self.assertEqual(spans, [])

    def test_segmentation_lossless(self):
        segments = segment_text(CODE_SAMPLE)
        self.assertEqual("".join(s.text for s in segments), CODE_SAMPLE)
        self.assertTrue(any(s.kind == "protected" for s in segments))

    def test_placeholder_collision_salted(self):
        text = "literal ⟦CHIMERA_PROTECTED_0⟧ and `code` here"
        shielded, spans = shield(text)
        self.assertEqual(restore(shielded, spans, text), text)
        self.assertIn("⟦CHIMERA_PROTECTED_0⟧", shielded)


class TestRestoreVerification(unittest.TestCase):
    def test_dropped_placeholder_fails_safe_to_original(self):
        text = "hola `code()` mundo"
        shielded, spans = shield(text)
        self.assertEqual(restore("hola mundo", spans, original=text), text)

    def test_duplicated_placeholder_fails_safe(self):
        text = "hola `code()` mundo"
        shielded, spans = shield(text)
        tampered = shielded + " ⟦CHIMERA_PROTECTED_0⟧"
        self.assertEqual(restore(tampered, spans, original=text), text)

    def test_reordered_placeholders_fail_safe(self):
        text = "a `one()` b `two()` c"
        shielded, spans = shield(text)
        tampered = shielded.replace("⟦CHIMERA_PROTECTED_0⟧", "TMP") \
                           .replace("⟦CHIMERA_PROTECTED_1⟧",
                                    "⟦CHIMERA_PROTECTED_0⟧") \
                           .replace("TMP", "⟦CHIMERA_PROTECTED_1⟧")
        self.assertEqual(restore(tampered, spans, original=text), text)

    def test_mismatch_without_original_raises(self):
        _shielded, spans = shield("hola `code()`")
        with self.assertRaises(TranslatorError):
            restore("nothing here", spans)


class TestDetection(unittest.TestCase):
    def assertLang(self, text, lang):
        detected, confidence = detect_language(text)
        self.assertEqual(detected, lang, text)
        self.assertGreater(confidence, 0.3)

    def test_latin_languages(self):
        self.assertLang("The dog and the cat are in the house with us", "en")
        self.assertLang("El perro y el gato están en la casa con nosotros", "es")
        self.assertLang("Le chien et le chat sont dans la maison avec nous", "fr")
        self.assertLang("Der Hund und die Katze sind mit uns in dem Haus", "de")
        self.assertLang("O cão e o gato estão na casa com a gente", "pt")
        self.assertLang("Il cane e il gatto sono nella casa con noi", "it")
        self.assertLang("De hond en de kat zijn in het huis met ons", "nl")

    def test_script_languages(self):
        self.assertLang("Это русское тестовое предложение для проверки", "ru")
        self.assertLang("这是一个中文测试句子用于检测", "zh")
        self.assertLang("これはテストです。日本語の文章です。", "ja")
        self.assertLang("이것은 한국어 테스트 문장입니다", "ko")
        self.assertLang("هذا اختبار باللغة العربية للتحقق من الكشف", "ar")
        self.assertLang("यह हिंदी परीक्षण वाक्य है", "hi")

    def test_undetermined(self):
        self.assertEqual(detect_language("12345 !!!"), ("und", 0.0))
        self.assertEqual(detect_language(""), ("und", 0.0))


class TestTranslator(unittest.TestCase):
    def test_passthrough_identity(self):
        t = Translator(mode="passthrough")
        self.assertEqual(t.translate_in(CODE_SAMPLE), CODE_SAMPLE)
        self.assertEqual(t.translate_out(CODE_SAMPLE, "es"), CODE_SAMPLE)
        self.assertIsInstance(t.backend, PassthroughBackend)

    def test_off_mode_identity(self):
        t = Translator(mode="off")
        self.assertEqual(t.translate_in("El perro y el gato están aquí"),
                         "El perro y el gato están aquí")

    def test_english_bypass_never_calls_backend(self):
        backend = mock.Mock()
        t = Translator(mode="passthrough", backend=backend)
        text = "The dog and the cat are in the house with us today"
        self.assertEqual(t.translate_in(text), text)
        backend.translate.assert_not_called()

    def test_code_byte_identical_through_translation(self):
        t = Translator(mode="passthrough", backend=UpperBackend())
        out = t.translate_out(CODE_SAMPLE, "es")
        # Every protected span survives byte-identical...
        _shielded, spans = shield(CODE_SAMPLE)
        for span in spans:
            self.assertIn(span, out)
        # ...while prose really was transformed.
        self.assertIn("HERE IS THE FIX", out)
        self.assertNotIn("Here is the fix", out)

    def test_tampering_backend_fails_safe_to_original(self):
        for backend in (DroppingBackend(), ReorderingBackend()):
            t = Translator(mode="passthrough", backend=backend)
            self.assertEqual(t.translate_out(CODE_SAMPLE, "es"), CODE_SAMPLE)

    def test_translate_in_non_english(self):
        t = Translator(mode="passthrough", backend=UpperBackend())
        out = t.translate_in("El perro y el gato están en la casa `x=1`")
        self.assertIn("`x=1`", out)
        self.assertIn("EL PERRO", out)

    def test_web_mode_requires_explicit_endpoint(self):
        with self.assertRaises(TranslatorError):
            Translator(mode="web")
        with self.assertRaises(TranslatorError):
            WebBackend("")

    def test_web_backend_parses_libretranslate_response(self):
        import io, json as _json

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        backend = WebBackend("http://localhost:5000")
        with mock.patch("chimera1b.translator.urllib.request.urlopen",
                        return_value=Resp(_json.dumps(
                            {"translatedText": "hola"}).encode())) as call:
            self.assertEqual(backend.translate("hello", "en", "es"), "hola")
        self.assertIn(b'"q": "hello"', call.call_args[0][0].data)

    def test_argos_absent_clear_error(self):
        try:
            import argostranslate  # noqa: F401
            self.skipTest("argostranslate installed in this environment")
        except ImportError:
            pass
        with self.assertRaises(TranslatorError) as ctx:
            ArgosBackend()
        self.assertIn("pip install argostranslate", str(ctx.exception))

    def test_unknown_mode_rejected(self):
        with self.assertRaises(TranslatorError):
            Translator(mode="carrier-pigeon")


if __name__ == "__main__":
    unittest.main()
