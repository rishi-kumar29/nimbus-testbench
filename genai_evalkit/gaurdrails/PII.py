from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Pattern
import re
import phonenumbers
import regex

# ===================== ENTITY RESULT =====================
@dataclass
class EntityResult:
    entity_type: str
    start: int
    end: int
    score: float
    text: str
    recognizer: str


# ===================== BASE RECOGNIZERS =====================
class Recognizer:
    def __init__(self, name: str):
        self.name = name

    def analyze(self, text: str, entities: List[str] = None, language: str = "en") -> List[EntityResult]:
        return []


class PatternRecognizer(Recognizer):
    def __init__(self, name: str, patterns: List[Tuple[Pattern, float, str]]):
        super().__init__(name)
        self.patterns = patterns

    def analyze(self, text: str, entities: List[str] = None, language: str = "en"):
        results = []
        for pat, conf, ent in self.patterns:
            for m in pat.finditer(text):
                results.append(EntityResult(ent, m.start(), m.end(), conf, text[m.start():m.end()], self.name))
        return results


class RegexRecognizer(PatternRecognizer):
    pass


# ===================== REGEX-BASED RECOGNIZERS =====================
class AadhaarRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b\d{4}\s\d{4}\s\d{4}\b')
        super().__init__("AadhaarRecognizer", [(p, 0.92, "AADHAAR")])


class PassportRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[A-PR-WYa-pr-wy][1-9]\d\s?\d{4}[1-9]\b')
        super().__init__("PassportRecognizer", [(p, 0.92, "PASSPORT")])


class DLRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[A-Z]{2}\d{2}\s?\d{11}\b')
        super().__init__("DLRecognizer", [(p, 0.9, "DRIVING_LICENSE")])


class IBANRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b', re.IGNORECASE)
        super().__init__("IBANRecognizer", [(p, 0.9, "IBAN")])


class SwiftCodeRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}([A-Z0-9]{3})?\b', regex.IGNORECASE)
        super().__init__("SwiftCodeRecognizer", [(p, 0.8, "SWIFT_CODE")])


class USRoutingNumberRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'(?<!\d)\d{9}(?!\d)')
        super().__init__("USRoutingNumberRecognizer", [(p, 0.5, "US_ROUTING_NUMBER")])


class USBankAccountRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'(?<!\d)\d{6,17}(?!\d)')
        super().__init__("USBankAccountRecognizer", [(p, 0.3, "US_BANK_NUMBER")])


class BTCAddressRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b', re.IGNORECASE)
        super().__init__("BTCRecognizer", [(p, 0.9, "BTC_ADDRESS")])


class ETHAddressRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b0x[a-fA-F0-9]{40}\b')
        super().__init__("ETHRecognizer", [(p, 0.9, "ETH_ADDRESS")])


class USZipRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b\d{5}(?:-\d{4})?\b')
        super().__init__("US_ZIP", [(p, 0.85, "ZIP_CODE")])


class GeoCoordinatesRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b-?\d{1,2}\.\d{1,8},\s?-?\d{1,3}\.\d{1,8}\b')
        super().__init__("GeoCoordinatesRecognizer", [(p, 0.85, "GEO_COORDINATES")])


class EmailRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'(?i)([a-z0-9_.+-]+@[a-z0-9-]+\.[a-z0-9-.]+)')
        super().__init__("EmailRecognizer", [(p, 0.95, "EMAIL_ADDRESS")])


class UrlRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'(?i)\b((?:https?://|www\.)[^\s<>"\'()]+)')
        super().__init__("UrlRecognizer", [(p, 0.9, "URL")])


class IpRecognizer(RegexRecognizer):
    def __init__(self):
        ipv4 = r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)(?:\.(?!$)|$)){4}\b'
        p = regex.compile(ipv4)
        super().__init__("IpRecognizer", [(p, 0.9, "IP_ADDRESS")])


class IpV6Recognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b(?:[A-F0-9]{1,4}:){7}[A-F0-9]{1,4}\b', regex.IGNORECASE)
        super().__init__("IpV6Recognizer", [(p, 0.9, "IPV6_ADDRESS")])


class MedicalLicenseRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b[MD]{1}\d{6,7}\b', regex.IGNORECASE)
        super().__init__("MedicalLicenseRecognizer", [(p, 0.85, "MEDICAL_LICENSE")])


class ITINRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b9\d{2}[- ]?(7[0-9]|8[0-8])[- ]?\d{4}\b')
        super().__init__("ITINRecognizer", [(p, 0.9, "US_ITIN")])


class NRPRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(
            r'\b(Christian|Muslim|Jewish|Hindu|Buddhist|Democrat|Republican|Socialist|Communist|Conservative|Liberal)\b',
            regex.IGNORECASE
        )
        super().__init__("NRPRecognizer", [(p, 0.75, "NRP")])


class SsnRecognizer(RegexRecognizer):
    def __init__(self):
        p = regex.compile(r'\b\d{3}[- ]?\d{2}[- ]?\d{4}\b')
        super().__init__("SsnRecognizer", [(p, 0.85, "SSN")])


class DateRecognizer(RegexRecognizer):
    def __init__(self):
        pats = [
            regex.compile(r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b'),
            regex.compile(r'\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2})\b'),
            regex.compile(r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s*\d{0,4}\b', regex.IGNORECASE)
        ]
        super().__init__("DateRecognizer", [(p, 0.7, "DATE") for p in pats])


# ===================== CUSTOM RECOGNIZERS =====================
class CreditCardRecognizer(Recognizer):
    def __init__(self):
        super().__init__("CreditCardRecognizer")
        self.pattern = regex.compile(r'\b(?:\d[ -]*?){13,19}\b')

    def _luhn(self, digits: str) -> bool:
        s, alt = 0, False
        for d in digits[::-1]:
            n = ord(d) - 48
            if alt:
                n = n * 2 - 9 if n * 2 > 9 else n * 2
            s += n
            alt = not alt
        return s % 10 == 0

    def analyze(self, text: str, entities: List[str] = None, language: str = "en"):
        results = []
        for m in self.pattern.finditer(text):
            grp = regex.sub(r'[^0-9]', '', m.group())
            if 13 <= len(grp) <= 19 and self._luhn(grp):
                results.append(EntityResult("CREDIT_CARD", m.start(), m.end(), 0.95, m.group(), self.name))
        return results


class PhoneRecognizer(Recognizer):
    def __init__(self, default_region: str = "US"):
        super().__init__("PhoneRecognizer")
        self.default_region = default_region

    def analyze(self, text: str, entities: List[str] = None, language: str = "en"):
        results = []
        try:
            for match in phonenumbers.PhoneNumberMatcher(text, self.default_region):
                results.append(EntityResult("PHONE_NUMBER", match.start, match.end, 0.9, text[match.start:match.end], self.name))
        except Exception:
            pass
        return results


class SpacyRecognizer(Recognizer):
    def __init__(self, model="en_core_web_sm", entities_map: Optional[Dict[str, str]] = None):
        super().__init__("SpacyRecognizer")
        import spacy
        try:
            self.nlp = spacy.load(model)
        except OSError:
            from spacy.cli import download
            download(model)
            self.nlp = spacy.load(model)
        self.entities_map = entities_map or {
            "PERSON": "PERSON",
            "GPE": "LOCATION",
            "LOC": "LOCATION",
            "ORG": "ORGANIZATION",
            "NORP": "ORGANIZATION",
            "DATE": "DATE"
        }

    def analyze(self, text: str, entities: List[str] = None, language: str = "en"):
        doc = self.nlp(text)
        results = []
        for ent in doc.ents:
            mapped = self.entities_map.get(ent.label_, ent.label_)
            results.append(EntityResult(mapped, ent.start_char, ent.end_char, 0.85, ent.text, self.name))
        return results


class CustomRegexRecognizer(Recognizer):
    def __init__(self, name: str, pattern: str, entity_name: str, score: float = 0.8, flags=0):
        super().__init__(name)
        self.pattern = regex.compile(pattern, flags)
        self.entity_name = entity_name
        self.score = score

    def analyze(self, text: str, entities: List[str] = None, language: str = "en"):
        results = []
        for m in self.pattern.finditer(text):
            results.append(EntityResult(self.entity_name, m.start(), m.end(), self.score, m.group(), self.name))
        return results


# ===================== ANALYZER ENGINE =====================
class AnalyzerEngine:
    def __init__(self, default_phone_region: str = "US"):
        self.registry: Dict[str, Recognizer] = {}
        self.default_phone_region = default_phone_region
        self._register_default_recognizers()

    def _register_default_recognizers(self):
        self.register_recognizer(EmailRecognizer())
        self.register_recognizer(UrlRecognizer())
        self.register_recognizer(IpRecognizer())
        self.register_recognizer(IpV6Recognizer())
        self.register_recognizer(PhoneRecognizer(default_region=self.default_phone_region))
        self.register_recognizer(CreditCardRecognizer())
        self.register_recognizer(SsnRecognizer())
        self.register_recognizer(DateRecognizer())
        self.register_recognizer(AadhaarRecognizer())
        self.register_recognizer(PassportRecognizer())
        self.register_recognizer(DLRecognizer())
        self.register_recognizer(IBANRecognizer())
        self.register_recognizer(SwiftCodeRecognizer())
        self.register_recognizer(USRoutingNumberRecognizer())
        self.register_recognizer(USBankAccountRecognizer())
        self.register_recognizer(BTCAddressRecognizer())
        self.register_recognizer(ETHAddressRecognizer())
        self.register_recognizer(USZipRecognizer())
        self.register_recognizer(GeoCoordinatesRecognizer())
        self.register_recognizer(MedicalLicenseRecognizer())
        self.register_recognizer(ITINRecognizer())
        self.register_recognizer(NRPRecognizer())
        try:
            self.register_recognizer(SpacyRecognizer())
        except Exception:
            pass

    def register_recognizer(self, rec: Recognizer):
        self.registry[rec.name] = rec

    def analyze(self, text: str, entities: List[str] = None, language: str = "en") -> List[EntityResult]:
        results: List[EntityResult] = []
        for rec in self.registry.values():
            try:
                results.extend(rec.analyze(text, entities=entities or [], language=language))
            except Exception:
                continue
        return self._merge_overlapping(results)

    def _merge_overlapping(self, results: List[EntityResult]) -> List[EntityResult]:
        if not results:
            return []
        results.sort(key=lambda r: (r.start, -r.end, -r.score))
        merged = []
        for r in results:
            if not merged or r.start >= merged[-1].end:
                merged.append(r)
            elif r.score > merged[-1].score:
                merged[-1] = r
        return merged


# ===================== ANONYMIZER =====================
def anonymize(text: str, results: List[EntityResult], replace_with: Optional[Dict[str, str]] = None) -> str:
    replace_with = replace_with or {}
    output, last = [], 0
    for r in sorted(results, key=lambda x: x.start):
        output.append(text[last:r.start])
        output.append(replace_with.get(r.entity_type, f"<{r.entity_type}>"))
        last = r.end
    output.append(text[last:])
    return "".join(output)
