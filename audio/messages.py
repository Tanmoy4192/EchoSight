"""Multilingual alert templates and translations for EchoSight."""

from typing import Dict, List


SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en-IN": "English",
    "hi-IN": "हिन्दी (Hindi)",
    "bn-IN": "বাংলা (Bengali)",
    "ta-IN": "தமிழ் (Tamil)",
}

OBJECT_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en-IN": {},
    "hi-IN": {
        "person": "व्यक्ति",
        "car": "कार",
        "bus": "बस",
        "truck": "ट्रक",
        "motorcycle": "मोटरसाइकिल",
        "bicycle": "साइकिल",
        "auto_rickshaw": "ऑटो रिक्शा",
        "chair": "कुर्सी",
        "table": "मेज़",
        "dining table": "मेज़",
        "bottle": "बोतल",
        "dog": "कुत्ता",
        "cow": "गाय",
        "stairs": "सीढ़ियाँ",
        "pothole": "गड्ढा",
        "speed_breaker": "स्पीड ब्रेकर",
        "open_drain": "खुला नाला",
        "pole": "खंभा",
        "barricade": "अवरोध",
        "door": "दरवाज़ा",
        "bag": "बैग",
        "backpack": "बैग",
    },
    "bn-IN": {
        "person": "মানুষ",
        "car": "গাড়ি",
        "bus": "বাস",
        "truck": "ট্রাক",
        "motorcycle": "মোটরসাইকেল",
        "bicycle": "সাইকেল",
        "auto_rickshaw": "অটো রিকশা",
        "chair": "চেয়ার",
        "table": "টেবিল",
        "dining table": "টেবিল",
        "bottle": "বোতল",
        "dog": "কুকুর",
        "cow": "গরু",
        "stairs": "সিঁড়ি",
        "pothole": "গর্ত",
        "speed_breaker": "স্পিড ব্রেকার",
        "open_drain": "খোলা ড্রেন",
        "pole": "খুঁটি",
        "barricade": "ব্যারিকেড",
        "door": "দরজা",
        "bag": "ব্যাগ",
        "backpack": "ব্যাগ",
    },
    "ta-IN": {
        "person": "நபர்",
        "car": "கார்",
        "bus": "பேருந்து",
        "truck": "லாரி",
        "motorcycle": "மோட்டார் சைக்கிள்",
        "bicycle": "சைக்கிள்",
        "auto_rickshaw": "ஆட்டோ",
        "chair": "நாற்காலி",
        "table": "மேசை",
        "dining table": "மேசை",
        "bottle": "பாட்டில்",
        "dog": "நாய்",
        "cow": "மாடு",
        "stairs": "படிக்கட்டு",
        "pothole": "குழி",
        "speed_breaker": "வேகத்தடை",
        "open_drain": "திறந்த வடிகால்",
        "pole": "கம்பம்",
        "barricade": "தடுப்பு",
        "door": "கதவு",
        "bag": "பை",
        "backpack": "பை",
    },
}

DIRECTION_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en-IN": {"left": "on your left", "ahead": "ahead", "right": "on your right"},
    "hi-IN": {"left": "बाईं ओर", "ahead": "आगे", "right": "दाईं ओर"},
    "bn-IN": {"left": "বাঁদিকে", "ahead": "সামনে", "right": "ডানদিকে"},
    "ta-IN": {"left": "இடது பக்கம்", "ahead": "முன்னால்", "right": "வலது பக்கம்"},
}

DISTANCE_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en-IN": {"very close": "very close", "near": "near", "close": "near", "far": "far"},
    "hi-IN": {"very close": "बहुत पास", "near": "पास", "close": "पास", "far": "दूर"},
    "bn-IN": {"very close": "খুব কাছে", "near": "কাছে", "close": "কাছে", "far": "দূরে"},
    "ta-IN": {"very close": "மிக அருகில்", "near": "அருகில்", "close": "அருகில்", "far": "தொலைவில்"},
}

NAVIGATION_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en-IN": {
        "move_left": "Move slightly left",
        "move_right": "Move slightly right",
        "stop": "Stop now",
    },
    "hi-IN": {
        "move_left": "थोड़ा बाईं ओर चलें",
        "move_right": "थोड़ा दाईं ओर चलें",
        "stop": "अभी रुकें",
    },
    "bn-IN": {
        "move_left": "একটু বাঁদিকে সরুন",
        "move_right": "একটু ডানদিকে সরুন",
        "stop": "এখনই থামুন",
    },
    "ta-IN": {
        "move_left": "சற்று இடது பக்கம் நகரவும்",
        "move_right": "சற்று வலது பக்கம் நகரவும்",
        "stop": "இப்போது நிறுத்தவும்",
    },
}

SYSTEM_PHRASES: Dict[str, Dict[str, str]] = {
    "en-IN": {
        "warning_prefix": "Warning.",
        "no_text": "No text detected.",
        "no_obstacles": "Path looks clear.",
        "not_visible": "{label} not visible right now.",
        "found_prefix": "Found",
        "camera_dark": "Camera looks covered or too dark.",
    },
    "hi-IN": {
        "warning_prefix": "चेतावनी।",
        "no_text": "कोई टेक्स्ट नहीं मिला।",
        "no_obstacles": "आगे रास्ता साफ है।",
        "not_visible": "{label} अभी दिखाई नहीं दे रहा है।",
        "found_prefix": "मिला",
        "camera_dark": "कैमरा ढका हुआ या बहुत अंधेरा लग रहा है।",
    },
    "bn-IN": {
        "warning_prefix": "সতর্কতা।",
        "no_text": "কোনো লেখা পাওয়া যায়নি।",
        "no_obstacles": "সামনে পথ পরিষ্কার।",
        "not_visible": "{label} এখন দেখা যাচ্ছে না।",
        "found_prefix": "পাওয়া গেছে",
        "camera_dark": "ক্যামেরা ঢাকা বা খুব অন্ধকার মনে হচ্ছে।",
    },
    "ta-IN": {
        "warning_prefix": "எச்சரிக்கை.",
        "no_text": "எழுத்து எதுவும் தெரியவில்லை.",
        "no_obstacles": "முன்னால் பாதை தெளிவாக உள்ளது.",
        "not_visible": "{label} இப்போது தெரியவில்லை.",
        "found_prefix": "கண்டுபிடிக்கப்பட்டது",
        "camera_dark": "கேமரா மூடப்பட்டிருக்கலாம் அல்லது மிகவும் இருட்டாக உள்ளது.",
    },
}


def normalize_language(language: str) -> str:
    """Return a supported language code, defaulting to en-IN."""
    if language in SUPPORTED_LANGUAGES:
        return language
    return "en-IN"


def translate_label(label: str, language: str) -> str:
    lang = normalize_language(language)
    clean = str(label).lower()
    return OBJECT_TRANSLATIONS.get(lang, {}).get(clean, clean.replace("_", " "))


def format_alert(label: str, direction: str, distance: str, language: str = "en-IN", emergency: bool = False) -> str:
    """Format '{object}, {direction}, {distance}' in the requested language."""
    lang = normalize_language(language)
    obj_text = translate_label(label, lang)
    dir_text = DIRECTION_TRANSLATIONS[lang].get(direction, direction)
    dist_text = DISTANCE_TRANSLATIONS[lang].get(distance, distance)
    core = f"{obj_text}, {dir_text}, {dist_text}"
    if emergency or (distance == "very close" and direction == "ahead"):
        prefix = SYSTEM_PHRASES[lang]["warning_prefix"]
        return f"{prefix} {core}"
    return core


def format_navigation(action: str, language: str = "en-IN") -> str:
    lang = normalize_language(language)
    return NAVIGATION_TRANSLATIONS[lang].get(action, action.replace("_", " "))


def format_find_object(label: str, direction: str = "", distance: str = "", found: bool = True, language: str = "en-IN") -> str:
    lang = normalize_language(language)
    obj_text = translate_label(label, lang)
    if not found:
        return SYSTEM_PHRASES[lang]["not_visible"].format(label=obj_text)
    dir_text = DIRECTION_TRANSLATIONS[lang].get(direction, direction)
    dist_text = DISTANCE_TRANSLATIONS[lang].get(distance, distance)
    prefix = SYSTEM_PHRASES[lang]["found_prefix"]
    return f"{prefix} {obj_text}, {dir_text}, {dist_text}"


def format_no_text(language: str = "en-IN") -> str:
    lang = normalize_language(language)
    return SYSTEM_PHRASES[lang]["no_text"]


def format_no_obstacles(language: str = "en-IN") -> str:
    lang = normalize_language(language)
    return SYSTEM_PHRASES[lang]["no_obstacles"]


def format_camera_dark(language: str = "en-IN") -> str:
    lang = normalize_language(language)
    return SYSTEM_PHRASES[lang]["camera_dark"]


def get_common_phrases(language: str = "en-IN") -> List[str]:
    """Return high-frequency templated phrases for cache pre-warming."""
    lang = normalize_language(language)
    common_objects = ["person", "chair", "car", "motorcycle", "stairs", "pothole", "pole", "cow"]
    directions = ["left", "ahead", "right"]
    distances = ["very close", "near"]

    phrases: List[str] = []
    for obj in common_objects:
        for direction in directions:
            for dist in distances:
                phrases.append(
                    format_alert(
                        obj,
                        direction,
                        dist,
                        language=lang,
                        emergency=(dist == "very close" and direction == "ahead"),
                    )
                )
    for action in ("move_left", "move_right", "stop"):
        phrases.append(format_navigation(action, language=lang))
    phrases.append(format_no_text(lang))
    phrases.append(format_no_obstacles(lang))
    return list(dict.fromkeys(phrases))
