"""
Sentiment lexicons for the compositional engine in sentiment.py.

Valence scale follows VADER: about -4 (extremely negative) to +4.
Coverage: English (incl. review vocabulary and internet slang), romanised
Hindi (Hinglish), Devanagari Hindi, small Spanish/French/German/Portuguese/
Italian lists, emoji and emoticons.  Multi-word phrases are matched before
single words (longest match first).
"""

ENGLISH = {
    # ---- positive -------------------------------------------------------
    "good": 1.9, "like": 1.6, "likes": 1.5, "liked": 1.7, "great": 3.1, "excellent": 3.2, "amazing": 2.8, "awesome": 3.1, "fantastic": 2.9,
    "wonderful": 2.7, "love": 3.2, "loved": 2.9, "loves": 2.8, "loving": 2.6, "lovely": 2.8,
    "nice": 1.8, "happy": 2.7, "glad": 2.0, "pleased": 1.9, "satisfied": 1.8, "enjoy": 2.2,
    "enjoyed": 2.3, "enjoying": 2.2, "enjoyable": 2.1, "helpful": 1.8, "useful": 1.9, "perfect": 2.7,
    "perfectly": 2.4, "best": 3.2, "better": 1.9, "beautiful": 2.9, "brilliant": 2.8, "superb": 3.1,
    "outstanding": 3.2, "impressive": 2.3, "impressed": 2.4, "delicious": 2.7, "tasty": 2.0,
    "yummy": 2.2, "smooth": 1.4, "reliable": 1.8, "recommend": 1.8, "recommended": 1.8,
    "cool": 1.3, "fun": 2.3, "funny": 1.9, "exciting": 2.2, "excited": 2.2, "thrilled": 2.8,
    "delighted": 2.9, "grateful": 2.3, "thankful": 2.1, "thanks": 1.5, "thank": 1.5,
    "appreciate": 2.0, "appreciated": 2.0, "kind": 1.8, "friendly": 2.0, "polite": 1.4,
    "comfortable": 1.7, "easy": 1.5, "clean": 1.4, "fresh": 1.3, "affordable": 1.4,
    "favourite": 2.0, "favorite": 2.0, "incredible": 2.6, "phenomenal": 3.0, "stellar": 2.8,
    "flawless": 2.8, "solid": 1.4, "decent": 1.0, "fine": 0.7, "okay": 0.4, "ok": 0.4,
    "alright": 0.6, "pleasant": 2.0, "success": 2.3, "successful": 2.4, "win": 2.2, "won": 2.0,
    "proud": 2.1, "wow": 2.0, "yay": 2.4, "hooray": 2.4, "haha": 1.3, "hahaha": 1.5, "lol": 1.2,
    "lmao": 1.4, "cute": 2.0, "gorgeous": 3.0, "stunning": 2.8, "epic": 2.3, "masterpiece": 3.0,
    "blessed": 2.4, "calm": 1.3, "peaceful": 2.0, "relaxed": 1.7, "relieved": 1.8, "hope": 1.2,
    "hopeful": 1.6, "positive": 2.0, "works": 0.8, "worked": 0.8, "fast": 1.0, "quick": 1.0,
    "efficient": 1.8, "intuitive": 1.8, "elegant": 2.1, "fabulous": 3.0, "terrific": 2.9,
    "marvelous": 2.9, "marvellous": 2.9, "splendid": 2.6, "excellently": 2.8, "joy": 2.8,
    "joyful": 2.8, "cheerful": 2.4, "love-it": 3.0, "worthwhile": 1.7, "valuable": 1.9,
    "generous": 2.1, "fair": 1.0, "safe": 1.2, "secure": 1.2, "improved": 1.6, "improvement": 1.4,
    "upgrade": 0.8, "passed": 1.6, "worth": 1.2, "premium": 1.6, "sharp": 1.0, "crisp": 1.4, "sturdy": 1.6, "durable": 1.8, "spacious": 1.4, "cozy": 1.8, "cosy": 1.8, "responsive": 1.4, "disappoint": -2.0, "disappoints": -2.0, "unresponsive": -1.8, "dead": -1.4, "died": -1.4, "cramped": -1.4, "uncomfortable": -1.8, "soggy": -1.6, "burnt": -1.6, "undercooked": -1.8, "rotten": -2.6, "expired": -1.4, "missed": -1.0, "wrong-item": -2.0, "congrats": 2.4, "congratulations": 2.6, "welcome": 1.2, "smart": 1.6,
    "satisfying": 2.0, "refreshing": 2.0, "addictive": 1.0, "charming": 2.2, "adorable": 2.5,
    # slang
    "lit": 2.2, "fire": 2.0, "goat": 2.0, "banger": 2.5, "slaps": 2.2, "bussin": 2.5, "dope": 2.0,
    "legit": 1.5, "vibe": 1.0, "vibes": 1.0, "litty": 2.0, "fab": 2.4, "gr8": 2.8, "awsm": 2.8,
    "superrr": 2.6, "noice": 1.8, "wholesome": 2.2, "underrated": 1.4, "pog": 2.0, "poggers": 2.2,
    "sorted": 1.2, "chill": 1.0,
    # ---- negative -------------------------------------------------------
    "bad": -2.5, "terrible": -3.4, "awful": -3.1, "horrible": -3.2, "worst": -3.4, "worse": -2.2,
    "poor": -2.1, "poorly": -2.0, "hate": -2.7, "hated": -3.0, "hates": -2.7, "dislike": -1.8,
    "disliked": -1.9, "disappointing": -2.3, "disappointed": -2.2, "disappointment": -2.3,
    "sad": -2.1, "unhappy": -2.2, "angry": -2.4, "annoyed": -2.0, "annoying": -2.1,
    "frustrated": -2.2, "frustrating": -2.2, "upset": -2.0, "useless": -2.6, "boring": -1.9,
    "bored": -1.6, "broken": -1.9, "slow": -1.2, "late": -1.0, "delayed": -1.2, "crash": -1.8,
    "crashed": -1.8, "crashes": -1.8, "crashing": -1.8, "buggy": -1.9, "bug": -1.0, "bugs": -1.2,
    "fail": -2.0, "failed": -2.2, "failure": -2.4, "fails": -2.0, "failing": -2.0,
    "problem": -1.5, "problems": -1.6, "issue": -1.2, "issues": -1.3, "error": -1.3,
    "errors": -1.4, "waste": -2.0, "wasted": -2.2, "rude": -2.4, "dirty": -2.0, "expensive": -1.2,
    "overpriced": -2.0, "scam": -3.0, "fraud": -3.0, "fake": -2.1, "regret": -2.2, "sucks": -2.5,
    "suck": -2.4, "sucked": -2.4, "trash": -2.5, "garbage": -2.6, "junk": -2.3, "crap": -2.6,
    "crappy": -2.6, "meh": -1.0, "mid": -1.2, "cringe": -1.8, "lame": -1.8, "ugh": -1.5,
    "ew": -1.6, "eww": -1.8, "yuck": -2.0, "gross": -2.1, "nasty": -2.5, "pathetic": -2.8,
    "disgusting": -3.0, "hopeless": -2.4, "worthless": -2.8, "mediocre": -1.3, "unreliable": -2.0,
    "unusable": -2.6, "confusing": -1.5, "confused": -1.3, "complicated": -1.0, "difficult": -1.0,
    "painful": -2.0, "pain": -1.8, "tired": -1.0, "exhausted": -1.5, "stressed": -1.9,
    "stress": -1.7, "stressful": -1.9, "worried": -1.6, "worry": -1.5, "scared": -1.9,
    "afraid": -1.8, "fear": -2.0, "sorry": -0.6, "unfortunately": -1.3, "sadly": -1.5,
    "cancelled": -1.0, "canceled": -1.0, "damaged": -1.9, "defective": -2.3, "leaking": -1.6,
    "overheating": -1.8, "overheats": -1.8, "laggy": -1.8, "lag": -1.4, "lags": -1.4,
    "noisy": -1.2, "stale": -1.5, "unprofessional": -2.1, "incompetent": -2.5,
    "ridiculous": -2.0, "absurd": -1.8, "nightmare": -2.8, "disaster": -2.9, "mess": -1.8,
    "messy": -1.5, "irritating": -2.0, "irritated": -2.0, "hurt": -2.0, "hurts": -2.0,
    "cry": -1.6, "crying": -1.8, "lonely": -2.0, "miserable": -2.9, "furious": -3.0,
    "mad": -2.0, "ruined": -2.6, "ruin": -2.4, "lost": -1.3, "lose": -1.2, "losing": -1.3,
    "missing": -1.0, "wrong": -1.8, "awkward": -1.2, "fault": -1.6, "faulty": -2.2,
    "unacceptable": -2.6, "horrendous": -3.3, "dreadful": -3.0, "atrocious": -3.3,
    "inferior": -2.0, "flimsy": -1.6, "cheaply": -1.4, "refund": -0.5, "complaint": -1.4,
    "complain": -1.4, "rubbish": -2.4, "bland": -1.3, "tasteless": -1.8, "greasy": -1.2,
    "cold": -0.4, "noise": -0.8, "spam": -1.6, "ads": -0.6, "glitch": -1.4, "glitchy": -1.8,
    "freezes": -1.8, "freezing": -1.2, "stuck": -1.5, "hated-it": -3.0, "wtf": -2.0,
    "smh": -1.4, "sigh": -1.0, "rip-off": -2.6, "ripoff": -2.6, "overrated": -1.6,
}

# Hinglish (Hindi written in Latin letters)
HINGLISH = {
    "accha": 1.8, "acha": 1.8, "achha": 1.8, "acchha": 1.8, "acchi": 1.8, "achhi": 1.8, "achi": 1.8,
    "acche": 1.8, "achhe": 1.8, "badhiya": 2.4, "badiya": 2.4, "badhia": 2.4, "mast": 2.2,
    "zabardast": 2.8, "jabardast": 2.8, "zabardust": 2.8, "shandaar": 2.8, "shandar": 2.8,
    "kamaal": 2.6, "behtareen": 2.8, "behtarin": 2.8, "sahi": 1.2, "pyaar": 2.2,
    "pyar": 2.2, "khush": 2.2, "khushi": 2.2, "maza": 2.0, "mazaa": 2.0, "maja": 2.0,
    "mazedaar": 2.4, "mazedar": 2.4, "swaad": 1.8, "swadisht": 2.4, "jhakaas": 2.6, "fadu": 2.2,
    "dhamaal": 2.2, "dhansu": 2.4, "khoobsurat": 2.6, "sundar": 2.4, "pasand": 1.8,
    "shukriya": 1.5, "dhanyavaad": 1.5, "dhanyavad": 1.5, "op": 1.8, "khaas": 1.2,
    "bekar": -2.4, "bekaar": -2.4, "bakwas": -2.8, "bakwaas": -2.8, "ghatiya": -3.0,
    "ghatia": -3.0, "bura": -2.2, "buri": -2.2, "bure": -2.2, "kharab": -2.2, "kharaab": -2.2,
    "faltu": -2.0, "faltoo": -2.0, "ganda": -2.2, "gandi": -2.2, "gande": -2.2, "dukhi": -2.2,
    "udaas": -2.0, "udas": -2.0, "gussa": -2.2, "pareshan": -1.8, "pareshaan": -1.8,
    "tension": -1.5, "dhokha": -2.6, "bewakoof": -1.8, "barbaad": -2.4, "bore": -1.6,
    "takleef": -1.8, "dard": -1.8, "nafrat": -2.8, "bekaam": -2.0, "thakaan": -1.2,
    "pagal": -0.8, "thanda": -0.8, "thandi": -0.8, "ganda": -2.2, "slow": -1.2, "late": -1.0, "chindi": -2.0, "wahiyat": -2.8, "bekaarr": -2.4,
}

HINDI = {
    "अच्छा": 1.8, "अच्छी": 1.8, "अच्छे": 1.8, "बढ़िया": 2.4, "बढ़िया": 2.4, "शानदार": 2.8,
    "बेहतरीन": 2.8, "ज़बरदस्त": 2.8, "जबरदस्त": 2.8, "मस्त": 2.2, "ख़ुश": 2.2, "खुश": 2.2,
    "खुशी": 2.2, "ख़ुशी": 2.2, "प्यार": 2.2, "पसंद": 1.8, "मज़ा": 2.0, "मजा": 2.0,
    "धन्यवाद": 1.5, "शुक्रिया": 1.5, "सुंदर": 2.4, "स्वादिष्ट": 2.4, "कमाल": 2.6, "सही": 1.2,
    "बेकार": -2.4, "बकवास": -2.8, "घटिया": -3.0, "बुरा": -2.2, "बुरी": -2.2, "बुरे": -2.2,
    "ख़राब": -2.2, "खराब": -2.2, "दुखी": -2.2, "उदास": -2.0, "गुस्सा": -2.2, "ग़ुस्सा": -2.2,
    "परेशान": -1.8, "नफ़रत": -2.8, "नफरत": -2.8, "धोखा": -2.6, "निराश": -2.2, "दर्द": -1.8,
    "तकलीफ़": -1.8, "तकलीफ": -1.8, "बर्बाद": -2.4,
}

EUROPEAN = {
    # Spanish
    "bueno": 1.9, "buena": 1.9, "excelente": 3.0, "genial": 2.6, "increíble": 2.6, "increible": 2.6,
    "encanta": 3.0, "encantó": 3.0, "feliz": 2.4, "perfecto": 2.7, "perfecta": 2.7, "malo": -2.3,
    "mala": -2.3, "pésimo": -3.2, "pesimo": -3.2, "odio": -2.8, "triste": -2.0, "aburrido": -1.8,
    "decepcionado": -2.2, "horrible": -3.2, "terrible": -3.4, "fatal": -2.6,
    # French
    "bon": 1.8, "bonne": 1.8, "génial": 2.6, "super": 2.2, "parfait": 2.7, "adore": 3.0,
    "j'adore": 3.0, "heureux": 2.4, "heureuse": 2.4, "content": 1.9, "contente": 1.9,
    "mauvais": -2.3, "mauvaise": -2.3, "nul": -2.4, "nulle": -2.4, "déteste": -2.8,
    "deteste": -2.8, "déçu": -2.2, "décevant": -2.2, "ennuyeux": -1.8, "magnifique": 2.9,
    # German
    "gut": 1.9, "toll": 2.4, "ausgezeichnet": 3.0, "wunderbar": 2.8, "liebe": 2.6, "schön": 2.0,
    "schlecht": -2.3, "schrecklich": -3.1, "furchtbar": -3.0, "hasse": -2.8, "traurig": -2.0,
    "enttäuscht": -2.2, "langweilig": -1.8, "prima": 2.2,
    # Portuguese / Italian
    "bom": 1.9, "ótimo": 2.8, "otimo": 2.8, "adorei": 2.8, "amo": 3.0, "ruim": -2.3,
    "péssimo": -3.2, "horrível": -3.2, "odeio": -2.8, "buono": 1.9, "ottimo": 2.8,
    "bellissimo": 2.8, "adoro": 3.0, "cattivo": -2.0, "terribile": -3.1, "orribile": -3.1,
    "bello": 2.0, "bella": 2.0,
}

EMOJI = {
    "😀": 1.8, "😃": 1.9, "😄": 2.0, "😁": 1.8, "😆": 1.6, "😂": 1.3, "🤣": 1.4, "😊": 2.0,
    "🙂": 1.0, "😍": 2.8, "🥰": 2.8, "😘": 2.0, "❤": 2.4, "❤️": 2.4, "💕": 2.2, "💖": 2.4,
    "💗": 2.2, "💯": 2.0, "👍": 1.8, "👏": 1.8, "🙌": 2.0, "🔥": 1.8, "✨": 1.0, "🎉": 2.2,
    "🥳": 2.4, "😎": 1.5, "🤩": 2.6, "😇": 1.6, "🙏": 1.0, "✅": 0.8, "👌": 1.6, "💪": 1.6,
    "😞": -2.0, "😔": -1.8, "😢": -2.2, "😭": -1.6, "😡": -2.8, "😠": -2.5, "🤬": -3.0,
    "👎": -2.0, "💔": -2.6, "😤": -1.8, "😒": -1.6, "🙄": -1.5, "😩": -1.8, "😫": -1.8,
    "😖": -1.8, "🤮": -2.6, "🤢": -2.2, "😑": -0.8, "😐": -0.4, "☹": -2.0, "☹️": -2.0,
    "🙁": -1.5, "😕": -1.2, "😓": -1.4, "😰": -1.8, "😱": -1.2,
    ":)": 1.6, ":-)": 1.6, ":d": 2.0, ":-d": 2.0, ";)": 1.0, ";-)": 1.0, "xd": 1.6, "<3": 2.2,
    ":(": -1.8, ":-(": -1.8, ":'(": -2.2, ">:(": -2.4, ":/": -0.8, ":-/": -0.8, ":|": -0.3,
}

# Multi-word expressions (lower-case, matched on tokens). Longest match wins.
PHRASES = {
    "can't recommend it enough": 2.8, "cant recommend it enough": 2.8, "can't recommend enough": 2.8,
    "cannot recommend it enough": 2.8, "can't recommend this enough": 2.8,
    "highly recommend": 3.0, "highly recommended": 3.0, "worth every penny": 3.0, "worth it": 1.8,
    "not worth it": -2.2, "not worth the": -2.0, "not worth": -2.0, "must have": 2.0,
    "must buy": 2.2, "no complaints": 1.8, "can't complain": 1.5, "top notch": 2.6,
    "top-notch": 2.6, "on point": 2.0, "chef's kiss": 2.8, "blown away": 2.8, "over the moon": 3.0,
    "in love with": 3.0, "game changer": 2.6, "life saver": 2.6, "lifesaver": 2.6,
    "thumbs up": 2.0, "thumbs down": -2.0, "five stars": 2.5, "5 stars": 2.5, "one star": -2.5,
    "1 star": -2.5, "two stars": -1.5, "2 stars": -1.5, "10/10": 2.5, "0/10": -2.8,
    "waste of money": -3.0, "waste of time": -2.6, "never again": -2.4, "let down": -2.0,
    "fell apart": -2.2, "falls apart": -2.2, "stopped working": -2.4, "doesn't work": -2.2,
    "does not work": -2.2, "didn't work": -2.2, "did not work": -2.2, "not working": -2.0,
    "nothing works": -2.4, "piece of junk": -3.0, "piece of crap": -3.2, "could be better": -1.0,
    "could have been better": -1.2, "nothing special": -0.8, "fell short": -1.6,
    "falls short": -1.6, "gave up": -1.5, "so-so": -0.4, "rip off": -2.6, "out of stock": -0.6,
    "not happy": -2.0, "not satisfied": -2.0, "not good": -1.9, "not great": -1.6,
    "no problem": 0.8, "no problems": 0.8, "no issues": 1.0, "no issue": 1.0, "not bad": 1.2,
    "not bad at all": 1.8, "too good": 2.4, "too slow": -1.8, "too long": -1.0,
    "too expensive": -1.8, "too much": -0.8, "the best": 3.2, "well done": 2.6, "good job": 2.4,
    "great job": 2.8, "nice work": 2.4, "kudos": 2.2, "big fan": 2.4, "fan of": 1.8,
    "hats off": 2.4, "can't wait": 1.8, "cannot wait": 1.8, "look forward": 1.6,
    "looking forward": 1.8, "fed up": -2.4, "sick of": -2.4, "tired of": -2.0, "had enough": -2.0,
    "screw up": -2.0, "screwed up": -2.2, "messed up": -2.2, "went wrong": -1.8,
    "no longer works": -2.4, "no good": -2.0, "not up to the mark": -2.0, "below average": -1.8,
    "above average": 1.4, "beyond expectations": 2.8, "exceeded expectations": 2.8,
    "exceeded my expectations": 2.8, "met expectations": 1.2, "value for money": 2.2,
    "never replied": -2.0, "never responded": -2.0, "never arrived": -2.4, "never showed up": -2.2,
    "never received": -2.4, "never got": -1.8, "no response": -1.8, "no reply": -1.6,
    "expected more": -1.8, "expected better": -1.8, "wouldn't buy it again": -2.4,
    "wouldn't buy again": -2.4, "would not buy again": -2.4, "won't buy again": -2.4,
    "won't be back": -2.2, "will not be back": -2.2, "will be back": 1.6, "will buy again": 2.2,
    "would buy again": 2.2, "would order again": 2.2, "will order again": 2.2,
    "wrong item": -2.0, "wrong order": -2.0, "got the wrong": -2.0, "got a different": -1.6,
    "barely works": -2.0, "barely charges": -2.0, "barely lasts": -2.0, "hardly works": -2.0,
    "without a doubt": 0.0, "no doubt": 0.0, "not the worst": -0.4, "but close": -1.0,
    "never disappoint": 2.2, "never disappoints": 2.2, "never fails": 1.8,
    "khana thanda": -1.6, "thanda khana": -1.6,
    # Hinglish phrases
    "paisa vasool": 2.6, "paise vasool": 2.6, "dil khush": 2.8, "dil khush ho gaya": 3.0,
    "maza aa gaya": 2.8, "mazaa aa gaya": 2.8, "maja aa gaya": 2.8, "mood off": -2.0,
    "dimag kharab": -2.2, "time waste": -2.0, "paisa barbaad": -2.6, "paise barbaad": -2.6,
    "kuch khaas nahi": -1.0, "kuch khas nahi": -1.0, "theek thaak": 0.4, "thik thak": 0.4,
    "bilkul bekar": -3.0, "ek number": 2.6, "full paisa vasool": 3.0, "bekar hai": -2.4,
    "bhot badhiya": 2.8, "dil se": 1.0, "pasand aaya": 2.2, "pasand nahi aaya": -2.0,
    "me gusta": 2.0, "me encanta": 3.0, "no me gusta": -2.0, "j'aime": 2.0, "je n'aime pas": -2.0,
}

NEGATORS = {
    "not", "no", "never", "nor", "neither", "nothing", "nobody", "none", "nowhere", "without",
    "hardly", "barely", "scarcely", "cannot", "cant", "can't", "dont", "don't", "doesnt", "doesn't",
    "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't", "arent", "aren't", "werent", "weren't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't", "couldnt", "couldn't",
    "havent", "haven't", "hasnt", "hasn't", "hadnt", "hadn't", "aint", "ain't", "mightn't",
    "mustn't", "neednt", "needn't", "n't",
    "pas", "jamais", "nicht", "kein", "keine", "nunca", "não", "nao", "non", "ni",
}
# Hinglish / Hindi negators follow the word they negate ("accha nahi hai").
POST_NEGATORS = {"nahi", "nahin", "nhi", "nai", "nahii", "mat", "नहीं", "मत"}
COPULAS = {"hai", "h", "hain", "tha", "thi", "the", "laga", "lagi", "lage", "lagta", "lagti", "hua",
           "hui", "raha", "rahi", "rahe", "ho", "hota", "hoti", "है", "था", "थी", "थे", "लगा", "हुआ",
           "aaya", "aayi", "gaya", "gayi", "lag", "rha", "rhi"}

BOOSTERS = {
    "very": 0.293, "really": 0.293, "so": 0.25, "super": 0.293, "extremely": 0.35, "absolutely": 0.35,
    "totally": 0.3, "incredibly": 0.35, "highly": 0.293, "truly": 0.293, "utterly": 0.35,
    "completely": 0.3, "deeply": 0.3, "damn": 0.293, "bloody": 0.293, "freaking": 0.293,
    "fucking": 0.35, "insanely": 0.35, "ridiculously": 0.3, "most": 0.25, "too": 0.2, "such": 0.2,
    "quite": 0.15, "pretty": 0.15, "seriously": 0.293, "especially": 0.2, "exceptionally": 0.35,
    "remarkably": 0.3, "hella": 0.3, "mega": 0.3, "way": 0.2, "sooo": 0.35, "soooo": 0.4,
    "bahut": 0.293, "bohot": 0.293, "bohut": 0.293, "bahot": 0.293, "bhot": 0.293, "ekdum": 0.35,
    "kaafi": 0.2, "kafi": 0.2, "bilkul": 0.3, "sabse": 0.35, "zyada": 0.2, "jyada": 0.2,
    "itna": 0.25, "itni": 0.25, "full": 0.25, "bahuttt": 0.4,
    "बहुत": 0.293, "एकदम": 0.35, "काफ़ी": 0.2, "काफी": 0.2, "बिल्कुल": 0.3, "सबसे": 0.35,
    "muy": 0.293, "très": 0.293, "tres": 0.293, "sehr": 0.293, "muito": 0.293, "molto": 0.293,
}
DIMINISHERS = {
    "slightly": 0.293, "somewhat": 0.293, "kinda": 0.293, "kind": 0.0, "sort": 0.0, "bit": 0.25,
    "little": 0.2, "fairly": 0.2, "rather": 0.15, "marginally": 0.3, "mildly": 0.293,
    "partly": 0.25, "thoda": 0.25, "thodi": 0.25, "halka": 0.25, "thoda-sa": 0.25,
}

# Words that open a clause which should count LESS (concession) ...
CONCESSIVE = {"although", "though", "even though", "despite", "in spite of", "while", "whereas",
              "even if", "halanki", "हालांकि", "aunque", "bien que", "obwohl", "embora"}
# ... or MORE (the clause after "but" carries the speaker's conclusion).
ADVERSATIVE = {"but", "however", "yet", "nevertheless", "nonetheless", "still", "except",
               "lekin", "magar", "parantu", "lekn", "लेकिन", "मगर", "परंतु", "pero", "mais",
               "aber", "otherwise", "unfortunately", "sadly"}
# Temporal contrast: earlier state vs current state.
EARLIER = {"at first", "initially", "in the beginning", "earlier", "used to", "first few days",
           "first few weeks", "first week", "first day", "previously", "before", "pehle", "पहले",
           "at the start", "back then", "originally"}
LATER = {"now", "anymore", "any more", "these days", "lately", "nowadays", "currently", "today",
         "after a week", "after a month", "after two weeks", "after a few days", "after a few weeks",
         "after a while", "ab", "अब", "after some time", "since then", "eventually", "finally"}

# Things people complain about sarcastically ("great, another Monday meeting").
NEG_SITUATIONS = {
    "monday", "mondays", "traffic", "queue", "waiting", "wait", "stuck", "delayed", "late",
    "meeting", "meetings", "bug", "bugs", "crash", "crashed", "crashes", "broke", "broken",
    "rain", "homework", "overtime", "exam", "exams", "hold", "again", "another", "ignored",
    "cancelled", "canceled", "error", "lost", "failed", "spam", "ads", "deadline", "deadlines",
    "power cut", "outage", "died", "dead", "battery", "cancelled flight", "lag", "buffering", "loading", "update", "penalty",
    "overcharged", "charged", "hours", "flat tyre", "flat tire",
}


# ============================================================
# VADER base lexicon (C.J. Hutto, MIT licence, data/lexicons/LICENSE_VADER.txt)
# ~7,500 human-rated English words, emoticons and slang. The curated tables
# above take priority; function words handled by rules are excluded.
# ============================================================
import os as _os

_VADER_SKIP = {"no", "kind", "sort", "well", "like", "pretty", "super", "yes", "please", "ok", "okay",
               "fine", "lol", "sweet", "fresh", "cold", "hard", "sick", "mad", "funny", "joke",
               "sharp", "free", "shit", "damn", "bloody", "dear",
               # transactional words VADER rates as emotional ("customer care", "do not share", "credited")
               "share", "shared", "shares", "sharing", "care", "support", "supported", "credit", "credited",
               "interest", "security", "secure", "secured", "protect", "protected", "rescue", "important"}


def _load_vader() -> dict:
    path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                         "data", "lexicons", "vader_lexicon.txt")
    out = {}
    if not _os.path.isfile(path):
        return out
    skip = _VADER_SKIP | NEGATORS | set(BOOSTERS) | set(DIMINISHERS) | ADVERSATIVE | CONCESSIVE
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip().lower()
            if not word or word in skip:
                continue
            try:
                out[word] = float(parts[1])
            except ValueError:
                continue
    return out


VADER = _load_vader()
