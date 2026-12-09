"""
Offline writing engine (no LLM needed).

Every function is deterministic for a given ``rng`` seed, so a result can be
reproduced from its inputs, and a different seed gives genuinely different
wording (alternative phrasings, openers, closers, structures, formats).

    polish     spelling, grammar slips, capitalisation, punctuation, spacing
    rewrite    tone transformation (professional, polite, friendly, formal,
               casual, confident, empathetic, concise) + length control
    summarize  extractive summary (word-frequency + position + cue scoring)
    expand     adds context sentences that fit the detected purpose
    reply      reply draft to a received message (uses Message Intelligence)
    email      full email / message from key points (subject, greeting, body, sign-off)
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

# ============================================================
# Shared helpers
# ============================================================

STOPWORDS = set("""a an the and or but if then else when while of to in on at by for with about against between into
through during before after above below from up down out off over under again further once here there all any both
each few more most other some such no nor not only own same so than too very s t can will just don should now i me
my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself it its
itself they them their theirs themselves what which who whom this that these those am is are was were be been being
have has had having do does did doing would could ought i'm you're he's she's it's we're they're i've you've we've
they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll they'll isn't aren't wasn't weren't hasn't
haven't hadn't doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't let's that's
who's what's here's there's when's where's why's how's also please hi hello hey thanks thank regards dear""".split())

MISSPELLINGS = {
    "teh": "the", "recieve": "receive", "recieved": "received", "definately": "definitely",
    "definatly": "definitely", "seperate": "separate", "occured": "occurred", "untill": "until",
    "wich": "which", "thier": "their", "alot": "a lot", "becuase": "because", "becasue": "because",
    "beacuse": "because", "accomodate": "accommodate", "acheive": "achieve", "adress": "address",
    "begining": "beginning", "beleive": "believe", "calender": "calendar", "collegue": "colleague",
    "comming": "coming", "commited": "committed", "enviroment": "environment", "existance": "existence",
    "familar": "familiar", "finaly": "finally", "foward": "forward", "freind": "friend",
    "goverment": "government", "happend": "happened", "immediatly": "immediately",
    "independant": "independent", "knowlege": "knowledge", "maintainance": "maintenance",
    "neccessary": "necessary", "necesary": "necessary", "noticable": "noticeable", "occassion": "occasion",
    "prefered": "preferred", "publically": "publicly", "recomend": "recommend", "reccomend": "recommend",
    "refered": "referred", "relevent": "relevant", "resturant": "restaurant", "sucess": "success",
    "succesful": "successful", "suprise": "surprise", "tommorow": "tomorrow", "tomorow": "tomorrow",
    "tommorrow": "tomorrow", "truely": "truly", "wierd": "weird", "writting": "writing",
    "untill": "until", "wether": "whether", "whould": "would", "shoud": "should", "coud": "could",
    "thnk": "think", "realy": "really", "basicly": "basically", "probaly": "probably",
    "assigment": "assignment", "assignmnet": "assignment", "submision": "submission",
    "experiance": "experience", "intrested": "interested", "oppurtunity": "opportunity",
    "oppertunity": "opportunity", "sincerly": "sincerely", "regaurds": "regards", "grammer": "grammar",
    "dissapointed": "disappointed", "dissappointed": "disappointed", "embarassed": "embarrassed",
    "concious": "conscious", "persue": "pursue", "posession": "possession", "rythm": "rhythm",
    "absense": "absence", "arguement": "argument", "bussiness": "business", "buisness": "business",
    "comittee": "committee", "completly": "completely", "excercise": "exercise", "fourty": "forty",
    "guage": "gauge", "hieght": "height", "libary": "library", "mispell": "misspell",
    "paralell": "parallel", "percieve": "perceive", "reciept": "receipt", "rember": "remember",
    "remeber": "remember", "schedual": "schedule", "shedule": "schedule", "tounge": "tongue",
    "vaccum": "vacuum", "visable": "visible", "yeild": "yield", "attatch": "attach",
    "attatched": "attached", "acess": "access", "adn": "and", "hte": "the", "taht": "that",
    "waht": "what", "jsut": "just", "konw": "know", "liek": "like", "abotu": "about",
}
# Chat shorthand -> standard (applied by polish/rewrite; casual tone keeps some)
SHORTHAND = {
    "u": "you", "ur": "your", "pls": "please", "plz": "please", "plzz": "please", "thx": "thanks",
    "thnx": "thanks", "thanx": "thanks", "tmrw": "tomorrow", "tmr": "tomorrow", "2mrw": "tomorrow",
    "2moro": "tomorrow", "msg": "message", "abt": "about", "coz": "because", "cuz": "because",
    "bcoz": "because", "bcz": "because", "b4": "before", "gr8": "great", "wat": "what", "wht": "what",
    "frnd": "friend", "ppl": "people", "sry": "sorry", "bday": "birthday", "pic": "picture",
    "pics": "pictures", "govt": "government", "dept": "department", "yr": "year", "yrs": "years",
    "hrs": "hours", "mins": "minutes", "btw": "by the way", "idk": "I don't know", "imo": "in my opinion",
    "tbh": "to be honest", "asap": "as soon as possible", "info": "information", "nd": "and",
    "wanna": "want to", "gonna": "going to", "gotta": "have to", "gimme": "give me", "lemme": "let me",
    "kinda": "kind of", "sorta": "sort of", "dunno": "don't know", "im": "I'm", "ive": "I've",
    "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "cant": "can't", "wont": "won't",
    "isnt": "isn't", "wasnt": "wasn't", "arent": "aren't", "couldnt": "couldn't",
    "shouldnt": "shouldn't", "wouldnt": "wouldn't", "havent": "haven't", "thats": "that's",
    "whats": "what's", "theres": "there's", "youre": "you're", "theyre": "they're", "lets": "let's",
}
CONTRACTIONS = {
    "do not": "don't", "does not": "doesn't", "did not": "didn't", "cannot": "can't", "can not": "can't",
    "will not": "won't", "would not": "wouldn't", "should not": "shouldn't", "could not": "couldn't",
    "is not": "isn't", "are not": "aren't", "was not": "wasn't", "were not": "weren't",
    "have not": "haven't", "has not": "hasn't", "had not": "hadn't", "I am": "I'm", "I have": "I've",
    "I will": "I'll", "I would": "I'd", "it is": "it's", "that is": "that's", "we are": "we're",
    "you are": "you're", "they are": "they're", "let us": "let's", "we will": "we'll",
    "you will": "you'll", "there is": "there's",
}
EXPAND = {v.lower(): k for k, v in CONTRACTIONS.items()}
EXPAND.update({"can't": "cannot", "won't": "will not", "i'm": "I am", "it's": "it is"})


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?।])\s+(?=[\"'(\[A-Z0-9ऀ-ॿ])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'\-]*", text)


def _match_case(src: str, rep: str) -> str:
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if src[:1].isupper():
        return rep[:1].upper() + rep[1:]
    return rep


def _sub_words(text: str, table: dict, changes: list, label: str, skip_upper: bool = False) -> str:
    def repl(m):
        w = m.group(0)
        low = w.lower()
        if low in table:
            if skip_upper and w.isupper() and len(w) > 1:
                return w
            rep = _match_case(w, table[low]) if table[low][:1] != "I" else table[low]
            if rep != w:
                changes.append(f"{label}: {w} → {rep}")
            return rep
        return w
    return re.sub(r"(?<![\w'])[A-Za-z0-9][A-Za-z0-9']*(?![\w'])", repl, text)


def ensure_end_punct(s: str) -> str:
    s = s.rstrip()
    if s and s[-1] not in ".!?:।…" and not s.endswith(("…", ")", '"', "'")):
        s += "."
    return s


def cap_first(s: str) -> str:
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i] + ch.upper() + s[i + 1:]
        if not ch.isspace() and ch not in "\"'([":
            break
    return s


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


# ============================================================
# Polish
# ============================================================

_VOWEL_SOUND_EXCEPTIONS = {"hour", "honest", "honour", "honor", "heir", "mba", "mca", "msc", "fyi", "sms", "x-ray",
                           "fir", "nri", "llb", "lpg", "rti", "fda"}
_CONSONANT_SOUND_EXCEPTIONS = {"university", "unique", "unit", "user", "usual", "useful", "european", "one", "once",
                               "uniform", "union", "unicorn", "utility", "usb", "ufo", "eu", "ukulele", "uber"}


def _article_fix(text: str, changes: list) -> str:
    def repl(m):
        art, nxt = m.group(1), m.group(2)
        low = nxt.lower().strip("'\"")
        vowel = low[:1] in "aeiou"
        if low in _VOWEL_SOUND_EXCEPTIONS or (low.isupper() and low[:1] in "fhlmnrsx"):
            vowel = True
        if low in _CONSONANT_SOUND_EXCEPTIONS or low.startswith(("uni", "use", "eu", "one")):
            vowel = False
        want = "an" if vowel else "a"
        if art.lower() != want:
            new = _match_case(art, want)
            changes.append(f"Article: {art} {nxt} → {new} {nxt}")
            return f"{new} {nxt}"
        return m.group(0)
    return re.sub(r"\b([Aa]n?)\s+([A-Za-z][\w'-]*)", repl, text)


_GRAMMAR_RULES = [
    (r"\b(he|she|it)\s+don't\b", r"\1 doesn't", "Agreement"),
    (r"\b(he|she|it)\s+do not\b", r"\1 does not", "Agreement"),
    (r"\b(he|she|it)\s+have\b", r"\1 has", "Agreement"),
    (r"\bI\s+is\b", "I am", "Agreement"), (r"\bI\s+are\b", "I am", "Agreement"),
    (r"\bI\s+does\b", "I do", "Agreement"), (r"\bI\s+has\b", "I have", "Agreement"),
    (r"\b(they|we|you)\s+was\b", r"\1 were", "Agreement"),
    (r"\b(they|we|you)\s+is\b", r"\1 are", "Agreement"),
    (r"\b(should|could|would|must|might)\s+of\b", r"\1 have", "Grammar"),
    (r"\bits\s+(a|an|the|been|not|going|very|so|too|my|your|our|really|ok|okay|fine|time|done|over)\b", r"it's \1", "Grammar"),
    (r"\bthere\s+(is|are|was|were)\s+(?=\w)", r"there \1 ", None),
    (r"\byour\s+(welcome|right|wrong|going|coming|being)\b", r"you're \1", "Grammar"),
    (r"\bthen\s+(ever|before)\b", r"than \1", "Grammar"),
    (r"\b(more|less|better|worse|rather|bigger|smaller|faster|slower|older|younger)\s+then\b", r"\1 than", "Grammar"),
    (r"\bme and him (went|are|were|will|have|had|did|can)\b", r"he and I \1", "Grammar"),
    (r"\bme and her (went|are|were|will|have|had|did|can)\b", r"she and I \1", "Grammar"),
    (r"\bme and them (went|are|were|will|have|had|did|can)\b", r"they and I \1", "Grammar"),
    (r"\bme and (my \w+) (went|are|were|will|have|had|did|can)\b", r"\1 and I \2", "Grammar"),
    (r"\btheir\s+(going|coming|not|being|doing|getting|trying|always|never|here|right|wrong|late|done|ready)\b",
     r"they're \1", "Grammar"),
    (r"\b(is|was|got|are|were)\s+broke\b(?!\s+(?:up|down|out|into))", r"\1 broken", "Grammar"),
    (r"\b(\d{1,2})\s?(am|pm)\b", r"\1 \2", None),
    (r"\bdiscuss about\b", "discuss", "Usage"), (r"\breturn back\b", "return", "Usage"),
    (r"\brevert back\b", "reply", "Usage"), (r"\bkindly revert\b", "kindly reply", "Usage"),
    (r"\bdo the needful\b", "take the necessary action", "Usage"),
    (r"\bprepone\b", "move earlier", "Usage"), (r"\bpassed out from\b", "graduated from", "Usage"),
    (r"\bcope up with\b", "cope with", "Usage"), (r"\bstudying in (\d+(?:st|nd|rd|th)) (year|semester)\b",
                                                   r"in my \1 \2", "Usage"),
]


def polish(text: str, changes: Optional[list] = None, keep_shorthand: bool = False) -> str:
    """Fix spacing, punctuation, capitalisation, common misspellings and grammar slips."""
    changes = changes if changes is not None else []
    original = text
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;:])(?=[A-Za-z])", r"\1 ", t)
    t = re.sub(r"([.!?])(?=[A-Z][a-z])", r"\1 ", t)
    t = re.sub(r"([!?])\1+", r"\1", t)
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"(?<!\.)\.\.(?!\.)", ".", t)
    t = re.sub(r",{2,}", ",", t)
    if t != original.strip():
        changes.append("Spacing and punctuation tidied")
    t = _sub_words(t, MISSPELLINGS, changes, "Spelling")
    if not keep_shorthand:
        t = _sub_words(t, SHORTHAND, changes, "Chat shorthand", skip_upper=True)
    # lone lower-case i
    new = re.sub(r"(?<![\w'])i(?=(?:'(?:m|ve|ll|d))?(?![\w']))", "I", t)
    if new != t:
        changes.append("Capitalised 'I'")
        t = new
    # repeated words
    new = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", t, flags=re.I)
    if new != t:
        changes.append("Removed a repeated word")
        t = new
    for pat, rep, label in _GRAMMAR_RULES:
        new = re.sub(pat, rep, t, flags=re.I)
        if new != t and label:
            changes.append(f"{label}: “{re.search(pat, t, re.I).group(0)}” → “{re.sub(pat, rep, re.search(pat, t, re.I).group(0), flags=re.I)}”")
        t = new
    t = _article_fix(t, changes)
    # sentence capitalisation + end punctuation, line by line
    lines = []
    for line in t.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        bullet = re.match(r"^(\s*(?:[-*•]|\d+[.)])\s+)", line)
        prefix = bullet.group(1) if bullet else ""
        body = line[len(prefix):]
        parts = re.split(r"(?<=[.!?])\s+", body)
        parts = [cap_first(p) for p in parts]
        body = " ".join(parts)
        if not bullet and len(body.split()) >= 3 and not body.rstrip().endswith((",", ":")):
            if re.match(r"^(?:dear|hi|hello|hey|regards|thanks|best|sincerely|cheers)\b", body, re.I) and len(body.split()) <= 3:
                pass
            else:
                body = ensure_end_punct(body)
        lines.append(prefix + body)
    new = "\n".join(lines).strip()
    if new != t.strip() and "Capitalisation and end punctuation" not in changes:
        changes.append("Capitalisation and end punctuation")
    return new


# ============================================================
# Tone rewriting
# ============================================================

@dataclass
class Bank:
    """Phrase alternatives. The first alternative is the 'natural' default (seed 0)."""
    patterns: list = field(default_factory=list)   # (regex, [alternatives], tones or None)


_PHRASE_BANK = [
    # requests / imperatives
    (r"^(send|give|share|tell|forward|check|update|fix|call|reply|confirm|let me know)\b",
     ["Could you please {0}", "Please {0}", "Would you be able to {0}", "Kindly {0}", "Could you {0}"],
     {"polite", "professional", "formal", "empathetic"}),
    (r"\bI want to\b", ["I would like to", "I'd like to", "I wish to", "I am hoping to"],
     {"polite", "professional", "formal", "empathetic"}),
    (r"\bI want\b", ["I would like", "I'd appreciate", "I am looking for", "I would appreciate"],
     {"polite", "professional", "formal", "empathetic"}),
    (r"\bI need\b", ["I need", "I would need", "I require", "I would appreciate"],
     {"polite", "professional", "formal"}),
    (r"\bcan you\b", ["could you", "would you be able to", "could you please", "would you kindly"],
     {"polite", "professional", "formal", "empathetic"}),
    (r"\bgive me\b", ["provide me with", "share with me", "send me", "give me"],
     {"polite", "professional", "formal"}),
    (r"\bas soon as possible\b", ["as soon as possible", "at your earliest convenience", "at the earliest",
                                  "soon"], {"professional", "formal", "polite"}),
    (r"\bthanks\b", ["thank you", "many thanks", "thanks a lot", "I appreciate it"],
     {"professional", "formal", "polite"}),
    (r"\bthank you\b", ["thanks so much", "thanks a ton", "thank you so much", "thanks a lot"],
     {"friendly", "casual"}),
    (r"\bhello\b|\bhi\b|\bhey\b", ["Hello", "Hi", "Good day", "Greetings"], {"professional", "formal"}),
    (r"\bhello\b|\bhi\b", ["Hey", "Hi there", "Hello", "Hiya"], {"friendly", "casual"}),
    (r"\bsorry\b", ["I apologise", "my apologies", "I am sorry", "please accept my apologies"],
     {"formal", "professional", "empathetic"}),
    (r"\bI think\b", ["I believe", "In my view,", "I am confident that", "I'm sure"], {"confident"}),
    (r"\bmaybe\b|\bperhaps\b|\bprobably\b", ["", "", "", ""], {"confident", "concise"}),
    (r"\b(?:just|really|actually|basically|literally|honestly|very)\s+", ["", "", "", ""], {"concise", "confident"}),
    (r"\bI guess\b|\bkind of\b|\bsort of\b|\bI feel like\b", ["", "", "", ""], {"confident", "concise"}),
    (r"\btry to\b", ["will", "aim to", "plan to", "intend to"], {"confident"}),
    (r"\bin order to\b", ["to", "to", "so as to", "to"], {"concise", "professional", "confident"}),
    (r"\bdue to the fact that\b", ["because", "since", "as", "because"], None),
    (r"\bat this point in time\b", ["now", "currently", "at present", "right now"], None),
    (r"\bI am writing to (?:inform|let) you (?:know )?that\b", ["", "Please note that", "Just a note:", "FYI,"],
     {"concise", "friendly", "casual"}),
    (r"\bplease find attached\b", ["I have attached", "attached is", "please see the attached", "I've attached"],
     {"friendly", "casual", "concise"}),
    (r"\bget back to me\b", ["reply", "let me know", "get back to me", "respond"], {"professional", "formal"}),
    (r"\bhelp\b", ["help", "assist", "support", "help"], {"professional", "formal"}),
    (r"\bproblem\b", ["problem", "issue", "concern", "difficulty"], {"professional", "formal", "empathetic"}),
    (r"\bbig\b", ["big", "significant", "major", "considerable"], {"professional", "formal"}),
    (r"\bmake sure\b", ["make sure", "ensure", "confirm", "check"], {"professional", "formal", "concise"}),
    (r"\babout\b", ["about", "regarding", "concerning", "about"], {"formal", "professional"}),
    (r"\bstart\b", ["start", "begin", "start", "commence"], {"formal"}),
    (r"\bbuy\b", ["buy", "purchase", "buy", "purchase"], {"formal", "professional"}),
    (r"\bquickly\b", ["quickly", "promptly", "soon", "swiftly"], {"professional", "formal"}),
    (r"\bimportant\b", ["important", "crucial", "key", "essential"], None),
    (r"\bfinish\b", ["finish", "complete", "wrap up", "finish"], None),
]

OPENERS = {
    "professional": ["", "I hope you are doing well.", "I hope this message finds you well.",
                     "Thank you for your time.", "I hope your week is going well."],
    "formal": ["", "I hope this message finds you well.", "I trust you are keeping well.",
               "I am writing with reference to the matter below."],
    "polite": ["", "I hope you are well.", "I hope I am not disturbing you.", "Sorry to bother you."],
    "friendly": ["", "Hope you're doing great!", "Hope all is well!", "Hope your week's going well!",
                 "Hope you're having a good day!"],
    "casual": ["", "Hey!", "Quick one:", "So,"],
    "confident": ["", "", "Here's where things stand.", "To be clear:"],
    "empathetic": ["I completely understand, and I appreciate your patience.",
                   "I understand how frustrating this must be.",
                   "Thank you for being so patient with this.",
                   "I'm sorry for the trouble this has caused."],
    "concise": [""],
    "neutral": ["", ""],
}
CLOSERS = {
    "professional": ["Thank you.", "Thanks in advance.", "I appreciate your help.",
                     "Please let me know if you need anything else.", "I look forward to your reply."],
    "formal": ["Thank you for your kind consideration.", "I look forward to your response.",
               "Thank you for your time and attention.", "I would be grateful for your guidance."],
    "polite": ["Thank you so much.", "I would really appreciate it.", "Thanks a lot for your help.",
               "Thank you for your understanding."],
    "friendly": ["Thanks a ton!", "Cheers!", "Talk soon!", "Thanks so much!", "Appreciate it!"],
    "casual": ["Thanks!", "Cheers!", "Lmk!", "Ta!"],
    "confident": ["I'll take it from here.", "Let's move forward.", "I'm confident this will work.",
                  "Happy to discuss further."],
    "empathetic": ["Please let me know if there is anything else I can do.",
                   "I'm here if you need anything.", "Thank you for understanding.",
                   "We'll make this right."],
    "concise": [""],
    "neutral": ["", ""],
}


def _pick(options: list, rng: random.Random, seed: int):
    if not options:
        return ""
    if seed == 0:
        return options[0]
    return options[rng.randrange(len(options))]


def contract(text: str) -> str:
    for full, short in sorted(CONTRACTIONS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"\b{re.escape(full)}\b", short, text)
        text = re.sub(rf"\b{re.escape(full.capitalize())}\b", short.capitalize(), text)
    return text


def expand_contractions(text: str) -> str:
    def repl(m):
        w = m.group(0)
        rep = EXPAND.get(w.lower().replace("’", "'"))
        return _match_case(w, rep) if rep and rep[:1] != "I" else (rep or w)
    return re.sub(r"\b[A-Za-z]+['’](?:t|m|re|ve|ll|d|s)\b", repl, text)


_GREETING_RE = re.compile(r"^\s*((?i:hey|hi|hello|hii+|dear|good (?:morning|afternoon|evening))"
                          r"(?:\s+(?:(?i:sir|ma'?am|madam|team|all|everyone|guys|there)|[A-Z][a-z]+))?)\s*[,!.]?\s+(?=\S)")
_THANKS_TAIL_RE = re.compile(r"[\s,.]+(thanks(?: a lot| so much| in advance)?|thank you(?: so much)?|thx|ty)\s*[.!]*\s*$", re.I)
_QUESTION_START = re.compile(r"^(?:could|would|can|will|may|shall|do|does|did|is|are|am|was|were|should|have|has|"
                             r"what|when|where|why|how|which|who)\b\s+(?:you|i|we|it|he|she|they|this|that|there|"
                             r"the|your|kindly|please|be)\b", re.I)
_HEDGES = re.compile(r"\b(?:maybe|perhaps|probably|possibly|kind of|sort of|i guess|hopefully|basically|"
                     r"literally|actually|just)\b[,]?\s*", re.I)
_THINKING = re.compile(r"\b(?:i was thinking(?: that)?|i was wondering if|i think(?: that)?|i feel like|"
                       r"i believe(?: that)?|in my opinion,?)\s*", re.I)
_FILLER_START = re.compile(r"^(?:so|well|um+|uh+|like|okay so|ok so)\b[,]?\s*", re.I)


def split_greeting(text: str) -> tuple[str, str, str]:
    """('Hey sir', 'give me the notes asap', 'thanks') from a casual one-liner."""
    greet, core, thanks = "", text.strip(), ""
    m = _GREETING_RE.match(core)
    if m and len(core.split()) > 3:
        greet, core = m.group(1).strip(), core[m.end():]
    m = _THANKS_TAIL_RE.search(core)
    if m and len(core[:m.start()].split()) >= 2:
        thanks, core = m.group(1).strip(), core[:m.start()]
    return greet, core.strip(), thanks


def tone_greeting(greet: str, tone: str, rng, seed) -> str:
    if not greet:
        return ""
    tail = re.sub(r"^(?:hey|hi|hello|hii+|dear|good (?:morning|afternoon|evening))\s*", "", greet, flags=re.I).strip()
    tail = tail[:1].upper() + tail[1:] if tail else ""
    if tone in ("formal",):
        base = _pick(["Dear", "Respected", "Good day"], rng, seed)
    elif tone in ("professional", "polite", "empathetic", "concise", "confident", "neutral"):
        base = _pick(["Hello", "Hi", "Good day", "Dear"], rng, seed)
    else:
        base = _pick(["Hey", "Hi", "Hi there" if not tail else "Hi", "Hello"], rng, seed)
    return f"{base} {tail},".replace(" ,", ",") if tail else f"{base},"


def tone_thanks(thanks: str, tone: str, rng, seed) -> str:
    if not thanks:
        return ""
    opts = {"formal": ["Thank you.", "Thank you for your help.", "Many thanks.", "I am grateful for your help."],
            "professional": ["Thank you.", "Thanks in advance.", "Many thanks.", "I appreciate your help."],
            "polite": ["Thank you so much.", "Thank you.", "Many thanks.", "I really appreciate it."],
            "friendly": ["Thanks a lot!", "Thanks so much!", "Thanks!", "Really appreciate it!"],
            "casual": ["Thanks!", "Thx!", "Cheers!", "Ta!"]}.get(tone, ["Thank you.", "Thanks.", "Many thanks.",
                                                                     "Thank you!"])
    return _pick(opts, rng, seed)


def fix_questions(text: str) -> str:
    out = []
    for sent in split_sentences(text):
        body = sent.rstrip()
        if _QUESTION_START.match(body) and body.endswith("."):
            body = body[:-1] + "?"
        out.append(body)
    return " ".join(out)


def apply_tone(text: str, tone: str, rng: random.Random, seed: int, changes: list) -> str:
    greet, core, thanks = split_greeting(text)
    if greet or thanks:
        body = _apply_tone_core(core, tone, rng, seed, changes)
        body = fix_questions(ensure_end_punct(body))
        g = tone_greeting(greet, tone, rng, seed) if tone not in ("concise",) else ""
        if g and body and not re.match(r"^(?:I\b|I'|[A-Z]{2,})", body):
            body = body[0].lower() + body[1:]
        parts = [g, body, tone_thanks(thanks, tone, rng, seed)]
        return " ".join(p for p in parts if p).strip()
    return _apply_tone_core(text, tone, rng, seed, changes)


def _apply_tone_core(text: str, tone: str, rng: random.Random, seed: int, changes: list) -> str:
    if tone in ("confident", "concise"):
        before = text
        text = _THINKING.sub("", text)
        text = re.sub(r"\b(we|i|you|they)\s+(?:should|could|might|may)\s+(?:(?:maybe|probably|perhaps|just)\s+)*"
                      r"(?:try to\s+)?", r"\1 will ", text, flags=re.I) if tone == "confident" else text
        text = _HEDGES.sub("", text)
        text = re.sub(r"\btry to\s+", "", text, flags=re.I) if tone == "confident" else text
        text = "\n".join(_FILLER_START.sub("", line) for line in text.split("\n"))
        if text != before:
            changes.append("Removed hedges and filler words")
    out_sents = []
    for sent in split_sentences(text):
        s = sent
        for pat, alts, tones in _PHRASE_BANK:
            if tones is not None and tone not in tones:
                continue
            if not any(alts):            # deletion pattern: remove every occurrence
                new = re.sub(pat, "", s, flags=re.I)
                if new != s:
                    s = new
                    changes.append("Removed filler words")
                continue
            m = re.search(pat, s, flags=re.I)
            if not m:
                continue
            choice = _pick(alts, rng, seed)
            if "{0}" in choice:
                rep = choice.format(m.group(1).lower() if m.groups() else m.group(0).lower())
            else:
                rep = choice
            s = s[:m.start()] + rep + s[m.end():]
            if rep.strip() and m.group(0).lower() != rep.lower():
                changes.append(f"Tone: “{m.group(0)}” → “{rep}”")
        s = re.sub(r"\s{2,}", " ", s).strip()
        s = re.sub(r"^\s*,\s*", "", s)
        if s:
            out_sents.append(cap_first(s))
    text = " ".join(out_sents)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\b(will)\s+will\b", r"\1", text, flags=re.I)
    text = fix_questions(text)
    if tone in ("formal", "professional"):
        text = expand_contractions(text)
    elif tone in ("friendly", "casual"):
        text = contract(text)
    if tone in ("formal", "professional", "polite", "empathetic"):
        text = re.sub(r"!+", ".", text)
    return text


# ============================================================
# Summaries
# ============================================================

_CUES = {"important", "deadline", "must", "need", "needs", "required", "please", "result", "results", "conclusion",
         "therefore", "overall", "summary", "key", "decided", "decision", "will", "by", "due", "urgent", "main"}


def summarize(text: str, length: str, rng: random.Random, seed: int) -> tuple[str, list]:
    sents = split_sentences(text)
    notes = []
    if not sents:
        return "", notes
    if len(sents) == 1:
        s = re.sub(r"\s*\([^)]*\)", "", sents[0])
        s = re.sub(r"\b(?:just|really|actually|basically|very|literally)\s+", "", s, flags=re.I)
        notes.append("Single sentence: compressed rather than summarised.")
        return ensure_end_punct(cap_first(s.strip())), notes
    freq = Counter(w.lower() for w in words(text) if w.lower() not in STOPWORDS and len(w) > 2)
    top = max(freq.values()) if freq else 1
    scores = []
    for i, s in enumerate(sents):
        ws = [w.lower() for w in words(s)]
        content = [w for w in ws if w in freq]
        score = sum(freq[w] / top for w in content) / (len(ws) ** 0.5 + 1)
        score += 0.35 if i == 0 else (0.1 if i == len(sents) - 1 else 0)
        score += 0.15 * sum(1 for w in ws if w in _CUES)
        if re.search(r"\d", s):
            score += 0.1
        scores.append(score)
    k = {"short": 1, "medium": 3, "long": 5}[length]
    k = max(1, min(k, (len(sents) + 1) // 2 if length != "long" else len(sents) - 1, len(sents)))
    order = sorted(range(len(sents)), key=lambda i: -scores[i])
    if seed and len(order) > k:   # variation: swap one borderline sentence
        j = k - 1 if k > 1 else 0
        cand = order[k] if rng.random() < 0.6 else order[j]
        chosen = sorted(set(order[:k - 1] + [cand])) if k > 1 else [cand if rng.random() < 0.5 else order[0]]
    else:
        chosen = sorted(order[:k])
    picked = [ensure_end_punct(re.sub(r"^(?:also|and|so|but|however),?\s+", "", sents[i], flags=re.I))
              for i in chosen]
    picked = [cap_first(p) for p in picked]
    style = 0 if seed == 0 else seed % 3
    if style == 1 or (length == "long" and seed == 0):
        out = "Key points:\n" + "\n".join(f"- {p}" for p in picked)
    elif style == 2:
        out = "TL;DR: " + picked[0] + ("\n" + "\n".join(f"- {p}" for p in picked[1:]) if len(picked) > 1 else "")
    else:
        lead = _pick(["", "In short, ", "Overall, ", "Summary: "], rng, seed)
        body = " ".join(picked)
        out = lead + (body[0].lower() + body[1:] if lead and body[:2] != "I " else body)
    notes.append(f"Extractive summary: kept {len(chosen)} of {len(sents)} sentences.")
    return out, notes


# ============================================================
# Purpose detection + expansion / reply / email
# ============================================================

PURPOSES = {
    "follow_up": r"\b(?:follow(?:ing)?[- ]up|any update|status of|reminder about|haven't heard|have not heard)\b",
    "leave": r"\b(?:leave|absent|absence|day off|sick|unwell|not be able to attend|can't attend|cannot attend)\b",
    "internship": r"\b(?:internship|intern|apply|application|position|role|opening|resume|cv)\b",
    "extension": r"\b(?:extension|extend|more time|deadline|late submission)\b",
    "meeting": r"\b(?:meeting|meet|call|discuss|catch up|schedule|appointment|sync)\b",
    "apology": r"\b(?:sorry|apolog|my bad|mistake)\b",
    "thanks": r"\b(?:thank|grateful|appreciate)\b",
    "complaint": r"\b(?:complain|refund|broken|damaged|not working|defective|wrong item|poor service|issue with)\b",
    "request": r"\b(?:request|could you|can you|please|need|would like|want)\b",
    "invitation": r"\b(?:invite|party|join us|celebrat|wedding|function|event)\b",
}


def detect_purpose(text: str) -> str:
    low = text.lower()
    for name, pat in PURPOSES.items():
        if re.search(pat, low):
            return name
    return "general"


SUBJECTS = {
    "leave": ["Leave Application", "Request for Leave", "Leave Request", "Application for Leave of Absence"],
    "internship": ["Application for Internship", "Internship Application", "Interest in Internship Opportunity",
                   "Internship Application: {topic}"],
    "extension": ["Request for Deadline Extension", "Extension Request", "Request for Additional Time",
                  "Deadline Extension Request: {topic}"],
    "meeting": ["Meeting Request", "Request to Schedule a Meeting", "Scheduling a Quick Meeting",
                "Meeting about {topic}"],
    "apology": ["Apology", "My Apologies", "Sincere Apologies", "Apology regarding {topic}"],
    "thanks": ["Thank You", "Thank You for Your Support", "With Gratitude", "Thanks for {topic}"],
    "complaint": ["Complaint Regarding {topic}", "Issue with {topic}", "Request for Resolution", "Service Complaint"],
    "follow_up": ["Following Up", "Follow-up on {topic}", "Quick Follow-up", "Checking In"],
    "request": ["Request regarding {topic}", "Request for Assistance", "Quick Request", "A Small Request"],
    "invitation": ["Invitation", "You're Invited!", "Join Us", "Invitation: {topic}"],
    "general": ["Regarding {topic}", "{topic}", "Quick Note", "Update on {topic}"],
}
PURPOSE_OPENINGS = {
    "leave": ["I am writing to request leave", "I would like to request leave",
              "I am writing to inform you that I will need to take leave", "Kindly grant me leave"],
    "internship": ["I am writing to express my interest in an internship opportunity",
                   "I would like to apply for an internship", "I am keen to apply for an internship position",
                   "I am reaching out to explore internship opportunities"],
    "extension": ["I am writing to request a short extension", "I would like to request a little more time",
                  "I am reaching out to ask whether an extension would be possible",
                  "Could I please request an extension"],
    "meeting": ["I would like to schedule a meeting", "Could we set up a short meeting",
                "I am reaching out to arrange a meeting", "I'd love to find time to meet"],
    "apology": ["I sincerely apologise", "Please accept my apologies", "I am sorry", "I want to apologise"],
    "thanks": ["Thank you so much", "I am truly grateful", "I wanted to say thank you",
               "I really appreciate your help"],
    "complaint": ["I am writing to raise a concern", "I would like to report an issue",
                  "I am writing about a problem I have experienced", "I need to bring an issue to your attention"],
    "follow_up": ["I am following up on my earlier message", "I wanted to follow up",
                  "I am checking in regarding", "Just following up"],
    "request": ["I am writing with a request", "I would like to request your help",
                "I am reaching out with a small request", "Could you please help me"],
    "invitation": ["I am delighted to invite you", "We would love for you to join us",
                   "You are warmly invited", "It would be wonderful to have you join us"],
    "general": ["I am writing regarding", "I wanted to reach out about", "This is regarding",
                "I am getting in touch about"],
}
ELABORATIONS = {
    "leave": ["I will make sure all pending work is completed or handed over before I leave.",
              "I will remain reachable on my phone for anything urgent.",
              "I will catch up on anything I miss as soon as I return.",
              "I can share supporting documents if required."],
    "internship": ["I have attached my resume for your reference.",
                   "I am eager to learn and contribute to your team's work.",
                   "My coursework and projects have prepared me well for this role.",
                   "I would welcome the chance to discuss how I can contribute."],
    "extension": ["I have completed a significant part of the work and want to submit something of good quality.",
                  "I can share my current progress if that would help.",
                  "I understand the importance of deadlines and will not let this happen again.",
                  "A short extension would allow me to finish it properly."],
    "meeting": ["Please let me know a time that works best for you.",
                "I am flexible and can adjust to your schedule.",
                "I will share a short agenda beforehand so we can make the most of the time.",
                "A 20-minute slot should be enough."],
    "apology": ["I understand the inconvenience this has caused.",
                "I am taking steps to make sure it does not happen again.",
                "Please let me know how I can make this right.",
                "Thank you for your patience and understanding."],
    "thanks": ["Your support has made a real difference.",
               "I truly appreciate the time and effort you put in.",
               "It means a lot to me.",
               "I look forward to working with you again."],
    "complaint": ["I would appreciate a quick resolution, such as a replacement or refund.",
                  "I have kept all the relevant details and can share them if needed.",
                  "I hope this can be resolved soon.",
                  "Please let me know the next steps."],
    "follow_up": ["I understand you may be busy, so I wanted to gently check in.",
                  "Please let me know if you need any further information from me.",
                  "Any update would be greatly appreciated.",
                  "I am happy to discuss this further if needed."],
    "request": ["I would be grateful for any help you can offer.",
                "Please let me know if you need any more details.",
                "I understand if this takes some time.",
                "Thank you in advance for your help."],
    "invitation": ["It would mean a lot to have you there.", "Please let me know if you can make it.",
                   "More details will follow soon.", "Feel free to bring a friend along."],
    "general": ["Please let me know if you have any questions.", "I am happy to provide more details.",
                "Thank you for taking the time to read this.", "I look forward to hearing from you."],
}
SIGNOFFS = {
    "formal": ["Yours sincerely,", "Sincerely,", "Respectfully,", "Yours faithfully,"],
    "professional": ["Best regards,", "Kind regards,", "Regards,", "Thanks and regards,"],
    "polite": ["Warm regards,", "Kind regards,", "Thank you,", "With thanks,"],
    "friendly": ["Cheers,", "Thanks!", "Best,", "Talk soon,"],
    "casual": ["Cheers,", "Thanks!", "-", "Later,"],
    "confident": ["Best,", "Regards,", "Thanks,", "Best regards,"],
    "empathetic": ["Warm regards,", "With care,", "Kind regards,", "Best wishes,"],
    "concise": ["Thanks,", "Regards,", "Best,", "Thanks,"],
    "neutral": ["Regards,", "Best regards,", "Thanks,", "Kind regards,"],
}


def greeting(recipient: str, tone: str, rng, seed) -> str:
    name = recipient.strip()
    if tone == "formal":
        opts = [f"Dear {name}," if name else "Dear Sir/Madam,",
                f"Respected {name}," if name else "Respected Sir/Madam,"]
    elif tone in ("friendly", "casual"):
        opts = [f"Hi {name}," if name else "Hi,", f"Hey {name}," if name else "Hey there,",
                f"Hello {name}!" if name else "Hello!"]
    else:
        opts = [f"Dear {name}," if name else "Dear Sir/Madam,", f"Hello {name}," if name else "Hello,",
                f"Hi {name}," if name else "Hi,"]
    return _pick(opts, rng, seed)


def topic_of(text: str) -> str:
    """A short topic phrase for subject lines, built from the most frequent content words."""
    ws = [w for w in words(text) if w.lower() not in STOPWORDS and len(w) > 3]
    if not ws:
        return "My Request"
    counts = Counter(w.lower() for w in ws)
    firsts = []
    for w in ws:
        if w.lower() not in [f.lower() for f in firsts] and counts[w.lower()] >= 1:
            firsts.append(w)
        if len(firsts) == 3:
            break
    picked = sorted(firsts, key=lambda w: (-counts[w.lower()], ws.index(w)))[:2]
    picked = sorted(picked, key=ws.index)
    return " ".join(p if p.isupper() else p.capitalize() for p in picked)


_VERBISH = re.compile(r"\b(?:is|are|was|were|am|be|been|will|would|can|could|should|shall|may|might|must|have|has|"
                      r"had|do|does|did|need|needs|want|wants|please|let|go|going|come|coming|get|got|make|send|"
                      r"share|call|meet|submit|pay|attend|join|complete|finish|take|give|bring|book|schedule|"
                      r"\w+ed|\w+ing)\b", re.I)
_PURPOSE_KEYWORD = {"meeting": r"\b(?:meeting|meet|call|sync|discussion)\b", "leave": r"\bleave\b",
                    "extension": r"\bextension\b"}
_FRAGMENT_LEADS = {
    "meeting": "I would like to schedule a meeting", "leave": "I would like to request leave",
    "extension": "I would like to request an extension",
}


_ING_NOUNS = {"meeting", "morning", "evening", "wedding", "building", "booking", "training", "painting", "clothing",
              "nothing", "something", "anything", "everything", "thing", "things", "ring", "king", "spring",
              "string", "ceiling", "feeling", "housing", "parking", "funding", "pudding", "outing", "offering",
              "setting", "settings", "recording", "reading", "writing", "opening", "hearing", "briefing",
              "screening", "warning", "timing", "pricing", "marketing", "engineering", "rating", "listing"}
_FAMILY = r"(?:sister|brother|mother|father|mom|mum|dad|cousin|friend|uncle|aunt|grandmother|grandfather|family|son|daughter)"


def _has_verb(text: str) -> bool:
    for m in _VERBISH.finditer(text):
        if m.group(0).lower() not in _ING_NOUNS:
            return True
    return False


def fragment_to_sentence(fragment: str, purpose: str) -> str:
    """'meeting tomorrow 5pm about project demo' -> 'I would like to schedule a meeting tomorrow at 5 pm about the project demo.'"""
    f = fragment.strip().rstrip(".")
    if _has_verb(f):
        return f
    f = re.sub(rf"^({_FAMILY}(?:'s)?)\b", lambda m: "my " + m.group(1).lower(), f, flags=re.I)
    f = re.sub(r"(?<!\bat )(?<!\bby )(?<!\bfrom )(?<!\btill )(?<!\buntil )\b(\d{1,2}(?::\d{2})?)\s?(am|pm)\b",
               r"at \1 \2", f, flags=re.I)
    f = re.sub(r"\babout (?!the |a |an |my |our |your )(\w)", r"about the \1", f)
    key = _PURPOSE_KEYWORD.get(purpose)
    if key and re.search(key, f, re.I):
        rest = re.sub(key, "", f, count=1, flags=re.I).strip(" ,")
        return f"{_FRAGMENT_LEADS[purpose]} {rest}".strip()
    if purpose in ("leave", "extension", "apology") and len(f.split()) <= 6:
        return f"This is because of {f[0].lower() + f[1:] if not f[:2].isupper() else f}".replace("of my my", "of my")
    return f


def points_to_sentences(text: str, purpose: str = "general") -> list[str]:
    """Turn notes / bullet fragments into full sentences."""
    out = []
    for line in re.split(r"\n+", text.strip()):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        for s in split_sentences(line) or [line]:
            s = s.strip()
            if not s:
                continue
            s = fragment_to_sentence(s, purpose)
            if re.match(r"^[A-Za-z]+ing\b", s) and s.split()[0].lower() not in _ING_NOUNS:
                s = "I am " + s[0].lower() + s[1:]
            if not re.match(r"^(?:I|We|You|They|He|She|It|This|That|There|Please|Kindly|My|Our|The|A|An)\b", s, re.I) \
                    and re.match(r"^(?:need|want|will|would|can|could|have|had|am|was|request|require|missed|"
                                 r"completed|finished|attached|sent|got|feel|felt|plan|hope)\b", s, re.I):
                s = "I " + s[0].lower() + s[1:]
            out.append(ensure_end_punct(cap_first(s)))
    return out
