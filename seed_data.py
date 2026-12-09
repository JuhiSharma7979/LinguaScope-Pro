"""
Original hand-written seed sentences from the first LinguaScope prototype
(8 languages).  They are kept as one extra, daily-life source.
"""

LANGUAGE_SAMPLES = {
    "English": [
        "Hello, how are you?",
        "I am going to school today.",
        "This is a beautiful day.",
        "I like learning new things.",
        "What are you doing?",
        "The weather is very nice today.",
        "I am studying computer science.",
        "Please help me with this problem.",
        "Where are you going?",
        "I love reading books.",
        "This project is very interesting.",
        "Have a nice day.",
    ],

    "French": [
        "Bonjour, comment allez-vous?",
        "Je vais à l'école aujourd'hui.",
        "C'est une belle journée.",
        "J'aime apprendre de nouvelles choses.",
        "Que faites-vous?",
        "Il fait très beau aujourd'hui.",
        "J'étudie l'informatique.",
        "Pouvez-vous m'aider avec ce problème?",
        "Où allez-vous?",
        "J'aime lire des livres.",
        "Ce projet est très intéressant.",
        "Bonne journée.",
    ],

    "Spanish": [
        "Hola, ¿cómo estás?",
        "Voy a la escuela hoy.",
        "Es un día hermoso.",
        "Me gusta aprender cosas nuevas.",
        "¿Qué estás haciendo?",
        "El clima es muy agradable hoy.",
        "Estoy estudiando informática.",
        "Por favor ayúdame con este problema.",
        "¿Adónde vas?",
        "Me gusta leer libros.",
        "Este proyecto es muy interesante.",
        "Que tengas un buen día.",
    ],

    "German": [
        "Hallo, wie geht es dir?",
        "Ich gehe heute zur Schule.",
        "Das ist ein schöner Tag.",
        "Ich lerne gerne neue Dinge.",
        "Was machst du?",
        "Das Wetter ist heute sehr schön.",
        "Ich studiere Informatik.",
        "Bitte helfen Sie mir bei diesem Problem.",
        "Wohin gehst du?",
        "Ich lese gerne Bücher.",
        "Dieses Projekt ist sehr interessant.",
        "Einen schönen Tag noch.",
    ],

    "Italian": [
        "Ciao, come stai?",
        "Oggi vado a scuola.",
        "È una bella giornata.",
        "Mi piace imparare cose nuove.",
        "Cosa stai facendo?",
        "Il tempo è molto bello oggi.",
        "Studio informatica.",
        "Per favore aiutami con questo problema.",
        "Dove stai andando?",
        "Mi piace leggere libri.",
        "Questo progetto è molto interessante.",
        "Buona giornata.",
    ],

    "Portuguese": [
        "Olá, como você está?",
        "Eu vou para a escola hoje.",
        "Este é um dia bonito.",
        "Gosto de aprender coisas novas.",
        "O que você está fazendo?",
        "O tempo está muito bom hoje.",
        "Eu estudo informática.",
        "Por favor, ajude-me com este problema.",
        "Onde você está indo?",
        "Eu gosto de ler livros.",
        "Este projeto é muito interessante.",
        "Tenha um bom dia.",
    ],

    "Dutch": [
        "Hallo, hoe gaat het met je?",
        "Ik ga vandaag naar school.",
        "Het is een mooie dag.",
        "Ik leer graag nieuwe dingen.",
        "Wat ben je aan het doen?",
        "Het weer is vandaag erg mooi.",
        "Ik studeer informatica.",
        "Help me alstublieft met dit probleem.",
        "Waar ga je heen?",
        "Ik lees graag boeken.",
        "Dit project is erg interessant.",
        "Een fijne dag gewenst.",
    ],

    "Hindi": [
        "नमस्ते, आप कैसे हैं?",
        "मैं आज स्कूल जा रहा हूँ।",
        "यह एक सुंदर दिन है।",
        "मुझे नई चीजें सीखना पसंद है।",
        "आप क्या कर रहे हैं?",
        "आज मौसम बहुत अच्छा है।",
        "मैं कंप्यूटर विज्ञान पढ़ रहा हूँ।",
        "कृपया इस समस्या में मेरी मदद करें।",
        "आप कहाँ जा रहे हैं?",
        "मुझे किताबें पढ़ना पसंद है।",
        "यह परियोजना बहुत रोचक है।",
        "आपका दिन शुभ हो।",
    ],
}


from language_data_extra import EXTRA_SAMPLES

for _language, _extra in EXTRA_SAMPLES.items():
    LANGUAGE_SAMPLES.setdefault(_language, [])
    LANGUAGE_SAMPLES[_language] = list(
        dict.fromkeys(LANGUAGE_SAMPLES[_language] + _extra)
    )
