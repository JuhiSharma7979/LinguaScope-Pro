"""Single source of truth for the app's page structure (used by app.py and the home page)."""

SECTIONS = {
    "Everyday": [
        ("pages/21_Language_Converter.py", "Translator", "translate",
         "Whole sentences between 90+ languages; Hinglish understood."),
        ("pages/19_Message_Intelligence.py", "Message Intelligence", "sms",
         "OTPs, deadlines, amounts, tasks, scam check and replies from any message."),
        ("pages/11_Daily_Writing_Assistant.py", "Writing Assistant", "edit_note",
         "Rewrite, polish, summarize, expand, reply or write an email in any tone."),
        ("pages/9_Sentiment_Analysis.py", "Sentiment", "mood",
         "Positive, negative, neutral or mixed, with the words that decided it."),
        ("pages/20_Scam_Shield.py", "Scam Shield", "shield", "Risk score and reasons for suspicious messages and links."),
    ],
    "Language lab": [
        ("pages/24_Language_Lab.py", "Language Lab", "science", "Line-by-line detection, scripts, statistics, comparison."),
        ("pages/22_Code_Switch_Analyzer.py", "Code-Switch Analyzer", "call_split", "The language of every word."),
        ("pages/1_Batch_and_Chat.py", "Batch Detection", "table_rows", "Detect languages for a whole CSV."),
        ("pages/2_Text_Statistics.py", "Text Statistics", "bar_chart", "Characters, words and sentences."),
        ("pages/7_Script_Explorer.py", "Script Explorer", "font_download", "Unicode scripts inside any text."),
        ("pages/6_Language_Family_Explorer.py", "Language Families", "account_tree", "How the 106 languages relate."),
        ("pages/3_Phrasebook.py", "Phrasebook", "menu_book", "Everyday phrases in many languages."),
        ("pages/4_Language_Game.py", "Language Game", "sports_esports", "Guess the language."),
    ],
    "Life and study": [
        ("pages/18_LifeLens.py", "LifeLens", "lightbulb", "Decide what to do first."),
        ("pages/17_LifeBoard.py", "LifeBoard", "dashboard", "Tasks and habits at a glance."),
        ("pages/16_LinguaLife_Dashboard.py", "Daily Dashboard", "today", "Mood, energy and goals."),
        ("pages/13_Daily_Planner.py", "Daily Planner", "event_note", "Plan your day."),
        ("pages/14_Expense_Tracker.py", "Expense Tracker", "payments", "Spending and budgets."),
        ("pages/12_Study_Companion.py", "Study Companion", "school", "Flashcards, quizzes, vocabulary."),
        ("pages/8_Study_Notes.py", "Study Notes", "sticky_note_2", "Notes for each subject."),
        ("pages/15_Personal_Knowledge_Notebook.py", "Knowledge Notebook", "book", "Your own searchable notes."),
        ("pages/10_Smart_Text_Toolkit.py", "Smart Text Toolkit", "build", "Summaries, keywords, cleanup."),
    ],
    "Research": [
        ("pages/23_Results_Dashboard.py", "Results Dashboard", "monitoring", "Measured accuracy, tables and charts."),
        ("pages/5_Analysis.py", "Model Analysis", "analytics", "Inside the language-ID model."),
    ],
}
HOME = ("pages/0_Home.py", "Home", "home")
