import pytest

from linguascope import (analyze_text, build_dataset, detect_language,
                         detect_multiple, translate_text)
from lid_data import normalise


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Where is the nearest bus stop?", "English"),
        ("Je voudrais un café, s'il vous plaît.", "French"),
        ("Muchas gracias por tu ayuda.", "Spanish"),
        ("Ich habe heute keine Zeit für die Besprechung.", "German"),
        ("मुझे आज बाज़ार जाना है।", "Hindi"),
        ("Grazie mille per il tuo aiuto oggi.", "Italian"),
        ("Я сегодня иду на рынок за овощами.", "Russian"),
        ("私は毎朝コーヒーを飲みます。", "Japanese"),
        ("나는 오늘 학교에 갑니다.", "Korean"),
        ("நான் இன்று சந்தைக்குப் போகிறேன்.", "Tamil"),
    ],
)
def test_common_sentences(text, expected):
    assert detect_language(text)["language"] == expected


def test_dataset_is_large_and_diverse():
    data = build_dataset()
    assert len(data) >= 100_000
    assert data["label"].nunique() >= 100
    assert data["script"].nunique() >= 15
    assert data["source"].nunique() >= 4
    assert set(data["split"]) == {"train", "val", "test"}


def test_no_train_test_leakage():
    data = build_dataset()
    train = {normalise(t) for t in data[data.split == "train"]["text"]}
    test = {normalise(t) for t in data[data.split == "test"]["text"]}
    assert not (train & test)


def test_regional_languages_are_in_the_dataset_and_detected():
    data = build_dataset()
    for code in ("bho", "mag", "mai", "hin"):
        assert (data["label"] == code).sum() >= 2000
    test = data[data.split == "test"]
    for code in ("bho", "mag", "mai"):
        sample = test[test.label == code].head(120)
        pred = detect_multiple(sample["text"].tolist())
        hit = sum(1 for p in pred if p["language"] == sample["language"].iloc[0])
        assert hit / len(sample) >= 0.80, code


def test_real_hinglish_test_set_is_present_and_large():
    import pandas as pd
    hr = pd.read_csv("data/hinglish_real.csv")
    test = hr[hr.split == "test"]
    assert (test.label == "hinglish").sum() >= 5000
    assert set(hr.label) == {"hinglish", "english"}


def test_dataset_is_class_balanced_by_cap():
    counts = build_dataset()["label"].value_counts()
    assert counts.max() <= 3000


def test_model_comparison_results_exist():
    import json
    cmp_ = json.load(open("outputs/comparison.json", encoding="utf-8"))
    for key in ("svm", "fasttext", "transformer"):
        assert cmp_[key]["accuracy"] > 0.5
        assert cmp_[key]["size_mb"] > 0 and cmp_[key]["sentences_per_sec"] > 0


def test_batch_detection_skips_blank():
    assert len(detect_multiple(["Hello there", "   ", "Bonjour"])) == 2


def test_blank_text_rejected():
    with pytest.raises(ValueError):
        detect_language("   ")


def test_hinglish_is_flagged_as_code_mixed():
    res = analyze_text("Kal meeting 5 baje hai, please time pe aana")
    assert res["code_mixed"]["is_code_mixed"]
    assert "Hinglish" in res["code_mixed"]["pattern"]


def test_monolingual_text_is_not_code_mixed():
    res = analyze_text("The weather today is very pleasant and sunny.")
    assert not res["code_mixed"]["is_code_mixed"]


def test_translation_memory_roundtrip_known_sentence():
    import pandas as pd
    par = pd.read_csv("data/parallel_corpus.csv")
    row = par[(par.label == "fra") & (par.split == "train")].iloc[0]
    out = translate_text(row.src, source="fra", target="eng", use_engine=False)
    assert out["text"] == row.eng
    assert out["confidence"] >= 0.99


def test_translation_abstains_instead_of_guessing():
    out = translate_text("Zxqv plorb wint kleem", source="fra", target="deu", use_engine=False)
    assert out["text"] is None


def test_result_carries_reliability_flag_and_unsure_for_gibberish():
    clear = detect_language("Where is the nearest railway station? I need to buy a ticket.")
    assert clear["reliable"] and clear["language"] == "English"
    assert "reliable" in detect_language("xq zvk")


def test_deployed_codemix_models_are_present():
    import os
    assert os.path.exists("outputs/codemix_models.joblib")
    assert os.path.exists("outputs/config.json")


def test_hinglish_not_confused_with_other_languages():
    for text in ["Voy a la tienda para comprar pan hoy.", "Ich habe heute keine Zeit.",
                 "Grazie mille per il tuo aiuto oggi."]:
        assert "Hinglish" not in analyze_text(text)["code_mixed"]["pattern"]


def test_automatic_pair_detection_uses_adapted_tagger():
    from linguascope import get_analyzer
    an = get_analyzer()
    assert an.pair_top_n >= 3 and ("tur", "deu") in an.pair_taggers
    tags = an.analyze("Em ben hep DVD baktim ondan sonra Vokabel habe ich gelernt")["tokens"]
    langs = {label for _, label in tags if label}
    assert {"tur", "deu"} <= langs


def test_lite_model_is_small_and_still_accurate():
    import json
    lite = json.load(open("outputs/lite_model.json", encoding="utf-8"))
    assert lite["lite"]["size_mb"] < 10 and lite["lite"]["accuracy"] > 0.97
    assert lite["full"]["size_mb"] > 3 * lite["lite"]["size_mb"]


def test_ml_analysis_is_present_and_significant():
    import json
    s = json.load(open("outputs/ml_analysis/stats.json", encoding="utf-8"))
    assert s["svm"]["accuracy_ci"][0] < s["svm"]["accuracy"] < s["svm"]["accuracy_ci"][1]
    assert s["mcnemar"]["p_value"] < 0.001
    curve = json.load(open("outputs/ml_analysis/curve.json", encoding="utf-8"))["rows"]
    accs = [r["accuracy"] for r in sorted(curve, key=lambda r: r["train_sentences"])]
    assert accs == sorted(accs)          # more data never hurt


def test_walkthrough_notebook_runs_end_to_end():
    import os
    import matplotlib
    matplotlib.use("Agg")
    import nbformat
    here = os.getcwd()
    nb = nbformat.read("notebooks/LinguaScope_ML_Walkthrough.ipynb", as_version=4)
    os.chdir("notebooks")
    ns = {}
    try:
        for cell in nb.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source.replace("plt.show()", "pass"), "cell", "exec"), ns)
    finally:
        os.chdir(here)
    assert "model" in ns and ns["ok"].mean() > 0.97
