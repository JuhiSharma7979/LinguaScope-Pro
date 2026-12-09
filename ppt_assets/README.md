# Slide-ready images

PNG, high resolution, large text. Every number comes from the project's own scripts.
Suggested slide order:


## 02_architecture

- `01_system_architecture.png` - System architecture

## 03_dataset

- `dataset_overview.png` - Dataset before vs after
- `dataset_sources.png` - Data sources
- `dataset_balance.png` - Class balance
- `dataset_composition.png` - Dataset composition
- `02_data_pipeline.png` - Data pipeline
- `label_merges.png` - Label policy
- `dataset_codeswitch.png` - Real code-switched corpora
- `dataset_families_part1.png` - Language families

## 04_method

- `03_detection_and_codemix_flow.png` - Detection and code-switch flow
- `04_translation_flow.png` - Translation flow
- `05_evaluation_pipeline.png` - Evaluation pipeline
- `06_methodology_pipeline.png` - Complete methodology pipeline (Section 4 of the paper)

## 05_language_id_results

- `scorecard.png` - Scorecard vs 94%
- `accuracy_by_length.png` - By length
- `selective_prediction.png` - Answer only when sure
- `accuracy_by_domain.png` - By domain
- `accuracy_by_script.png` - By script
- `confidence_tradeoff.png` - Confidence trade-off
- `f1_all_languages.png` - F1 of every language
- `weakest_languages.png` - Weakest languages
- `top_confusions.png` - Top confusions
- `confusion_matrix.png` - Confusion matrix

## 06_model_comparison

- `model_families.png` - SVM vs FastText vs Transformer
- `model_families.png` - Accuracy vs speed chart
- `comparison_detectors.png` - Other detectors

## 07_regional_and_portuguese_spanish

- `regional_languages.png` - Hindi, Bhojpuri, Magahi, Maithili
- `regional_confusion.png` - Regional confusions
- `portuguese_spanish.png` - Portuguese and Spanish

## 08_code_switching_and_hinglish

- `codemix_improvement.png` - Code-mix detection before/after
- `codemix_sentence_supervised.png` - Sentence-level (supervised)
- `codemix_sentence_by_corpus.png` - Per corpus
- `codemix_by_mix_level_supervised.png` - By mix level
- `codemix_word_adapted.png` - Word tagging (adapted)
- `codemix_word_level.png` - Word tagging, pair not given
- `hinglish_real_test.png` - Real Hinglish test
- `hinglish_plain_lid.png` - Plain language ID on Hinglish
- `hinglish_benchmark.png` - Daily Hinglish messages

## 09_translation

- `translation_phrase_lookup.png` - Stored-phrase lookup
- `translation_threshold.png` - Unseen sentences: coverage vs quality
- `translation_direction.png` - By direction
- `translation_tradeoff.png` - Trade-off chart

## 10_per_language

- `per_language_part1.png` - Per-language part 1
- `per_language_part2.png` - Per-language part 2
- `per_language_part3.png` - Per-language part 3
- `per_language_part4.png` - Per-language part 4

CSV versions of every table are in `outputs/tables/`.

Note: the scorecard slide marks which measures are below 94%. Keeping them visible is stronger than hiding them.
## 11_ml_analysis

- `ml_confidence_intervals.png` - Bootstrap confidence intervals + McNemar test
- `learning_curve.png` - Learning curve
- `ml_learning_curve.png` - Learning curve table
- `ml_hyperparameters.png` - Hyper-parameter sensitivity
- `ml_top_ngrams.png` - What the model learned (top n-grams)
- `ml_error_analysis.png` - Error analysis
