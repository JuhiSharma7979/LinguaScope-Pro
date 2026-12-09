
# LinguaScope Sentiment Analysis Model

## Purpose
Predict whether a text expresses positive or negative sentiment.

## Method
- TF-IDF converts text into numerical features.
- Logistic Regression predicts a sentiment label.
- Explicit phrase detection handles selected common expressions.

## Training Data
The starter model uses a small, manually prepared dataset of
positive and negative example sentences.

## Input
An English sentence or short paragraph.

## Output
- Sentiment: Positive or Negative
- Model probability for the selected label
- Prediction method

## Limitations
This is a learning baseline, not a production-ready model.
It can make mistakes involving sarcasm, complex negation,
mixed emotions, unfamiliar vocabulary, and longer texts.

The explicit phrase detector covers selected expressions only.
It does not understand every grammatical construction.

## Future Improvements
- Use a larger labeled dataset.
- Evaluate on separate test data.
- Calculate accuracy, precision, recall, and F1-score.
- Compare against a pretrained sentiment model.