# Spam SMS Detector

A cross-platform SMS text classification app built with **Python,
BeeWare (Toga), and Machine Learning**. Users can enter an SMS message
and check whether the model classifies it as **SPAM** or **HAM (NOT
SPAM)**. The app also displays the corresponding prediction probability.

> **Important:** The current Toga interface accepts a message typed or
> pasted by the user. The supplied application code does not read the
> device's SMS inbox, intercept incoming messages, or automatically
> block messages.

## Features

-   Simple BeeWare/Toga graphical interface.
-   Multiline text field for entering an SMS message.
-   One-tap **Check SMS** action.
-   Spam / Ham classification with a probability score.
-   Empty-input validation.
-   Local prediction using an exported JSON model.
-   Prediction module implemented with Python standard-library
    components, so the deployed prediction path does not require
    scikit-learn.

## How It Works

1.  The user enters an SMS message.
2.  The predictor normalizes the text, tokenizes it, removes configured
    stop words, and creates word n-gram features.
3.  The features are converted into TF-IDF values using the vocabulary
    and IDF values stored in `spam_model.json`.
4.  A Logistic Regression decision score is calculated and passed
    through a sigmoid function.
5.  The app displays **SPAM** or **HAM (NOT SPAM)** and the
    corresponding probability.

### Machine Learning Pipeline

``` text
SMS message
    |
    v
Text normalization and tokenization
    |
    v
Stop-word removal and n-gram creation
    |
    v
TF-IDF feature calculation
    |
    v
Logistic Regression classification
    |
    v
SPAM / HAM + probability
```

## Technology Stack

  Component                  Technology
  -------------------------- --------------------------------------
  Application framework      BeeWare / Toga
  Programming language       Python
  Text processing            Tokenization, normalization, n-grams
  Feature extraction         TF-IDF
  Classification algorithm   Logistic Regression
  Model export format        JSON

## Project Files

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `app.py`                            Toga application interface and SMS
                                      submission handler

  `spam_predictor.py`                 Loads the JSON model and performs
                                      text preprocessing, TF-IDF scoring,
                                      and prediction

  `spam_model.json`                   Exported vocabulary, IDF values,
                                      Logistic Regression coefficients,
                                      intercept, class labels, and
                                      vectorizer settings

  `export_model.py`                   Exports the trained scikit-learn
                                      model and TF-IDF configuration to
                                      `spam_model.json`

  `Spam_SMS_Detector_Report.pdf`      Project report describing the
                                      methodology, implementation,
                                      evaluation, and future scope
  -----------------------------------------------------------------------

**Model file placement:** Keep `spam_model.json` alongside
`spam_predictor.py` in the application package. The predictor loads the
JSON file relative to its own location.

## Model and Dataset

The project report describes a supervised binary classifier trained on
the SMS Spam Collection dataset:

-   Total messages: **5,574**
-   Ham messages: **4,827**
-   Spam messages: **747**
-   Feature extraction: **TF-IDF**
-   Classifier: **Logistic Regression**
-   Evaluation split: **80% training / 20% testing**

### Reported Evaluation Results

The project report records the following results on a held-out test set:

  Metric             Reported result
  ---------------- -----------------
  Accuracy                    97.94%
  Spam precision               89.9%
  Spam recall                  95.3%
  Spam F1-score                92.5%

These are the results reported for the trained model in the project
report; they are not a guarantee that every new message will be
classified correctly.

## Setup and Running

This repository snapshot contains the application and model files listed
above. A complete BeeWare project configuration (for example,
`pyproject.toml` and Briefcase packaging settings) was not included with
the supplied files. To build and run the app:

1.  Install Python and the BeeWare development tools.
2.  Create or open a BeeWare/Briefcase application project.
3.  Place `app.py`, `spam_predictor.py`, and `spam_model.json` in the
    same Python application package. Preserve the package-relative
    import in `app.py`.
4.  Ensure the app package declares **Toga** as a dependency and
    includes `spam_model.json` as an application resource.
5.  Configure the application entry point to use the `main()` function
    in `app.py`.
6.  Run and test the app using the commands and platform configuration
    generated by your BeeWare project.

For platform-specific build instructions, follow the official [BeeWare
tutorial](https://docs.beeware.org/).

## Usage

1.  Launch the application.
2.  Enter or paste an SMS message in the text area.
3.  Select **Check SMS**.
4.  Read the predicted category and its probability.

If the input is empty or contains only whitespace, the app asks you to
enter an SMS message.

## Limitations

-   The model is trained and evaluated on English-language SMS messages.
-   The current interface requires the user to enter or paste a message.
-   The app does not currently scan the SMS inbox, monitor incoming
    messages, or block spam automatically.
-   A prediction is a model estimate, not proof that a message is safe
    or fraudulent. Be careful with unexpected links, payment requests,
    and requests for personal information.

## Future Improvements

Potential extensions identified for this project include:

-   Multilingual SMS classification.
-   Retraining with newer and more diverse spam examples.
-   Comparing Logistic Regression with other classification algorithms.
-   Adding a feedback mechanism for incorrect predictions.
-   Exploring real-time, on-device SMS filtering where supported by the
    target platform and its permissions.

## Contributing

Suggestions and improvements are welcome. Open an issue to discuss a
proposed change before submitting a pull request.

## License

No license file was included with the supplied project files. Add a
`LICENSE` file and update this section if you intend to distribute the
project as open source.
