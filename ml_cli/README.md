# Tweet sentiment CLI

This CLI loads the selected classical model exported by `Sentiment-Analysis.ipynb`. The notebook exports the fitted pipeline and selected preprocessing setting to:

```text
ml_cli/sentiment_model.joblib
```

The notebook defines tweet cleanup and tokenization inline for training. `preprocessing.py` mirrors those steps for CLI inference and provides the importable sklearn helpers used by the exported model. It applies the stopword and lemmatization settings stored with the model.

## Prepare the model

The trained model is included, so you can use the CLI without running the notebook. It requires scikit-learn, joblib, Emoji, and NLTK in the `.venv313` environment. Download the NLTK data once:

```powershell
.\.venv313\Scripts\python.exe -m nltk.downloader wordnet omw-1.4 averaged_perceptron_tagger_eng
```

To train the model again, run `Sentiment-Analysis.ipynb` with the project `.venv313` kernel through Section 8.5, after the final refit. The export cell replaces `sentiment_model.joblib`.

## Use it

From the project folder, pass a tweet for a single prediction:

```powershell
.\.venv313\Scripts\python.exe ml_cli\app.py "I am so happy about this!"
```

Run without a tweet to start an interactive session. Enter multiple tweets, use `/help` for commands, and `/exit` to quit:

```powershell
.\.venv313\Scripts\python.exe ml_cli\app.py
```
