# Tweet Sentiment Analysis

Classifies tweets as **negative**, **neutral** or **positive** using classical machine learning. The project compares three ways of turning text into features and four types of classifier, then packages the best model as a small command-line app.

## Results

The final model is a **Linear SVM on combined word and character TF-IDF features**.

| Split | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Training (in-sample) | 0.807 | 0.791 | 0.811 | 0.800 |
| Validation | 0.691 | 0.661 | 0.677 | 0.667 |
| **Test** | **0.635** | **0.625** | **0.639** | **0.631** |

Macro F1 is the main measure because it gives the three classes equal weight, even though they are not equally common.

Test results by class:

| Class | Precision | Recall | F1 | Tweets |
|---|---|---|---|---|
| Negative | 0.618 | 0.657 | 0.637 | 3,972 |
| Neutral | 0.673 | 0.618 | 0.645 | 5,937 |
| Positive | 0.584 | 0.642 | 0.612 | 2,375 |

### Model comparison

Best validation macro F1 for each type of feature and classifier:

| Features | Classifier | Validation macro F1 |
|---|---|---|
| **Word + character TF-IDF** | **Linear SVM** | **0.667** |
| Bag of words | Logistic Regression | 0.667 |
| TF-IDF | Logistic Regression | 0.666 |
| TF-IDF | Linear SVM | 0.660 |
| Bag of words | Linear SVM | 0.659 |
| Bag of words | Multinomial Naive Bayes | 0.615 |
| TF-IDF | Multinomial Naive Bayes | 0.610 |
| Word2Vec (averaged) | Linear SVM | 0.544 |
| Word2Vec (averaged) | Logistic Regression | 0.523 |
| Word2Vec (averaged) | Gaussian Naive Bayes | 0.462 |

The top three are almost tied. The Word2Vec models were not tuned.

## Dataset

The sentiment task from [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), which the notebook downloads automatically.

| Split | Tweets |
|---|---|
| Training | 45,615 |
| Validation | 2,000 |
| Test | 12,284 |

## Method

1. **Explore:** check class balance, tweet length and common words.
2. **Clean the data:** remove 32 duplicate or conflicting training tweets, and check that no tweet appears in more than one split.
3. **Preprocess:** remove links and mentions, expand contractions, turn emoji, emoticons and repeated punctuation into words, then lemmatize. Stopwords are kept because that scored slightly better.
4. **Compare baselines:** bag of words, TF-IDF and Word2Vec with several classifiers.
5. **Tune:** 60 random configurations for each of 7 pipelines, with stratified 3-fold cross-validation.
6. **Select and test:** choose the model by validation macro F1, retrain it on training and validation data, then evaluate it on the test set.

## Project structure

```text
.
├── Sentiment-Analysis.ipynb   # Full analysis, training and evaluation
├── ml_cli/
│   ├── app.py                 # Command-line app
│   ├── preprocessing.py       # Tweet cleaning and tokenization
│   └── sentiment_model.joblib # Trained model
└── requirements.txt
```

## How to run

### Set up

You need Python 3.13. These commands are for Windows PowerShell.

```powershell
git clone https://github.com/chen-nyy/tweet-sentiment-analysis.git
cd tweet-sentiment-analysis
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
```

### Try the app

The trained model is included, so you don't need to run the notebook first. Download the language data once, then run the app from the project folder:

```powershell
.\.venv313\Scripts\python.exe -m nltk.downloader wordnet omw-1.4 averaged_perceptron_tagger_eng
.\.venv313\Scripts\python.exe ml_cli\app.py "I am so happy about this!"
```

Leave out the tweet to start an interactive session.

### Train it yourself

Open `Sentiment-Analysis.ipynb`, select the `.venv313` kernel and run all the cells. This replaces the included model. The tuning step fits over 1,000 models, so it can take a while.

## Limitations

- About 36% of test tweets are misclassified (4,479 of 12,284).
- Accuracy drops from 0.807 on training data to 0.635 on the test set, so the model does not generalize as well as its training score suggests.
- The percentages shown in the app come from the model's decision scores. They are not calibrated probabilities.

## Author

[chen-nyy](https://github.com/chen-nyy)
