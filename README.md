# Spam Classifier (Naive Bayes from Scratch)

> Multinomial Naive Bayes text classifier implemented without machine-learning libraries.

## About

Tokenises messages, learns word probabilities per class with Laplace smoothing, and classifies new messages as spam or ham using log probabilities. Includes evaluation (accuracy, precision, recall, F1) and the words most associated with each class. A test cross-checks the predictions against scikit-learn's `MultinomialNB`.

## Features

- Naive Bayes written from scratch (about 50 lines)
- Laplace smoothing and log-probabilities to avoid underflow
- Precision / recall / F1 and confusion matrix
- Top spam and ham indicator words
- Works with the real UCI SMS Spam Collection via `--tsv`

## Tech stack

Python 3 (core uses only the standard library); scikit-learn only for an optional cross-check test

## Project structure

```text
spam-classifier-naive-bayes/
├── naive_bayes.py       # the classifier
├── data_gen.py          # synthetic dataset generator
├── evaluate.py          # train / test / report
├── tests/test_nb.py
└── results/results.txt
```

## How to run

```bash
python evaluate.py
# with the real SMS Spam Collection (download separately, format: label<TAB>text):
python evaluate.py --tsv SMSSpamCollection
```

## Results

Output of `python evaluate.py` on a **synthetic** dataset of 1,000 short messages (30% spam, 10% deliberately confusing messages, seed 42).

**Program output**

![Program output - screenshot](results/output-screenshot.png)

<details>
<summary>Text version of the output</summary>

```text
Messages: 1000 (train 800, test 200)
Accuracy : 0.895
Precision: 0.806
Recall   : 0.847
F1 score : 0.826
Confusion matrix -> TP=50 FP=12 FN=9 TN=129

Most spam-indicative words: offer, winner, discount, now, cash, free, limited, click
Most ham-indicative words : tomorrow, lab, notes, meeting, class, project, practice, bus

Try it:
  spam  <- Congratulations you are selected to claim a free cash prize now
  ham   <- Can we move the lab meeting to tomorrow evening please
  spam  <- urgent limited offer click to win a voucher
```

</details>

### What the results show

- The classifier clearly beats the majority-class baseline and its predictions agree with scikit-learn's implementation.
- The accuracy is below 100% on purpose: the synthetic data contains overlapping vocabulary and hard examples.
- Because the data is generated from word lists, the numbers say little about real SMS spam. Use `--tsv` with the UCI dataset for a realistic evaluation.

## Tests

```bash
python -m unittest discover -s tests
```

## Notes and limitations

- The synthetic dataset exists so the project runs offline. It is not real spam data.

## Possible improvements

- Evaluate on the real SMS Spam Collection
- TF-IDF features and n-grams
- Save and load a trained model

## Author

Sonika T K - [@Sonikatk24](https://github.com/Sonikatk24)

## License

MIT License. See [LICENSE](LICENSE).
