"""Generates a small SYNTHETIC spam/ham dataset (seeded) so the project runs offline.

Real data: the UCI "SMS Spam Collection" (tab-separated: label<TAB>text) can be passed
to evaluate.py with --tsv path/to/SMSSpamCollection.
"""
import random

SPAM = ("free win winner prize claim urgent offer click cash limited reward bonus "
        "congratulations selected guaranteed discount lottery voucher subscribe now").split()
HAM = ("meeting lunch assignment tomorrow class call mom project submit lab exam "
       "notes library bus evening homework friends dinner movie weekend practice").split()
SHARED = "you your the to is are for on at in and a we it please today have will can".split()


def message(rng, label):
    own, other = (SPAM, HAM) if label == "spam" else (HAM, SPAM)
    hard = rng.random() < 0.10          # 10% "hard" messages that mostly use the other class's words
    p_own = 0.15 if hard else 0.40
    words = []
    for _ in range(rng.randint(6, 14)):
        r = rng.random()
        if r < p_own:
            words.append(rng.choice(own))
        elif r < p_own + 0.10:
            words.append(rng.choice(other))   # vocabulary overlap / noise
        else:
            words.append(rng.choice(SHARED))
    return " ".join(words)


def make_dataset(n=1000, spam_ratio=0.3, seed=42):
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        label = "spam" if rng.random() < spam_ratio else "ham"
        data.append((label, message(rng, label)))
    return data
