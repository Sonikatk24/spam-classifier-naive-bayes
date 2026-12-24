import argparse
import random

from data_gen import make_dataset
from naive_bayes import NaiveBayes


def metrics(y_true, y_pred, positive="spam"):
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    tn = len(y_true) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / len(y_true), "precision": prec, "recall": rec, "f1": f1,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def load(args):
    if args.tsv:
        with open(args.tsv, encoding="utf-8") as f:
            return [tuple(line.rstrip("\n").split("\t", 1)) for line in f if "\t" in line]
    return make_dataset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", help="optional real dataset: label<TAB>text per line")
    args = ap.parse_args()

    data = load(args)
    random.Random(7).shuffle(data)
    cut = int(len(data) * 0.8)
    train, test = data[:cut], data[cut:]

    model = NaiveBayes().fit([t for _, t in train], [l for l, _ in train])
    pred = model.predict([t for _, t in test])
    m = metrics([l for l, _ in test], pred)

    lines = [f"Messages: {len(data)} (train {len(train)}, test {len(test)})",
             f"Accuracy : {m['accuracy']:.3f}", f"Precision: {m['precision']:.3f}",
             f"Recall   : {m['recall']:.3f}", f"F1 score : {m['f1']:.3f}",
             f"Confusion matrix -> TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']}", "",
             "Most spam-indicative words: " + ", ".join(w for _, w in model.top_words("spam", "ham")),
             "Most ham-indicative words : " + ", ".join(w for _, w in model.top_words("ham", "spam")), "",
             "Try it:"]
    for msg in ["Congratulations you are selected to claim a free cash prize now",
                "Can we move the lab meeting to tomorrow evening please",
                "urgent limited offer click to win a voucher"]:
        lines.append(f"  {model.predict_one(msg):<5} <- {msg}")
    text = "\n".join(lines)
    open("results/results.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
