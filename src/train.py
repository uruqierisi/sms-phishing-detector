"""
Train a bilingual (EN/SQ) phishing detector.

Feature union: TF-IDF (1-2 grams) + 6 hand-crafted security features.
Models compared: MultinomialNB vs LogisticRegression.
Best model selected by spam-class recall (missing a scam > false alarm).
"""

import os
import sys
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))
from features import extract_features, SecurityFeatureExtractor
from preprocess import load_and_split

BASE    = os.path.join(os.path.dirname(__file__), '..')
RESULTS = os.path.join(BASE, 'results')
MODELS  = os.path.join(BASE, 'models')


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(classifier) -> Pipeline:
    union = FeatureUnion([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15_000,
            sublinear_tf=True,
            min_df=2,
            strip_accents=None,   # keep Albanian diacritics
        )),
        ('security', SecurityFeatureExtractor()),
    ])
    return Pipeline([('features', union), ('clf', classifier)])


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_model(name: str, pipeline: Pipeline,
                   X_train, X_test, y_train, y_test) -> dict:
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    return {
        'name'     : name,
        'pipeline' : pipeline,
        'y_pred'   : y_pred,
        'accuracy' : accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall'   : recall_score(y_test, y_pred, zero_division=0),
        'f1'       : f1_score(y_test, y_pred, zero_division=0),
        'report'   : classification_report(
                         y_test, y_pred,
                         target_names=['ham', 'spam'],
                         zero_division=0),
        'cm'       : confusion_matrix(y_test, y_pred),
    }


def plot_confusion_matrix(cm: np.ndarray, model_name: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['ham', 'spam'],
                yticklabels=['ham', 'spam'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  Saved: {path}')


def print_comparison_table(results: list) -> None:
    header = f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}"
    print('\n' + '=' * len(header))
    print(header)
    print('-' * len(header))
    for r in results:
        print(f"{r['name']:<22} {r['accuracy']:>9.4f} {r['precision']:>10.4f} "
              f"{r['recall']:>8.4f} {r['f1']:>8.4f}")
    print('=' * len(header))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    csv_path = os.path.join(BASE, 'data', 'combined.csv')
    print(f'Loading dataset: {csv_path}')
    X_train, X_test, y_train, y_test = load_and_split(csv_path)
    print(f'  Train: {len(X_train)} rows  |  Test: {len(X_test)} rows')
    print(f'  Spam in test: {y_test.sum()} / {len(y_test)} '
          f'({y_test.mean()*100:.1f}%)')

    # Both pipelines operate on the cleaned text (plain strings)
    tr_text = X_train['text_clean'].values
    te_text = X_test['text_clean'].values

    # LogisticRegression uses class_weight='balanced' to upweight spam recall
    candidates = [
        ('MultinomialNB',
         build_pipeline(MultinomialNB(alpha=0.1))),
        ('LogisticRegression',
         build_pipeline(LogisticRegression(
             C=1.0,
             max_iter=3000,
             solver='lbfgs',
             class_weight='balanced',
             random_state=42,
         ))),
    ]

    print('\nTraining models...')
    results = []
    for name, pipeline in candidates:
        print(f'  • {name}')
        r = evaluate_model(name, pipeline, tr_text, te_text, y_train, y_test)
        results.append(r)

    print_comparison_table(results)

    # ----- Select best by spam recall, break ties with F1 -----
    best  = max(results, key=lambda r: (r['recall'], r['f1']))
    other = next(r for r in results if r['name'] != best['name'])

    print(f'\n>>> WINNER: {best["name"]}')
    print(f'    Spam Recall : {best["recall"]:.4f}  '
          f'(vs {other["recall"]:.4f} for {other["name"]})')
    print(f'    F1-Score    : {best["f1"]:.4f}  '
          f'(vs {other["f1"]:.4f} for {other["name"]})')
    if best['recall'] > other['recall']:
        print(f'    Reason      : catches more actual spam messages '
              f'({best["recall"]*100:.1f}% vs {other["recall"]*100:.1f}%)')
    else:
        print(f'    Reason      : tied on recall; higher F1 is the tiebreaker')

    # ----- Save artefacts -----
    model_path = os.path.join(MODELS, 'phishing_model.pkl')
    joblib.dump({'model': best['pipeline'], 'name': best['name']}, model_path)
    print(f'\nModel saved ->{model_path}')

    cm_path = os.path.join(RESULTS, 'confusion_matrix.png')
    plot_confusion_matrix(best['cm'], best['name'], cm_path)

    report_path = os.path.join(RESULTS, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('PHISHING DETECTOR — MODEL COMPARISON\n')
        f.write('=' * 60 + '\n\n')
        for r in results:
            f.write(f'Model: {r["name"]}\n')
            f.write('-' * 40 + '\n')
            f.write(r['report'])
            f.write(f'Accuracy : {r["accuracy"]:.4f}\n')
            f.write(f'Recall   : {r["recall"]:.4f}\n\n')
        f.write('=' * 60 + '\n')
        f.write(f'Best model (by spam recall): {best["name"]}\n')
    print(f'Report saved ->{report_path}')

    # ----- Per-language breakdown (informational) -----
    print('\nPer-language breakdown (test set, best model):')
    X_test_lang = X_test.copy()
    X_test_lang['pred'] = best['y_pred']
    X_test_lang['true'] = y_test.values
    for lang, grp in X_test_lang.groupby('language'):
        rec = recall_score(grp['true'], grp['pred'], zero_division=0)
        acc = accuracy_score(grp['true'], grp['pred'])
        print(f'  {lang}: accuracy={acc:.4f}  spam-recall={rec:.4f}  '
              f'(n={len(grp)})')


if __name__ == '__main__':
    main()
