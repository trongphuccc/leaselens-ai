"""Pure metric functions for retrieval and for the end-to-end audit.

A `None` prediction means the model's output did not match the schema. It always counts as wrong:
a missed risk when the contract is risky, a false alarm when it is fair.
Rates return None when there is nothing to measure, so an empty result never looks like a score.
"""

import statistics
from collections.abc import Collection, Sequence
from dataclasses import dataclass


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def p95(values: Sequence[float]) -> float | None:
    """95th percentile with linear interpolation."""
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=100, method="inclusive")[94]


# --- Retrieval ---


def recall_at_k(ranked: Sequence[str], gold: Collection[str], k: int) -> float:
    """Share of the gold chunks found in the first k results."""
    if not gold:
        raise ValueError("gold must not be empty")
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def reciprocal_rank(ranked: Sequence[str], gold: Collection[str]) -> float:
    """1 / rank of the first gold chunk, or 0 when none was retrieved."""
    return next((1 / rank for rank, item in enumerate(ranked, start=1) if item in gold), 0.0)


# --- Contract risk (risky is the positive class) ---


@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int
    fp: int
    tn: int
    fn: int


def confusion_matrix(expected: Sequence[bool], predicted: Sequence[bool | None]) -> ConfusionMatrix:
    tp = fp = tn = fn = 0
    for truth, guess in zip(expected, predicted, strict=True):
        if truth:
            tp, fn = (tp + 1, fn) if guess is True else (tp, fn + 1)
        else:
            tn, fp = (tn + 1, fp) if guess is False else (tn, fp + 1)
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def accuracy(cm: ConfusionMatrix) -> float | None:
    return ratio(cm.tp + cm.tn, cm.tp + cm.tn + cm.fp + cm.fn)


def false_positive_rate(cm: ConfusionMatrix) -> float | None:
    return ratio(cm.fp, cm.fp + cm.tn)


# --- Clause categories ---


@dataclass(frozen=True)
class PrecisionRecallF1:
    precision: float | None
    recall: float | None
    f1: float | None


def micro_prf(
    expected: Sequence[Collection[str]], predicted: Sequence[Collection[str]]
) -> PrecisionRecallF1:
    """Micro-averaged over (contract, category) pairs. Repeated categories count once."""
    tp = fp = fn = 0
    for gold, guess in zip(expected, predicted, strict=True):
        gold, guess = set(gold), set(guess)
        tp += len(gold & guess)
        fp += len(guess - gold)
        fn += len(gold - guess)
    return PrecisionRecallF1(
        ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)
    )


# --- Citations ---


@dataclass(frozen=True)
class ScoredCitation:
    status: str
    article_key: str | None


@dataclass(frozen=True)
class CitationMetrics:
    """Pooled over all citations of all contracts.

    grounding_rate: citations confirmed by citation_verifier.
    accuracy: citations that are confirmed and name an article expected for that contract.
    gold_article_recall: expected articles named by at least one confirmed citation.
    hallucinated_rate: citations that were not confirmed, whatever the reason.
    proven_wrong_rate: only citations of another law version or of an article that does not exist.
      The corpus covers part of each law, so a real article outside it raises hallucinated_rate
      but not this one.
    """

    total: int
    grounding_rate: float | None
    accuracy: float | None
    gold_article_recall: float | None
    hallucinated_rate: float | None
    proven_wrong_rate: float | None


def citation_metrics(
    citations: Sequence[Sequence[ScoredCitation]],
    gold_articles: Sequence[Collection[str]],
    verified_status: str,
    proven_wrong_statuses: Collection[str],
) -> CitationMetrics:
    total = verified = correct = wrong = found = expected = 0
    for emitted, gold in zip(citations, gold_articles, strict=True):
        confirmed = [c.article_key for c in emitted if c.status == verified_status]
        total += len(emitted)
        verified += len(confirmed)
        correct += sum(key in gold for key in confirmed)
        wrong += sum(c.status in proven_wrong_statuses for c in emitted)
        found += len(set(gold) & set(confirmed))
        expected += len(set(gold))
    return CitationMetrics(
        total=total,
        grounding_rate=ratio(verified, total),
        accuracy=ratio(correct, total),
        gold_article_recall=ratio(found, expected),
        hallucinated_rate=ratio(total - verified, total),
        proven_wrong_rate=ratio(wrong, total),
    )
