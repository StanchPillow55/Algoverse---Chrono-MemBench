"""Small synthetic memory benchmarks for causal language models.

Every item is multiple choice: a context, a question prefix, the right answer
and wrong answers taken from the same context. A model is right when it gives
the right answer the highest likelihood, so no text generation is needed and
chance level is 1 / number of choices.
"""

import random
from dataclasses import dataclass
from typing import Dict, List

NAMES = ["Alice", "Bruno", "Chen", "Dina", "Elif", "Farid", "Grace", "Hugo", "Ines", "Jonas"]
ITEMS = ["apple", "book", "candle", "drum", "egg", "flag", "guitar", "hat", "island", "jar"]
EVENTS = ["rain", "parade", "storm", "concert", "race", "lecture", "party", "match", "fire", "sale"]
FILLER = "The weather was mild and nothing else of note happened that day."


@dataclass
class MemoryItem:
    context: str
    question: str
    choices: List[str]
    answer: int


def _item(rng: random.Random, context: str, question: str, answer: str, wrong: List[str]) -> MemoryItem:
    choices = [answer, *wrong]
    rng.shuffle(choices)
    return MemoryItem(context, question, choices, choices.index(answer))


def _facts(rng: random.Random, count: int):
    names, items = rng.sample(NAMES, count), rng.sample(ITEMS, count)
    return names, items, [f"{name} has the {item}." for name, item in zip(names, items)]


def memory_recall(rng: random.Random, num_facts: int = 4) -> MemoryItem:
    """Recall one of several stated facts."""
    names, items, facts = _facts(rng, num_facts)
    target = rng.randrange(num_facts)
    wrong = [item for i, item in enumerate(items) if i != target]
    return _item(rng, " ".join(facts), f"{names[target]} has the", items[target], wrong)


def temporal_reasoning(rng: random.Random, num_events: int = 4) -> MemoryItem:
    """Say which event came right after another one."""
    events = rng.sample(EVENTS, num_events)
    context = f"First came the {events[0]}. " + " ".join(f"Then came the {e}." for e in events[1:])
    target = rng.randrange(1, num_events)
    wrong = [e for i, e in enumerate(events) if i != target]
    return _item(rng, context, f"Right after the {events[target - 1]} came the", events[target], wrong)


def context_length(rng: random.Random, num_facts: int = 4, filler_sentences: int = 20) -> MemoryItem:
    """Recall a fact after a stretch of unrelated text."""
    item = memory_recall(rng, num_facts)
    item.context = " ".join([item.context, *[FILLER] * filler_sentences])
    return item


def memory_interference(rng: random.Random, num_facts: int = 4) -> MemoryItem:
    """Give the updated fact, not the one it replaced."""
    names, items, facts = _facts(rng, num_facts)
    target = rng.randrange(num_facts)
    new_item = rng.choice([i for i in ITEMS if i not in items])
    facts.append(f"Later, {names[target]} gave the {items[target]} away and got the {new_item}.")
    return _item(rng, " ".join(facts), f"Now {names[target]} has the", new_item, items)


BENCHMARKS = {
    "memory_recall": memory_recall,
    "temporal_reasoning": temporal_reasoning,
    "context_length": context_length,
    "memory_interference": memory_interference,
}


def build_benchmark(name: str, num_items: int = 50, seed: int = 0, **options) -> List[MemoryItem]:
    """Generate a reproducible list of items for one benchmark."""
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}")
    rng = random.Random(f"{name}-{seed}")
    return [BENCHMARKS[name](rng, **options) for _ in range(num_items)]


def build_all(num_items: int = 50, seed: int = 0) -> Dict[str, List[MemoryItem]]:
    return {name: build_benchmark(name, num_items, seed) for name in BENCHMARKS}
