"""Score a causal language model on the MemBench-X memory benchmarks."""

from typing import Dict, Iterable, List, Optional

import torch

from .benchmarks import BENCHMARKS, MemoryItem, build_benchmark


class MemoryEvaluator:
    """Multiple-choice evaluation by answer likelihood."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def _ids(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def choice_score(self, prompt: str, choice: str) -> float:
        """Mean log-likelihood per token of `choice` following `prompt`."""
        full = self._ids(f"{prompt} {choice}")
        # Token boundaries can shift where prompt and choice meet, so score
        # everything after the part the two encodings share.
        prompt_ids = self._ids(prompt)
        start = 0
        while start < min(len(prompt_ids), len(full) - 1) and prompt_ids[start] == full[start]:
            start += 1
        start = max(start, 1)
        ids = torch.tensor([full], device=next(self.model.parameters()).device)
        log_probs = torch.log_softmax(self.model(input_ids=ids).logits[0, :-1].float(), dim=-1)
        token_scores = log_probs.gather(1, ids[0, 1:, None])[:, 0]
        return token_scores[start - 1:].mean().item()

    def predict(self, item: MemoryItem) -> int:
        prompt = f"{item.context} {item.question}"
        scores = [self.choice_score(prompt, choice) for choice in item.choices]
        return scores.index(max(scores))

    def evaluate(
        self, names: Optional[Iterable[str]] = None, num_items: int = 50, seed: int = 0
    ) -> Dict[str, Dict[str, float]]:
        """Accuracy and chance level for each benchmark."""
        was_training = self.model.training
        self.model.eval()
        try:
            results = {}
            for name in names or BENCHMARKS:
                items = build_benchmark(name, num_items, seed)
                correct = sum(self.predict(item) == item.answer for item in items)
                results[name] = {
                    "accuracy": correct / len(items),
                    "chance": sum(1 / len(item.choices) for item in items) / len(items),
                    "num_items": len(items),
                }
            return results
        finally:
            self.model.train(was_training)
