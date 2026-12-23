"""Frozen-reference answer likelihood before and after a memory update."""
import math
from collections import OrderedDict

import torch

SYSTEM_PROMPT = "Answer the question using the agent memory. Give only the shortest correct answer."


class MemoryPotentialScorer:
    def __init__(self, score_aliases, max_cache_entries=250_000):
        self.score_aliases = score_aliases
        self.max_cache_entries = max_cache_entries
        self.cache = OrderedDict()

    @staticmethod
    def render_prompt(question, memory):
        memory_text = memory.strip() or "(empty memory)"
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nQuestion: {question.strip()}\n\n"
            f"Memory:\n{memory_text}<|im_end|>\n<|im_start|>assistant\n"
        )

    def score_many(self, examples):
        keys = [(str(q), str(m), tuple(str(a).strip() for a in aliases if str(a).strip()))
                for q, m, aliases in examples]
        values, missing = {}, {}
        for key in keys:
            if key in self.cache:
                values[key] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing[key] = None
        pairs, slices = [], []
        for question, memory, aliases in missing:
            if not aliases:
                raise ValueError("Memory potential requires a non-empty answer alias")
            start = len(pairs)
            prompt = self.render_prompt(question, memory)
            pairs.extend((prompt, alias) for alias in aliases)
            slices.append((start, len(pairs)))
        if pairs:
            scores = self.score_aliases(pairs)
            if len(scores) != len(pairs) or not all(math.isfinite(x) for x in scores):
                raise ValueError("Invalid frozen-reader scores")
            for key, (start, end) in zip(missing, slices):
                values[key] = max(scores[start:end])
                self.cache[key] = values[key]
                while len(self.cache) > self.max_cache_entries:
                    self.cache.popitem(last=False)
        return [values[key] for key in keys]

    def score_rows(self, traces, sample_index, reward_models):
        gains = torch.zeros(len(traces), dtype=torch.float32)
        search_rows = torch.tensor([t['is_search_turn'] for t in traces], dtype=torch.bool)
        examples, indices = [], []
        for row, trace in enumerate(traces):
            if not search_rows[row]:
                continue
            aliases = reward_models[int(sample_index[row])]['ground_truth']
            if isinstance(aliases, str):
                aliases = [aliases]
            examples.extend([
                (trace['question'], trace['memory_before'], aliases),
                (trace['question'], trace['memory_after'], aliases),
            ])
            indices.append(row)
        values = self.score_many(examples)
        for i, row in enumerate(indices):
            gains[row] = values[2 * i + 1] - values[2 * i]
        return gains, search_rows
