"""Constrain generation to token IDs actually defined by the tokenizer.

Qwen model output heads can include padding rows beyond the tokenizer vocabulary.
Sampling those rows produces IDs that cannot be reused in a multi-turn prompt.
This processor runs before sampling; it never rewrites or discards sampled text.
"""


class TokenizerVocabLogitsProcessor:
    def __init__(self, token_ids, model_vocab_size):
        valid = sorted(set(token_ids))
        if not valid or any(type(token) is not int or token < 0 for token in valid):
            raise ValueError('Tokenizer vocabulary must contain nonnegative integer IDs')
        if valid[-1] >= model_vocab_size:
            raise ValueError('Tokenizer vocabulary exceeds the model output vocabulary')
        self.max_token_id = valid[-1]
        self.valid_token_count = len(valid)
        self.model_vocab_size = int(model_vocab_size)
        self.masked_token_count = self.model_vocab_size - self.valid_token_count
        self.missing_ranges = []
        start = 0
        for token in valid:
            if token > start:
                self.missing_ranges.append((start, token))
            start = token + 1

    @classmethod
    def from_tokenizer(cls, tokenizer, model_vocab_size):
        return cls(tokenizer.get_vocab().values(), model_vocab_size)

    def __call__(self, past_token_ids, logits):
        if logits.shape[-1] <= self.max_token_id:
            raise ValueError('Logits do not cover the tokenizer vocabulary')
        for start, end in self.missing_ranges:
            logits[..., start:end] = float('-inf')
        logits[..., self.max_token_id + 1:] = float('-inf')
        return logits

    def __repr__(self):
        return (f'TokenizerVocabLogitsProcessor(valid={self.valid_token_count}, '
                f'model={self.model_vocab_size}, masked={self.masked_token_count})')
