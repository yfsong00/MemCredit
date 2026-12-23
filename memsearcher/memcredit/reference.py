"""Adapter from MemCredit text/alias pairs to VERL's frozen reference worker."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto


class ReferencePolicyAliasScorer:
    def __init__(
        self,
        *,
        tokenizer,
        ref_policy_wg,
        world_size: int,
        max_prompt_tokens: int = 2048,
        max_answer_tokens: int = 64,
        max_pairs_per_call: int = 1024,
    ):
        self.tokenizer = tokenizer
        self.ref_policy_wg = ref_policy_wg
        self.world_size = int(world_size)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_answer_tokens = int(max_answer_tokens)
        self.max_pairs_per_call = int(max_pairs_per_call)
        if min(self.world_size, self.max_prompt_tokens, self.max_answer_tokens, self.max_pairs_per_call) < 1:
            raise ValueError("reference scorer limits must be positive")

    def _encode(self, prompt: str, answer: str) -> tuple[list[int], list[int]]:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > self.max_prompt_tokens:
            prompt_ids = prompt_ids[-self.max_prompt_tokens :]
        answer_ids = self.tokenizer.encode(" " + answer, add_special_tokens=False)
        answer_ids = answer_ids[: self.max_answer_tokens]
        if not answer_ids:
            raise ValueError("answer alias tokenized to an empty sequence")
        return list(prompt_ids), list(answer_ids)

    def _proto(self, pairs: Sequence[tuple[str, str]]) -> tuple[DataProto, torch.Tensor]:
        encoded = [self._encode(prompt, answer) for prompt, answer in pairs]
        max_prompt = max(len(prompt) for prompt, _ in encoded)
        max_answer = max(len(answer) for _, answer in encoded)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("tokenizer must define a pad or EOS token")
        size = len(encoded)
        prompts = torch.full((size, max_prompt), int(pad_id), dtype=torch.long)
        responses = torch.full((size, max_answer), int(pad_id), dtype=torch.long)
        prompt_mask = torch.zeros_like(prompts)
        response_mask = torch.zeros_like(responses)
        for row, (prompt_ids, answer_ids) in enumerate(encoded):
            prompts[row, -len(prompt_ids) :] = torch.tensor(prompt_ids)
            responses[row, : len(answer_ids)] = torch.tensor(answer_ids)
            prompt_mask[row, -len(prompt_ids) :] = 1
            response_mask[row, : len(answer_ids)] = 1
        attention_mask = torch.cat((prompt_mask, response_mask), dim=-1)
        input_ids = torch.cat((prompts, responses), dim=-1)
        position_ids = torch.clamp_min(torch.cumsum(attention_mask, dim=-1) - 1, 0)
        proto = DataProto(
            batch=TensorDict(
                {
                    "prompts": prompts,
                    "responses": responses,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                },
                batch_size=size,
            )
        )
        return proto, response_mask

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        values: list[float] = []
        for start in range(0, len(pairs), self.max_pairs_per_call):
            chunk = pairs[start : start + self.max_pairs_per_call]
            proto, response_mask = self._proto(chunk)
            padded, pad_size = pad_dataproto_to_divisor(proto, self.world_size)
            scored = self.ref_policy_wg.compute_ref_log_prob(padded)
            scored = unpad_dataproto(scored, pad_size)
            log_prob = scored.batch["ref_log_prob"].float()
            token_count = response_mask.sum(dim=-1).clamp_min(1)
            mean_log_prob = (log_prob * response_mask).sum(dim=-1) / token_count
            values.extend(mean_log_prob.cpu().tolist())
        return values
