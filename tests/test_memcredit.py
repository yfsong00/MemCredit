import unittest
from unittest.mock import patch, Mock
import torch
from memsearcher.memcredit.credit import apply_memory_credit, normalize_memory_gains
from memsearcher.memcredit.potential import MemoryPotentialScorer
from memsearcher.memcredit.parser import extract_memory, extract_tool_calls, parse_strict_answer
from memsearcher.retrieval import batch_search
from memsearcher.tokenizer_vocab import TokenizerVocabLogitsProcessor
from memsearcher.inference.memsearcher import MemSearcher


class CreditTests(unittest.TestCase):
    def test_zero_lambda_values_and_gradients(self):
        a = torch.randn(4, 5, requires_grad=True)
        b, _ = apply_memory_credit(a, torch.randn(4), ['q'] * 4, [1] * 4,
                                  torch.ones(4, dtype=torch.bool), torch.ones(4, 5), 0)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(torch.autograd.grad(b.sum(), a)[0], torch.ones_like(a)))

    def test_bounded_zero_sum_and_singletons(self):
        z, _ = normalize_memory_gains(torch.tensor([-100., 0., 1., 99., -2., 2., 7.]),
                                     ['q'] * 6 + ['other'], [1] * 4 + [2, 2, 1], torch.ones(7, dtype=torch.bool))
        self.assertLessEqual(float(z.abs().max()), 2.000001)
        self.assertAlmostEqual(float(z[:4].sum()), 0, places=5)
        self.assertAlmostEqual(float(z[4:6].sum()), 0, places=5)
        self.assertEqual(float(z[6]), 0)

    def test_unchanged_memory_participates_but_observations_do_not(self):
        a = torch.ones(4, 4)
        b, _ = apply_memory_credit(a, torch.tensor([-3., 0., 1., 100.]), ['q'] * 4, [1] * 4,
                                  torch.tensor([True, True, True, False]), torch.tensor([[1, 0, 1, 0]] * 4))
        self.assertGreater(float(b[1, 0]), 1)
        self.assertTrue(torch.equal(b[3], a[3]))
        self.assertTrue(torch.equal(b[:, [1, 3]], a[:, [1, 3]]))

    def test_constant_gain_zero_scale(self):
        z, scale = normalize_memory_gains(torch.tensor([2., 2., 3.]), ['a', 'a', 'b'],
                                         [1, 1, 1], torch.ones(3, dtype=torch.bool))
        self.assertEqual(scale, 0)
        self.assertTrue(torch.equal(z, torch.zeros_like(z)))


class PotentialTests(unittest.TestCase):
    def test_invalid_alias_scores_do_not_enter_cache(self):
        examples = [('q', 'memory', ['a', 'b'])]
        for scores in ([-1.], [-1., float('nan')]):
            scorer = MemoryPotentialScorer(lambda pairs: scores)
            with self.assertRaises(ValueError):
                scorer.score_many(examples)
            self.assertFalse(scorer.cache)
        with self.assertRaises(ValueError):
            scorer.score_many([('q', 'memory', [' '])])

    def test_alias_max_cache_and_eviction(self):
        calls = []
        def scorer(pairs):
            calls.extend(pairs)
            return [-2. if a == 'a' else -0.5 for _, a in pairs]
        s = MemoryPotentialScorer(scorer, max_cache_entries=1)
        examples = [('q', 'm', ['a', 'b'])] * 2
        self.assertEqual(s.score_many(examples), [-0.5, -0.5])
        self.assertEqual(s.score_many(examples), [-0.5, -0.5])
        self.assertEqual(len(calls), 2)
        s.score_many([('q', 'other', ['a'])])
        s.score_many(examples)
        self.assertEqual(len(calls), 5)

    def test_row_alignment_and_unchanged_memory(self):
        def scorer(pairs):
            return [-1. if 'Memory:\nnew<' in p else -3. for p, _ in pairs]
        traces = [dict(question='q', memory_before='old', memory_after=m, is_search_turn=active)
                  for m, active in [('new', True), ('old', False), ('old', True)]]
        gains, active = MemoryPotentialScorer(scorer).score_rows(
            traces, torch.tensor([1, 0, 1]), [{'ground_truth': ['a']}, {'ground_truth': ['b']}])
        self.assertEqual(gains.tolist(), [2., 0., 0.])
        self.assertEqual(active.tolist(), [True, False, True])


class ProtocolTests(unittest.TestCase):
    def test_tool_call_order_and_malformed_tags(self):
        self.assertEqual(extract_tool_calls("<tool_call>a</tool_call><tool_call> b </tool_call>"), ["a", "b"])
        self.assertEqual(extract_tool_calls("</tool_call><tool_call>"), [])
        self.assertEqual(extract_tool_calls("<tool_call>a</tool_call><tool_call>"), [])

    def test_memory_extraction(self):
        self.assertEqual(extract_memory("<memory> a\nb </memory><memory>c</memory>"), "a\nb")
        self.assertEqual(extract_memory("<memory>incomplete"), "")

    def test_final_box_outside_reasoning(self):
        p, e = '<|im_start|>assistant\n', '<|im_end|>'
        self.assertEqual(parse_strict_answer(p + '<think>x</think>\\boxed{a {b}}' + e).answer, 'a {b}')
        self.assertFalse(parse_strict_answer(p + '<think>\\boxed{a}</think>' + e).valid)
        self.assertFalse(parse_strict_answer(p + '<think>x</think>\\boxed{}' + e).valid)

    def test_vocabulary_padding(self):
        result = TokenizerVocabLogitsProcessor([0, 1, 3, 5], 8)([], torch.zeros(8))
        self.assertTrue(torch.isneginf(result[[2, 4, 6, 7]]).all())
        self.assertTrue(torch.equal(result[[0, 1, 3, 5]], torch.zeros(4)))

    @patch('memsearcher.retrieval.requests.post')
    def test_retrieval_topk_and_order(self, post):
        def respond(url, json, timeout):
            r = Mock()
            r.json.return_value = [[{'contents': q + '-1'}, {'contents': q + '-2'}] for q in json['query']]
            return r
        post.side_effect = respond
        calls = ['{"arguments":{"query":"a","top_n":3}}', '{"arguments":{"query":"b"}}',
                 '{"arguments":{"query":"c","top_n":3}}']
        self.assertEqual(batch_search(calls), ['a-1\\n\\na-2', 'b-1\\n\\nb-2', 'c-1\\n\\nc-2'])
        self.assertEqual([x.kwargs['json']['top_n'] for x in post.call_args_list], [3, 10])

    @patch('memsearcher.inference.memsearcher.requests.post')
    def test_preserve_last_memory_response(self, post):
        engine = MemSearcher('http://model', 'http://retriever', max_turns=1)
        engine.execute_tool_calls = Mock(return_value=['evidence'])
        post.side_effect = [Mock(json=lambda: {'text': '</think><tool_call>{"name":"wikipedia_search","arguments":{"query":"q"}}</tool_call>'}),
                            Mock(json=lambda: {'text': '<memory>useful evidence</memory>'})]
        text, lengths = engine.run('', '', 'q')
        self.assertTrue(text.endswith('<memory>useful evidence</memory><|im_end|>'))
        self.assertEqual(len(lengths), 1)
        self.assertFalse(parse_strict_answer(text).valid)


if __name__ == '__main__':
    unittest.main()
