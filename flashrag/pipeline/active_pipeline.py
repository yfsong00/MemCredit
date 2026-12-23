from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm
from transformers import AutoTokenizer

from flashrag.evaluator import Evaluator
from memsearcher import MemSearcher
from memsearcher.memcredit.parser import parse_strict_answer


class MemSearcherPipeline:
    def __init__(self, config):
        self.evaluator = Evaluator(config)
        self.engine = MemSearcher(config["sgl_remote_url"], None, config["max_turns"])
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config["generator_model_path"])
        except OSError:
            self.tokenizer = None

    def run_item(self, item):
        response, lengths = self.engine.run(
            env="", func_schemas="", question=item.question, tokenizer=self.tokenizer
        )
        parsed = parse_strict_answer(response)
        item.update_output("turns", len(lengths))
        item.update_output("ktokens", lengths[-1] // 1000)
        item.update_output("final_response", response)
        item.update_output("pred", parsed.answer if parsed.valid else "")

    def run(self, dataset, do_eval=True, pred_process_fun=None):
        with ThreadPoolExecutor(max_workers=30) as executor:
            futures = [executor.submit(self.run_item, item) for item in dataset]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Inference"):
                future.result()

        if pred_process_fun is not None:
            dataset = pred_process_fun(dataset)
        if do_eval:
            print(self.evaluator.evaluate(dataset))
        return dataset
