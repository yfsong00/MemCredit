import argparse
import os
from pathlib import Path

from flashrag.config import Config
from flashrag.pipeline import MemSearcherPipeline
from flashrag.utils import get_dataset


def main():
    parser = argparse.ArgumentParser(description="Evaluate a MemSearcher or MemCredit checkpoint")
    parser.add_argument("--config_path", default=str(Path(__file__).with_name("eval_config.yaml")))
    parser.add_argument("--method_name", choices=["memsearcher"], default="memsearcher")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--dataset_name", default="bamboogle")
    parser.add_argument("--split", default="test")
    parser.add_argument("--save_dir", default="./eval")
    parser.add_argument("--save_note")
    parser.add_argument("--sgl_remote_url", default="http://127.0.0.1:80")
    parser.add_argument("--remote_retriever_url", default="http://127.0.0.1:8000/search")
    parser.add_argument("--generator_model", required=True)
    parser.add_argument("--max_turns", type=int, default=5)
    args = vars(parser.parse_args())
    method = args.pop("method_name")
    args["save_note"] = args["save_note"] or method
    os.environ.setdefault("SEARCH_URL", args["remote_retriever_url"])
    split = args["split"]
    config = Config(args.pop("config_path"), args)
    dataset = get_dataset(config)[split]
    MemSearcherPipeline(config).run(dataset)


if __name__ == "__main__":
    main()
