# MemCredit

[Project page](https://luo-yihong.github.io/Messi/) · [Paper on arXiv](https://arxiv.org/abs/2612.34425)

MemCredit (called Messi in the paper) adds per-turn memory credit to [MemSearcher](https://github.com/icip-cas/MemSearcher/tree/83a3bea2ced35faeb63748272c8b98b6e55399e6). The frozen GRPO reference model scores each gold answer alias given the question and memory. The highest mean answer-token log probability defines the memory potential.

## Setup

```bash
conda create -n memcredit python=3.10 -y
conda activate memcredit
pip install --upgrade pip
pip install --no-deps -r requirements.txt
pip install -e . --no-deps
pip install flash-attn --no-build-isolation
conda install -c pytorch -c nvidia faiss-gpu=1.8.0
python -m unittest discover -s tests
```

Run `bash scripts/serving/download_corpus.sh` to download Wikipedia and the E5 index. Set `gpu_id` in [retriever_config.yaml](scripts/serving/retriever_config.yaml) and keep the retriever running in a separate terminal.

```bash
python scripts/serving/retriever_serving.py --config scripts/serving/retriever_config.yaml --port 8000
```

## Train

```bash
python data/prepare_train_data.py --data_sources nq,hotpotqa --output data/nq+hotpotqa_train_converted.parquet
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct SEARCH_URL=http://127.0.0.1:8000 \
  BATCH_SIZE=256 SEED=123 LAMBDA=0.1 TOTAL_STEPS=662 bash train.sh
```

The default run uses eight GPUs, five rollouts per question, at most five turns, and a PPO minibatch of 128. Set `LAMBDA=0` for outcome-only training. Use a distinct `SAVE_PATH` for each run. To validate every 20 steps, set `TEST_FILES` to a held-out parquet file and `TEST_FREQ=20`.

## Evaluate

Merge the checkpoint and serve it in a separate SGLang environment.

```bash
bash model_merge.sh checkpoints/MemCredit-Qwen2.5-3B-Instruct 662
conda create -n memcredit-eval python=3.10 -y
conda activate memcredit-eval
pip install 'sglang[all]==0.4.9'
MODEL_PATH=checkpoints/MemCredit-Qwen2.5-3B-Instruct/global_step_662 PORT=30000 bash launch_server.sh
```

In the training environment, run the following command with both services online. Set `MAX_TURNS=20` to use the evaluation budget reported in Table 3 of the paper. The script defaults to 5 turns.

```bash
MAX_TURNS=20 GENERATOR_MODEL=checkpoints/MemCredit-Qwen2.5-3B-Instruct/global_step_662 \
  SGL_REMOTE_URL=http://127.0.0.1:30000 RETRIEVER_URL=http://127.0.0.1:8000/search bash eval.sh
```

Results for NQ, TriviaQA, PopQA, HotpotQA, 2WikiMultihopQA, MuSiQue, and Bamboogle are saved under `eval/`. Set `DATASETS="nq popqa"` to run a subset.

To calculate macro exact match (%) as in Table 1, average the `em` values from the seven dataset-specific `metric_score.txt` files and multiply by 100. Training-time validation reports a separate, format-aware F1 reward.

## Acknowledgments

Built on [MemSearcher](https://arxiv.org/abs/2511.02805), [verl](https://github.com/volcengine/verl), and [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG). See the [Apache 2.0 license](LICENSE).
