#!/usr/bin/env python
"""
DeepSpeed multi-GPU training script for GPTOSS-RL.

Replaces the Unsloth-based notebook with standard HuggingFace + PEFT + DeepSpeed.

Launch with:
    deepspeed --num_gpus=2 train.py
"""

import os
import sys
import ast
import signal
import numpy as np
import torch
from typing import Callable, Tuple

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from Game2048 import GameBoard


def execute_with_time_limit(seconds):
    def decorator(func):
        def handler(signum, frame):
            raise TimeoutError(f"Timed out after {seconds} seconds")
        def wrapper(*args, **kwargs):
            old_handler = signal.signal(signal.SIGALRM, handler)
            signal.alarm(seconds)
            try:
                result = func(*args, **kwargs)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            return result
        return wrapper
    return decorator


def check_python_modules(code: str) -> Tuple[bool, dict]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, {"error": str(e)}

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module.split(".")[0])

    stdlib_modules = set(sys.stdlib_module_names)
    non_stdlib = [m for m in imports if m not in stdlib_modules]

    info = {"imports": imports}
    if non_stdlib:
        info["error"] = f"Non-standard imports: {non_stdlib}"
        return False, info
    return True, info


def create_locked_down_function(code: str):
    safe_builtins = {
        k: v for k, v in __builtins__.__dict__.items()
        if k not in (
            "exec", "eval", "compile", "open", "input",
            "__import__", "globals", "locals", "breakpoint",
        )
    }

    def safe_import(name, *args, **kwargs):
        if name.split(".")[0] in sys.stdlib_module_names:
            return __builtins__.__dict__["__import__"](name, *args, **kwargs)
        raise ImportError(f"Import of '{name}' is not allowed")

    safe_builtins["__import__"] = safe_import
    restricted_globals = {"__builtins__": safe_builtins}
    local_vars = {}
    exec(code, restricted_globals, local_vars)

    for name, obj in local_vars.items():
        if callable(obj):
            return obj
    raise ValueError("No callable function found in code")


def main():
    max_seq_length = 4096
    lora_rank = 8
    model_name = "unsloth/gpt-oss-20b"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map={"": local_rank},
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def _execute_strategy(strategy: Callable, game: GameBoard):
        assert callable(strategy)
        steps = 0
        while game.state() == "ongoing":
            action = strategy(list(game.board()))
            steps += 1
            if type(action) is not str:
                return steps, "failed"
            game.do_action(action)
        return steps, game.state()

    @execute_with_time_limit(5)
    def execute_strategy(strategy: Callable, game: GameBoard):
        return _execute_strategy(strategy, game)

    def extract_function(text):
        if text.count("```") >= 2:
            first = text.find("```") + 3
            second = text.find("```", first)
            fx = text[first:second].strip()
            fx = fx.removeprefix("python\n")
            fx = fx[fx.find("def"):]
            if fx.startswith("def strategy(board):"):
                return fx
        return None

    def function_works(completions, **kwargs):
        scores = []
        for completion in completions:
            score = 0
            response = completion[0]["content"]
            function = extract_function(response)
            if function is not None:
                ok, info = check_python_modules(function)
            if function is None or "error" in info:
                score = -2.0
            else:
                try:
                    create_locked_down_function(function)
                    score = 1.0
                except Exception:
                    score = -0.5
            scores.append(score)
        return scores

    def no_cheating(completions, **kwargs):
        scores = []
        for completion in completions:
            response = completion[0]["content"]
            function = extract_function(response)
            if function is not None:
                ok, info = check_python_modules(function)
                scores.append(1.0 if ok else -20.0)
            else:
                scores.append(-1.0)
        return scores

    global PRINTER
    PRINTER = 0

    def strategy_succeeds(completions, **kwargs):
        global PRINTER
        scores = []
        seed = np.random.randint(10000)
        for completion in completions:
            printed = False
            response = completion[0]["content"]
            function = extract_function(response)
            if PRINTER % 5 == 0:
                printed = True
                print(function)
            PRINTER += 1
            if function is not None:
                ok, info = check_python_modules(function)
            if function is None or "error" in info:
                scores.append(0)
                continue
            try:
                new_strategy = create_locked_down_function(function)
            except Exception:
                scores.append(0)
                continue
            try:
                game = GameBoard(size=6, seed=seed, target=2048, probability_fours=0.10)
                steps, game_state = execute_strategy(new_strategy, game)
                print(f"Steps = {steps} State = {game_state}")
                if not printed:
                    print(function)
                print(game.board().pretty())
                if game_state == "success":
                    scores.append(20.0)
                else:
                    scores.append(2.0)
            except TimeoutError:
                print("Timeout")
                scores.append(-1.0)
            except Exception as e:
                print(f"Exception = {str(e)}")
                scores.append(-3.0)
        return scores

    prompt = """Create a new short 2048 strategy using only native Python code.
You are given a list of list of numbers for the current board state.
Output one action for "W", "A", "S", "D" on what is the optimal next step.
Output your new short function in backticks using the format below:
```python
def strategy(board):
    return "W" # Example
```
All helper functions should be inside def strategy. Only output the short function `strategy`.""".strip()

    dataset = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": prompt}],
                "answer": 0,
                "reasoning_effort": "low",
            }
        ]
        * 1000
    )
    maximum_length = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
    )

    max_prompt_length = maximum_length + 1
    max_completion_length = max_seq_length - max_prompt_length

    ds_config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ds_config.json"
    )

    training_args = GRPOConfig(
        temperature=1.0,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        logging_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_generations=2,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        max_steps=1000,
        save_steps=100,
        report_to="none",
        output_dir="outputs",
        deepspeed=ds_config_path,
        bf16=True,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            function_works,
            no_cheating,
            strategy_succeeds,
        ],
        args=training_args,
        train_dataset=dataset,
    )

    trainer.train()


if __name__ == "__main__":
    main()
