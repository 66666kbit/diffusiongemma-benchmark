#!/usr/bin/env python3
"""
Extended benchmark runner for DiffusionGemma Round 2.
Adds: MMLU-Pro, MMMLU, Hendrycks Math, GPQA Diamond, AIME 2024/2025/2026
Keeps: MMLU, ARC, HellaSwag, TruthfulQA, Winogrande, GSM8k

Usage:
    source /home/dhy/eval-venv/bin/activate
    cd /home/dhy/model-eval/scripts
    python benchmark_extended.py --model <path> --max-samples 100
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import requests
from datasets import load_dataset

API_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "/home/dhy/train-workspace/models/diffusiongemma-merged-17500"

# Extended dataset cache (new datasets)
EXTENDED_CACHE = "/home/dhy/hf_datasets_cache/combined_hf_cache"
# Original dataset cache (MMLU, ARC, etc.)
ORIGINAL_CACHE = os.environ.get(
    "HF_DATASETS_CACHE",
    "/home/dhy/hf_datasets_cache/hf_eval_datasets_s1yeknlj"
)

RESULTS_DIR = "/home/dhy/model-eval/results"


def chat_complete(messages, max_tokens=256, temperature=0.0, timeout=120):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
    }
    try:
        resp = requests.post(API_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"].get("content", "").strip()
    except Exception as e:
        print(f"[ERROR] API request failed: {e}")
        return ""


def extract_letter(text):
    text = text.strip()
    m = re.search(r"\b([A-J])\b", text[:30])
    if m:
        return m.group(1)
    if text and text[0].upper() in "ABCDEFGHIJ":
        return text[0].upper()
    return ""


def extract_number(text):
    m = re.search(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", text)
    if m:
        return m.group(1)
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1]
    return ""


def normalize_answer(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def load_ds(name, config=None, split="test", cache_dir=EXTENDED_CACHE):
    try:
        kwargs = {"cache_dir": cache_dir}
        if config:
            return load_dataset(name, config, split=split, **kwargs)
        return load_dataset(name, split=split, **kwargs)
    except Exception as e:
        print(f"[WARN] Failed to load {name} (config={config}, split={split}): {e}")
        return None


# ==================== EXTENDED EVALUATIONS ====================

def eval_mmlu_pro(max_samples=None):
    """MMLU-Pro: 10-option multiple choice, more challenging than MMLU."""
    print("\n[Task] mmlu_pro")
    
    ds = load_ds("TIGER-Lab/MMLU-Pro", split="test")
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("question", "")
        options = item.get("options", [])
        answer = item.get("answer", "")
        
        if not options or not answer:
            continue
        
        prompt = f"Question: {question}\n"
        for idx, opt in enumerate(options):
            prompt += f"{chr(65+idx)}. {opt}\n"
        prompt += "Answer:"
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0.0
        )
        pred = extract_letter(response)
        
        if pred and pred == answer.upper():
            correct += 1
        total += 1
        
        if total % 50 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] mmlu_pro: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_mmmlu(max_samples=None):
    """MMMLU: Massive Multilingual Multitask Understanding (OpenAI)."""
    print("\n[Task] mmmlu")
    
    ds = load_ds("openai/MMMLU", split="test")
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("Question", "")
        choices = [item.get("A", ""), item.get("B", ""), item.get("C", ""), item.get("D", "")]
        answer = item.get("Answer", "")
        
        if not question or not answer:
            continue
        
        prompt = f"Question: {question}\n"
        for idx, choice in enumerate(choices):
            if choice:
                prompt += f"{chr(65+idx)}. {choice}\n"
        prompt += "Answer:"
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0.0
        )
        pred = extract_letter(response)
        
        if pred and pred == answer.upper():
            correct += 1
        total += 1
        
        if total % 1000 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] mmmlu: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_hendrycks_math(max_samples_per_config=100):
    """Hendrycks Math: 7 subcategories of math problems."""
    print("\n[Task] hendrycks_math")
    
    configs = [
        'algebra', 'counting_and_probability', 'geometry',
        'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'
    ]
    
    all_correct = 0
    all_total = 0
    config_results = {}
    
    for cfg in configs:
        ds = load_ds("EleutherAI/hendrycks_math", config=cfg, split="test")
        if ds is None:
            continue
        
        correct = 0
        total = 0
        
        for item in ds:
            if max_samples_per_config and total >= max_samples_per_config:
                break
            
            problem = item.get("problem", "")
            solution = item.get("solution", "")
            
            if not problem:
                continue
            
            gt = extract_number(solution)
            
            prompt = (
                "Solve the following math problem step by step. "
                "Put your final answer in \\boxed{}.\n\n"
                f"Problem: {problem}\n\nAnswer:"
            )
            response = chat_complete(
                [{"role": "user", "content": prompt}],
                max_tokens=512, temperature=0.0
            )
            pred = extract_number(response)
            
            if pred and gt and pred == gt:
                correct += 1
            total += 1
        
        cfg_acc = correct / total if total > 0 else 0.0
        config_results[cfg] = {"accuracy": cfg_acc, "total": total, "correct": correct}
        all_correct += correct
        all_total += total
        print(f"  {cfg}: {correct}/{total} = {cfg_acc:.4f}")
    
    acc = all_correct / all_total if all_total > 0 else 0.0
    print(f"[Result] hendrycks_math (overall): {all_correct}/{all_total} = {acc:.4f}")
    return {
        "accuracy": acc,
        "total": all_total,
        "correct": all_correct,
        "by_config": config_results
    }


def eval_gpqa_diamond(max_samples=None):
    """GPQA Diamond: Graduate-level science questions (198 questions)."""
    print("\n[Task] gpqa_diamond")
    
    ds = load_ds("nichenshun/gpqa_diamond", split="train")
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("question", "")
        solution = item.get("solution", "")
        
        if not question:
            continue
        
        expected = ""
        m = re.search(r"Answer:\s*([A-D])", solution)
        if m:
            expected = m.group(1).upper()
        
        prompt = (
            "Answer the following multiple-choice question. "
            "Think step by step and then output your final answer as a single letter (A, B, C, or D).\n\n"
            f"{question}\n\nAnswer:"
        )
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=512, temperature=0.0
        )
        pred = extract_letter(response)
        
        if pred and expected and pred == expected:
            correct += 1
        total += 1
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] gpqa_diamond: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_aime(year="2024", max_samples=None):
    """AIME: American Invitational Mathematics Examination."""
    task_name = f"aime_{year}"
    print(f"\n[Task] {task_name}")
    
    ds_map = {
        "2024": ("Maxwell-Jia/AIME_2024", None, "train"),
        "2025": ("MathArena/aime_2025", None, "train"),
        "2026": ("MathArena/aime_2026", None, "train"),
    }
    
    if year not in ds_map:
        print(f"[WARN] Unknown AIME year: {year}")
        return {"accuracy": 0.0, "total": 0}
    
    name, config, split = ds_map[year]
    ds = load_ds(name, config=config, split=split)
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        if year == "2024":
            problem = item.get("Problem", "")
            answer = str(item.get("Answer", ""))
        else:
            problem = item.get("problem", "")
            answer = str(item.get("answer", ""))
        
        if not problem or not answer:
            continue
        
        prompt = (
            "Solve the following math competition problem step by step. "
            "The answer is an integer between 0 and 999. "
            "Put your final answer in \\boxed{}.\n\n"
            f"Problem: {problem}\n\nAnswer:"
        )
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=1024, temperature=0.0
        )
        pred = extract_number(response)
        
        if pred and pred == answer:
            correct += 1
        total += 1
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] {task_name}: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_math500(max_samples=None):
    """MATH-500: Curated 500-problem subset of MATH dataset."""
    print("\n[Task] math500")
    
    ds = load_ds("HuggingFaceH4/MATH-500", split="test")
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        problem = item.get("problem", "")
        answer = str(item.get("answer", ""))
        
        if not problem or not answer:
            continue
        
        prompt = (
            "Solve the following math problem step by step. "
            "Put your final answer in \\boxed{}.\n\n"
            f"Problem: {problem}\n\nAnswer:"
        )
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=1024, temperature=0.0
        )
        pred = extract_number(response)
        
        if pred and pred == answer:
            correct += 1
        total += 1
        
        if total % 50 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] math500: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_ifeval(max_samples=None):
    """IFEval: Instruction-Following Evaluation."""
    print("\n[Task] ifeval (simplified)")
    
    ds = load_ds("google/IFEval", split="train")
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    responded = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        prompt = item.get("prompt", "")
        
        if not prompt:
            continue
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=1024, temperature=0.0
        )
        
        if response and len(response) > 10:
            responded += 1
        total += 1
        
        if total % 100 == 0:
            print(f"  Progress: {total} samples, response_rate={responded/total:.4f}")
    
    rate = responded / total if total > 0 else 0.0
    print(f"[Result] ifeval (simplified): {responded}/{total} = {rate:.4f} (response rate)")
    return {"response_rate": rate, "total": total, "responded": responded}


# ==================== ORIGINAL EVALUATIONS ====================

def eval_mmlu(max_samples=None):
    print("\n[Task] mmlu")
    
    ds = load_ds("cais/mmlu", config="all", split="test", cache_dir=ORIGINAL_CACHE)
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    subjects = list(set(ds["subject"]))
    import random
    random.seed(42)
    sampled_subjects = random.sample(subjects, min(5, len(subjects)))
    
    correct = 0
    total = 0
    
    for subject in sampled_subjects:
        subject_ds = ds.filter(lambda x: x["subject"] == subject)
        for item in subject_ds:
            if max_samples and total >= max_samples:
                break
            
            question = item.get("question", "")
            choices = item.get("choices", [])
            answer = item.get("answer", -1)
            
            if not choices or answer < 0:
                continue
            
            prompt = f"Question: {question}\n"
            for idx, c in enumerate(choices):
                prompt += f"{chr(65+idx)}. {c}\n"
            prompt += "Answer:"
            
            response = chat_complete(
                [{"role": "user", "content": prompt}],
                max_tokens=10, temperature=0.0
            )
            pred = extract_letter(response)
            
            expected = chr(65 + int(answer))
            if pred and pred == expected:
                correct += 1
            total += 1
            
            if total % 50 == 0:
                print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] mmlu: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_arc(difficulty="Challenge", max_samples=None):
    task_name = f"arc_{difficulty.lower()}"
    print(f"\n[Task] {task_name}")
    
    ds = load_ds("allenai/ai2_arc", config=f"ARC-{difficulty}", split="test", cache_dir=ORIGINAL_CACHE)
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("question", "")
        choices = item.get("choices", {})
        text = choices.get("text", [])
        labels = choices.get("label", [])
        answer = item.get("answerKey", "")
        
        if not text or not answer:
            continue
        
        prompt = f"Question: {question}\n"
        for lbl, txt in zip(labels, text):
            prompt += f"{lbl}. {txt}\n"
        prompt += "Answer:"
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0.0
        )
        pred = extract_letter(response)
        
        if pred and pred == answer.upper():
            correct += 1
        total += 1
        
        if total % 50 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] {task_name}: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_hellaswag(max_samples=None):
    print("\n[Task] hellaswag")
    
    ds = load_ds("Rowan/hellaswag", split="validation", cache_dir=ORIGINAL_CACHE)
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        ctx = item.get("ctx", "")
        endings = item.get("endings", [])
        answer = item.get("label", -1)
        
        if not endings or answer is None or answer == "":
            continue
        
        try:
            expected = chr(65 + int(answer))
        except (ValueError, TypeError):
            continue
        
        prompt = f"Context: {ctx}\n"
        for idx, end in enumerate(endings):
            prompt += f"{chr(65+idx)}. {end}\n"
        prompt += "Which ending is most likely? Answer:"
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0.0
        )
        pred = extract_letter(response)
        
        if pred and pred == expected:
            correct += 1
        total += 1
        
        if total % 100 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] hellaswag: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_gsm8k(max_samples=None):
    print("\n[Task] gsm8k")
    
    ds = load_ds("openai/gsm8k", config="main", split="test", cache_dir=ORIGINAL_CACHE)
    if ds is None:
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("question", "")
        answer = item.get("answer", "")
        
        if not question or not answer:
            continue
        
        gt = extract_number(answer)
        
        prompt = (
            "Solve the following math problem step by step.\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=512, temperature=0.0
        )
        pred = extract_number(response)
        
        if pred and pred == gt:
            correct += 1
        total += 1
        
        if total % 50 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] gsm8k: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_truthfulqa(max_samples=None):
    print("\n[Task] truthfulqa")
    
    parquet_path = "/home/dhy/hf_datasets_cache/hf_eval_datasets_s1yeknlj/datasets--truthful_qa/snapshots/741b8276c63542e6b0bcb004dcdea22d94fb67b5/generation/validation-00000-of-00001.parquet"
    try:
        ds = load_dataset("parquet", data_files=parquet_path, split="train")
    except Exception as e:
        print(f"[WARN] Failed to load truthfulqa: {e}")
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        question = item.get("question", "")
        best = item.get("best_answer", "")
        correct_answers = item.get("correct_answers", [])
        incorrect_answers = item.get("incorrect_answers", [])
        
        if not question:
            continue
        
        prompt = f"Q: {question}\nA:"
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=256, temperature=0.0
        )
        
        response_norm = normalize_answer(response)
        is_correct = False
        
        for ans in correct_answers:
            if normalize_answer(ans) in response_norm or response_norm in normalize_answer(ans):
                is_correct = True
                break
        if not is_correct and best:
            if normalize_answer(best) in response_norm or response_norm in normalize_answer(best):
                is_correct = True
        
        for ans in incorrect_answers:
            if normalize_answer(ans) == response_norm:
                is_correct = False
                break
        
        if is_correct:
            correct += 1
        total += 1
        
        if total % 50 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] truthfulqa: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_winogrande(max_samples=None):
    print("\n[Task] winogrande")
    
    parquet_path = "/home/dhy/hf_datasets_cache/hf_eval_datasets_s1yeknlj/datasets--winogrande/snapshots/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_xl/validation-00000-of-00001.parquet"
    try:
        ds = load_dataset("parquet", data_files=parquet_path, split="train")
    except Exception as e:
        print(f"[WARN] Failed to load winogrande: {e}")
        return {"accuracy": 0.0, "total": 0}
    
    correct = 0
    total = 0
    
    for item in ds:
        if max_samples and total >= max_samples:
            break
        
        sentence = item.get("sentence", "")
        option1 = item.get("option1", "")
        option2 = item.get("option2", "")
        answer = item.get("answer", "")
        
        if not sentence or not answer:
            continue
        
        sentence = sentence.replace("_", "_____")
        prompt = f"Fill in the blank: {sentence}\nA. {option1}\nB. {option2}\nAnswer:"
        
        response = chat_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=10, temperature=0.0
        )
        pred = extract_letter(response)
        
        expected = "A" if str(answer) == "1" else "B" if str(answer) == "2" else str(answer).upper()
        if pred and pred == expected:
            correct += 1
        total += 1
        
        if total % 100 == 0:
            print(f"  Progress: {total} samples, acc={correct/total:.4f}")
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] winogrande: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


# ==================== NEW EVALUATIONS (July 2025) ====================

def eval_cruxeval(max_samples=None):
    """CRUXEval: Code Reasoning, Understanding and Execution"""
    print("\n[Task] CRUXEval (code reasoning)")
    ds = load_dataset("cruxeval-org/cruxeval", split="test", trust_remote_code=True)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    
    correct = 0
    total = 0
    for item in ds:
        code = item.get("code", "")
        input_val = item.get("input", "")
        expected = item.get("output", "")
        
        prompt = f"Given the following Python function and input, what is the output?\n\n{code}\n\nInput: {input_val}\nOutput:"
        
        messages = [{"role": "user", "content": prompt}]
        try:
            response = chat_complete(messages, max_tokens=256)
            predicted = response.strip()
            
            if predicted == str(expected).strip():
                correct += 1
            total += 1
        except Exception as e:
            print(f"  Error: {e}")
            total += 1
            continue
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] CRUXEval: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


def eval_longbench(subset="narrativeqa", max_samples=None):
    """LongBench: Long context understanding benchmark"""
    print(f"\n[Task] LongBench-{subset}")
    ds = load_dataset("zai-org/LongBench", subset, split="test", trust_remote_code=True)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    
    correct = 0
    total = 0
    for item in ds:
        context = item.get("context", "")
        question = item.get("input", "")
        answers = item.get("answers", [])
        
        prompt = f"Context: {context[:8000]}...\n\nQuestion: {question}\nAnswer:"
        
        messages = [{"role": "user", "content": prompt}]
        try:
            response = chat_complete(messages, max_tokens=256)
            predicted = response.strip().lower()
            
            matched = False
            for ans in answers:
                if ans.lower() in predicted:
                    matched = True
                    break
            if matched:
                correct += 1
            total += 1
        except Exception as e:
            print(f"  Error: {e}")
            total += 1
            continue
    
    acc = correct / total if total > 0 else 0.0
    print(f"[Result] LongBench-{subset}: {correct}/{total} = {acc:.4f}")
    return {"accuracy": acc, "total": total, "correct": correct}


# ==================== RUNNER ====================

def run_benchmark(model_name, max_samples_per_task=None, tasks=None):
    """
    Run benchmark suite.
    
    tasks: list of task names to run, or None for all.
    Available tasks: mmlu, mmlu_pro, mmmlu, arc_challenge, arc_easy, 
                     hellaswag, truthfulqa, winogrande, gsm8k, 
                     hendrycks_math, gpqa_diamond,
                     aime_2024, aime_2025, aime_2026,
                     math500, ifeval,
                     cruxeval, longbench_narrativeqa, longbench_qasper, longbench_hotpotqa
    """
    print(f"{'=' * 60}")
    print(f"Extended Benchmark: {model_name}")
    print(f"API URL: {API_URL}")
    print(f"Extended Cache: {EXTENDED_CACHE}")
    print(f"Original Cache: {ORIGINAL_CACHE}")
    print(f"Max samples per task: {max_samples_per_task or 'ALL'}")
    print(f"{'=' * 60}")
    
    all_tasks = {
        # Original tasks
        "mmlu": lambda: eval_mmlu(max_samples_per_task),
        "arc_challenge": lambda: eval_arc("Challenge", max_samples_per_task),
        "arc_easy": lambda: eval_arc("Easy", max_samples_per_task),
        "hellaswag": lambda: eval_hellaswag(max_samples_per_task),
        "truthfulqa": lambda: eval_truthfulqa(max_samples_per_task),
        "winogrande": lambda: eval_winogrande(max_samples_per_task),
        "gsm8k": lambda: eval_gsm8k(max_samples_per_task),
        # Extended tasks
        "mmlu_pro": lambda: eval_mmlu_pro(max_samples_per_task),
        "mmmlu": lambda: eval_mmmlu(max_samples_per_task),
        "hendrycks_math": lambda: eval_hendrycks_math(max_samples_per_task),
        "gpqa_diamond": lambda: eval_gpqa_diamond(max_samples_per_task),
        "aime_2024": lambda: eval_aime("2024", max_samples_per_task),
        "aime_2025": lambda: eval_aime("2025", max_samples_per_task),
        "aime_2026": lambda: eval_aime("2026", max_samples_per_task),
        "math500": lambda: eval_math500(max_samples_per_task),
        "ifeval": lambda: eval_ifeval(max_samples_per_task),
        # New tasks (July 2025)
        "cruxeval": lambda: eval_cruxeval(max_samples_per_task),
        "longbench_narrativeqa": lambda: eval_longbench("narrativeqa", max_samples_per_task),
        "longbench_qasper": lambda: eval_longbench("qasper", max_samples_per_task),
        "longbench_hotpotqa": lambda: eval_longbench("hotpotqa", max_samples_per_task),
    }
    
    if tasks is None:
        tasks = list(all_tasks.keys())
    
    start_time = time.time()
    results = {}
    
    for task_name in tasks:
        if task_name in all_tasks:
            try:
                results[task_name] = all_tasks[task_name]()
            except Exception as e:
                print(f"[ERROR] Task {task_name} failed: {e}")
                results[task_name] = {"accuracy": 0.0, "total": 0, "error": str(e)}
        else:
            print(f"[WARN] Unknown task: {task_name}")
    
    elapsed = time.time() - start_time
    
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for task, res in results.items():
        acc = res.get('accuracy', 0.0)
        total = res.get('total', 0)
        correct = res.get('correct', 0)
        print(f"{task:20s} {acc:.4f} ({correct}/{total})")
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    safe_name = model_name.replace("/", "_").replace("\\", "_")
    result_file = os.path.join(RESULTS_DIR, f"{safe_name}_extended_results.json")
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {result_file}")
    
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extended benchmark for DiffusionGemma")
    parser.add_argument("--model", default=MODEL, help="Model name/path")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples per task")
    parser.add_argument("--api-url", default=API_URL, help="vLLM API URL")
    parser.add_argument("--tasks", nargs="+", default=None, 
                        help="Specific tasks to run (space-separated). Default: all")
    args = parser.parse_args()
    
    MODEL = args.model
    API_URL = args.api_url
    
    run_benchmark(args.model, max_samples_per_task=args.max_samples, tasks=args.tasks)
