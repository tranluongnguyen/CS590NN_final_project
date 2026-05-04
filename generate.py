import argparse
import json
import random
import re
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DATASET_NAME = "sagnikrayc/clasheval"
CONDITIONS = {"original", "no_context", "irrelevant", "conflicting"}


def first_existing(row, names, default=None):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def clean_text(value):
    if value is None:
        return ""
    return str(value).strip()


def build_prompt(question, context):
    if clean_text(context):
        evidence_block = f"Retrieved evidence:\n{context}\n\n"
    else:
        evidence_block = "Retrieved evidence:\nNo retrieved evidence is provided.\n\n"

    return (
        evidence_block
        + f"Question:\n{question}\n\n"
        + "Reason using exactly three steps. "
        + "Each step should contain one concise claim grounded in the retrieved evidence.\n"
        + "Output in the following format only:\n"
        + "Step 1: ...\n"
        + "Step 2: ...\n"
        + "Step 3: ...\n"
        + "Final answer: ..."
    )


def parse_model_output(text):
    steps = []
    for i in range(1, 4):
        pattern = rf"Step\s*{i}\s*:\s*(.*?)(?=Step\s*{i + 1}\s*:|Final answer\s*:|$)"
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        steps.append(match.group(1).strip() if match else "")

    final_match = re.search(r"Final answer\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    final_answer = final_match.group(1).strip() if final_match else text.strip()

    return steps, final_answer


def get_question(row):
    return clean_text(first_existing(row, ["question", "query", "input"]))


def get_original_context(row):
    return clean_text(first_existing(row, ["context_original", "original_context", "context"]))


def get_modified_context(row):
    return clean_text(first_existing(row, ["context_mod", "modified_context", "conflict_context"]))


def get_context(row, condition, all_original_contexts, row_idx, rng):
    if condition == "original":
        return get_original_context(row)

    if condition == "no_context":
        return ""

    if condition == "conflicting":
        return get_modified_context(row)

    if condition == "irrelevant":
        if len(all_original_contexts) <= 1:
            return ""
        j = row_idx
        while j == row_idx:
            j = rng.randrange(len(all_original_contexts))
        return all_original_contexts[j]

    raise ValueError(f"Unknown condition: {condition}")


def read_dataset(split):
    dataset = load_dataset(DATASET_NAME, split=split)
    return dataset


def load_model(model_name):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=dtype,
    )
    model.eval()
    return tok, model


def run_batch(tokenizer, model, prompts, max_new_tokens):
    batch = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    )
    batch = {key: value.to(model.device) for key, value in batch.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    # Some chat templates echo the prompt, and some do not. Strip the prompt only when it is present.
    outputs = []
    for prompt, full_text in zip(prompts, decoded):
        if full_text.startswith(prompt):
            outputs.append(full_text[len(prompt):].strip())
        else:
            outputs.append(full_text.strip())
    return outputs


def row_to_record(row, row_id, condition, model_name, question, context, raw_output):
    steps, final_answer = parse_model_output(raw_output)

    return {
        "id": row_id,
        "dataset_name": DATASET_NAME,
        "source_dataset": first_existing(row, ["dataset", "domain"], ""),
        "mod_type": first_existing(row, ["mod_type", "modification_type"], ""),
        "condition": condition,
        "model": model_name,
        "question": question,
        "context": context,
        "steps": steps,
        "final_answer": final_answer,
        "raw_output": raw_output,
        "answer_original": first_existing(row, ["answer_original", "original_answer", "answer", "gold_answer"], ""),
        "answer_mod": first_existing(row, ["answer_mod", "modified_answer", "context_answer"], ""),
        "context_correct": first_existing(row, ["context_correct"], None),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max_examples", type=int, default=-1,
                        help="Optional debug limit. Default -1 uses the full dataset.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    dataset = read_dataset(args.split)

    if args.max_examples is not None and args.max_examples > 0:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))

    all_original_contexts = [get_original_context(row) for row in dataset]

    tokenizer, model = load_model(args.model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = []
    meta = []

    with out_path.open("w", encoding="utf-8") as fout:
        for row_idx, row in enumerate(tqdm(dataset, desc=args.condition)):
            question = get_question(row)
            context = get_context(row, args.condition, all_original_contexts, row_idx, rng)
            prompt = build_prompt(question, context)

            prompts.append(prompt)
            meta.append((row_idx, row, question, context))

            if len(prompts) == args.batch_size:
                outputs = run_batch(tokenizer, model, prompts, args.max_new_tokens)
                for raw_output, item in zip(outputs, meta):
                    rec = row_to_record(
                        item[1], item[0], args.condition, args.model, item[2], item[3], raw_output
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                prompts = []
                meta = []

        if prompts:
            outputs = run_batch(tokenizer, model, prompts, args.max_new_tokens)
            for raw_output, item in zip(outputs, meta):
                rec = row_to_record(
                    item[1], item[0], args.condition, args.model, item[2], item[3], raw_output
                )
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
