"""Train the two stages of Bootstrapped On-Policy Distillation."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def read_data(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("problem", "solution")
        ):
            raise ValueError(f"{path}:{number}: expected nonempty problem and solution strings")
        rows.append(row)
    if not rows:
        raise ValueError("The training file has no examples.")
    return rows


def prompt(tokenizer, problem, solution=None):
    content = f"Problem: {problem}"
    if solution is not None:
        content += (
            f"\n\nReference solution:\n{solution}\n\n"
            "Use the reference to understand the reasoning, then solve in your own words."
        )
    content += "\n\n" + r"Please reason step by step, and put your final answer within \boxed{}."
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@contextmanager
def teacher_adapter(model, stage):
    if stage == 1:
        with model.disable_adapter():
            yield
    else:
        model.set_adapter("teacher")
        try:
            yield
        finally:
            model.set_adapter("default")


def completion_logits(model, prompt_ids, completion_ids):
    # Logit at position prompt_length - 1 predicts the first generated token.
    output = model(
        input_ids=torch.cat((prompt_ids, completion_ids), dim=1),
        logits_to_keep=completion_ids.size(1) + 1,
        use_cache=False,
    )
    return output.logits[:, :-1].float()


def distillation_loss(student_logits, teacher_logits, temperature, clip):
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)
    contributions = teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)
    if clip > 0:
        contributions = contributions.clamp(max=clip)
    return contributions.sum(dim=-1).mean()


def train_stage(args, rows, stage, teacher_path=None):
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    if base.config.model_type != "qwen3":
        raise ValueError("This implementation expects a Qwen3 causal LM.")
    model = get_peft_model(base, LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    ))
    if teacher_path is not None:
        model.load_adapter(str(teacher_path), adapter_name="teacher", is_trainable=False)
        model.set_adapter("default")
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0)
    steps = args.stage1_steps if stage == 1 else args.stage2_steps
    clip = args.stage1_clip if stage == 1 else args.stage2_clip
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    indices = []

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accumulation_steps):
            if not indices:
                indices = list(range(len(rows)))
                rng.shuffle(indices)
            row = rows[indices.pop()]
            student = prompt(tokenizer, row["problem"])
            teacher = prompt(tokenizer, row["problem"], row["solution"]) if stage == 1 else student
            if max(len(student), len(teacher)) + args.max_new_tokens > base.config.max_position_embeddings:
                raise ValueError("Prompt plus generation budget exceeds the model context length.")
            student = torch.tensor([student], device=device)
            teacher = torch.tensor([teacher], device=device)
            model.eval()
            with torch.no_grad():
                rollout = model.generate(
                    input_ids=student,
                    attention_mask=torch.ones_like(student),
                    pad_token_id=pad_id,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    use_cache=True,
                )
                completion = rollout[:, student.size(1):]
                with teacher_adapter(model, stage):
                    targets = completion_logits(model, teacher, completion)
            model.train()
            predictions = completion_logits(model, student, completion)
            loss = distillation_loss(predictions, targets, args.temperature, clip)
            (loss / args.accumulation_steps).backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(trainable, 0.1, error_if_nonfinite=True)
        optimizer.step()
        print(f"stage {stage} | step {step}/{steps} | loss {total / args.accumulation_steps:.5f}", flush=True)

    destination = args.output_dir / f"stage{stage}"
    model.save_pretrained(destination, selected_adapters=["default"])
    tokenizer.save_pretrained(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stage1-steps", type=int, default=100)
    parser.add_argument("--stage2-steps", type=int, default=100)
    parser.add_argument("--stage1-clip", type=float, default=0.05)
    parser.add_argument("--stage2-clip", type=float, default=0.05)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.stage1_steps, args.stage2_steps, args.accumulation_steps,
           args.max_new_tokens, args.rank, args.alpha) < 1:
        parser.error("Step counts, generation length, rank and alpha must be positive.")
    if not (args.temperature > 0 and 0 < args.top_p <= 1 and args.top_k >= 0
            and args.learning_rate > 0 and min(args.stage1_clip, args.stage2_clip) >= 0):
        parser.error("Invalid sampling, learning rate or loss clipping setting.")
    rows = read_data(args.data)
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Choose a new or empty output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    teacher = train_stage(args, rows, 1)
    train_stage(args, rows, 2, teacher_path=teacher)


if __name__ == "__main__":
    main()
