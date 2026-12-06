# Bootstrapped On-Policy Distillation

[Paper](https://arxiv.org/abs/2611.13680)

BOPD uses reference solutions to train a teacher, then distills that teacher into a fresh student using only the problem and student-generated prefix.

1. **Stage I (OPSD).** The trainable student starts from the base model. The frozen base model scores the student's generated tokens with access to the reference solution. Save the resulting student adapter as the bootstrapped teacher.
2. **Stage II (BOPD).** Initialize a fresh student from the same base model and freeze the Stage I adapter as the teacher. Both models see the problem and the same student-generated prefix. The teacher's prompt omits the reference solution.

At every generated token, both stages minimize the full-vocabulary forward KL, `KL(teacher || student)`. The teacher is evaluated without gradients. The two stages can independently cap individual vocabulary contributions before summing them. Set the corresponding clip argument to zero for unclipped KL.

## Quick start

Use Python 3.10–3.13. The script uses Hugging Face Transformers generation and LoRA on one device. CUDA runs use bfloat16 and require a GPU that supports it.

```bash
pip install -r requirements.txt
python train.py --model Qwen/Qwen3-0.6B --data example.jsonl \
  --output-dir outputs/smoke --stage1-steps 1 --stage2-steps 1 \
  --max-new-tokens 16 --rank 8 --alpha 16
```

For training, supply a UTF-8 JSONL file with one `{"problem": "...", "solution": "..."}` object per line. Both stages use the supplied problems. The reference solution is used during Stage I. Stage I saves its adapter under `stage1/` and Stage II saves the final adapter under `stage2/`. Load either adapter with PEFT on the same base model and revision.

```bash
python train.py --model Qwen/Qwen3-4B --data math_train.jsonl \
  --output-dir outputs/bopd --stage1-steps 100 --stage2-steps 100
```

This reference implementation demonstrates the training algorithm with one rollout per microbatch, a constant learning rate, and no distributed runtime. Use `--accumulation-steps` to average multiple rollouts before each update. Run `python train.py --help` for all options.

## Citation

```bibtex
@article{wu2026bopd,
  title={Bootstrapped On-Policy Distillation},
  author={Wu, Yue and Zhou, Xueyu and Hu, Yangrong and Huang, Jian},
  journal={arXiv preprint arXiv:2611.13680},
  year={2026}
}
```

Released under the [MIT License](LICENSE).
