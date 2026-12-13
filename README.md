# Thou Art LM

A text-only fine-tune of a small open language model to answer in archaic English (the English of Shakespeare).

Built by Kevin and Sudarshan.

See [PLAN.md](PLAN.md) for the build plan and [notes/log.md](notes/log.md) for the full log.

## What we did

1. **Picked the models.** Students: Qwen3.5-2B and LiquidAI LFM3-1.7B. Teacher: Qwen3.5-9B, loaded in 4-bit on Kaggle (it does not fit an 8 GB laptop GPU).
2. **Baseline.** Asked both students to "answer in archaic English" with no training. Both can do the style when prompted, but with stock openers ("Hark!", "good sir") and grammar slips.
3. **Wrote a style guide and a rule check.** [notes/style_guide.md](notes/style_guide.md) has the rules and the teacher prompt. [src/rule_check.py](src/rule_check.py) counts archaic words and catches grammar errors ("thou has"), stock openers and overdone answers.
4. **Made training data (response distillation).** The 9B teacher answered 800 questions from Dolly in archaic English, with the rules and 3 example answers in its prompt ([src/kaggle_teacher.py](src/kaggle_teacher.py)). 275 answers passed the rule check.
5. **Trained with LoRA and QLoRA** ([src/train.py](src/train.py)). The student sees only the question, with no instructions, and learns to give the teacher's answer. Rank 16, all linear layers, 2 epochs, under 2 minutes per run on the laptop.
6. **Evaluated** ([src/eval.py](src/eval.py)) on 50 held-out questions: the base model with and without the archaic prompt against the tuned model with no prompt, plus a blind A/B sheet.
7. **Also tried self-distillation**: Qwen3.5-2B as its own teacher.

## Results so far

Qwen3.5-2B, 50 test questions:

| Model | Prompt | Rule-check pass rate | Stock openers |
|---|---|---|---|
| Base | none | 0.00 | 0 |
| Base | "answer in archaic English" | 0.34 | 14 |
| LoRA, 9B teacher | none | 0.34 | 0 |
| QLoRA, 9B teacher | none | 0.32 | 0 |

- Fine-tuning works: with no prompt, the tuned model writes archaic English and beats the prompted base in 38 of 50 A/B pairs (first-pass judgement, not fully blind).
- QLoRA halves training memory (2.3 GB vs 4.5 GB) for about the same quality.
- Qwen3.5-2B learns better than LFM3-1.7B.
- The 9B teacher gives more correct answers than the 2B teaching itself, but lighter archaic style.
- Fine-tuning changes the style, not the knowledge: wrong facts stay wrong.

Next: DPO.

## Credits and licence

Training prompts come from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) by Databricks, licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Parts of it include material from Wikipedia (© Wikipedia editors and contributors, CC BY-SA 3.0). Any dataset we publish that is built from these prompts is released under CC BY-SA 3.0.
