# Patois sources (checked 2026-12-12, project parked)

The project switched to archaic English on 2026-12-12 because of the gap described below. Kept for a later Patois project.

Short version: there is no big, free Patois-English parallel corpus. Real Patois exists only in small pieces. So the plan stays: rewrite English Q&A into Patois, and use the real Patois below as reference, few-shot examples and test material, not as bulk training data.

| Source | What it is | Size | Licence / terms | Use for us |
|---|---|---|---|---|
| [JamPatoisNLI](https://huggingface.co/datasets/Ruth-Ann/jampatoisnli) (Armstrong, Hewitt, Manning, EMNLP Findings 2022, [paper](https://arxiv.org/abs/2212.03419)) | NLI dataset; premises are real Patois, 97% from Twitter, rest from literature and a cultural site | 650 examples (250 train, 200 val, 200 test) | check the dataset card before use | real informal Patois: style reference, few-shot examples for the rewrite prompt, judge reference |
| [CreoleVal](https://arxiv.org/abs/2310.19567) and [Kreyòl-MT](https://arxiv.org/abs/2405.05376) | creole NLP benchmarks, including machine translation | unknown for Jamaican | check repos | not yet checked whether Jamaican (`jam`) is included; MT data is mostly Bible text |
| [Di Jamiekan Nyuu Testiment](https://www.bible.com/versions/476) (2012) | New Testament in Jamaican Patois, on YouVersion | full New Testament | © Bible Society of the West Indies; no reuse licence found | reading only. Do not train on it without permission. Religious register and a phonetic spelling (Cassidy/JLU: "Jamiekan") unlike everyday writing |
| Jamaican music transcription dataset ([paper](https://arxiv.org/abs/2507.16834)) | 5,110 recordings with Patois transcriptions | about 42.6 h audio | not checked; availability not confirmed | lyrics text could be a reference; check before use |
| Jamaican news (Gleaner, Observer) | mostly standard English | large | site terms | weak: Patois only in quotes and some columns |
| Social media, YouTube transcripts | most informal real speech | large | platform terms usually forbid scraping | skip unless a clean, permitted route exists |

## Spelling

Two written styles exist:
- Phonetic (Cassidy/JLU), used in the Bible translation: "Jamiekan", "wi", "dem".
- Informal, English-based, used on social media: "Jamaican", "mi", "yuh", "wah gwaan".

Default for Wagwan LM: informal, since that is what people actually type. Write it in the style guide.

## Still to check

- Licence on the JamPatoisNLI dataset card.
- Whether CreoleVal or Kreyòl-MT include Jamaican and under what licence.
- Terms of the model that rewrites the answers into Patois.

## Anthropic terms (checked 2026-12-12): Claude cannot write the training data

- Usage Policy (effective Dec 8, 2026), "Do Not Abuse Our Platform": do not "use outputs to train an AI model (e.g., \"model scraping\" or \"model distillation\") without prior authorization from Anthropic". No exception for research or small models.
- Consumer Terms, section 3: no using the services "to develop or train any artificial intelligence or machine learning algorithms or models".
- Commercial Terms (API), D.4: no training competing AI models "except as expressly approved by Anthropic".
- Result: Claude outputs are out as training data unless Anthropic gives written permission. Use an open-weight model whose licence allows training on its outputs (Qwen3.5 is Apache 2.0) as the teacher.

## Dolly licence (checked 2026-12-12)

- `databricks/databricks-dolly-15k` is CC BY-SA 3.0, "for any purpose, whether academic or commercial". Some parts copy Wikipedia text, also CC BY-SA 3.0.
- What it means for us: credit Databricks (and Wikipedia) if we publish anything built from it. Share-alike: a published dataset made from it (prompts plus teacher answers) must also be CC BY-SA 3.0.
- Use the prompts that need no reference passage: categories `open_qa`, `general_qa`, `brainstorming`, `creative_writing`, `classification`. Skip `closed_qa`, `summarization`, `information_extraction`: they come with a Wikipedia passage in the `context` field.
