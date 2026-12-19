# Ukrainian grammatical error correction
- Vladyslav Cherniuk

GitHib repo: https://github.com/Kofful/gec-ukr

HuggingFace model: https://huggingface.co/Kofful/gec-ukr

The train dataset contains corrections from UA-GEC, skipping Fluency-related errors. The data visually matches `gec-only` data. So to split the train set into train and validation, I decided to use the UA-GEC annotations for splitting with better class distribution and make validation set with somewhat similar distribution as test. So I used Codex for counting the annotations and splitting itself. I got two documents: `sub_train.csv` and `sub_val.csv`. Also, I got `sub_train_weights.json` with weights for each specific training sample to use later.

The distribution looks like this:

| Label | TRAIN count (%) | TEST matched count (%) | sub_train count (%) | sub_val count (%) |
|---|---:|---:|---:|---:|
| G/Aspect | 54 (0.26%) | 6 (0.25%) | 48 (0.26%) | 6 (0.26%) |
| G/Case | 1608 (7.78%) | 130.25 (5.32%) | 1487 (8.08%) | 121 (5.33%) |
| G/Comparison | 81 (0.39%) | 5.5 (0.22%) | 76 (0.41%) | 5 (0.22%) |
| G/Conjunction | 242 (1.17%) | 16 (0.65%) | 227 (1.23%) | 15 (0.66%) |
| G/Gender | 362 (1.75%) | 25.5 (1.04%) | 338 (1.84%) | 24 (1.06%) |
| G/Number | 251.5 (1.22%) | 24.5 (1.00%) | 228.5 (1.24%) | 23 (1.01%) |
| G/Other | 132 (0.64%) | 4.5 (0.18%) | 128 (0.70%) | 4 (0.18%) |
| G/PartVoice | 63 (0.30%) | 5 (0.20%) | 58 (0.32%) | 5 (0.22%) |
| G/Participle | 0 (0.00%) | 1 (0.04%) | 0 (0.00%) | 0 (0.00%) |
| G/Particle | 43 (0.21%) | 1.5 (0.06%) | 42 (0.23%) | 1 (0.04%) |
| G/Prep | 292 (1.41%) | 45.25 (1.85%) | 250 (1.36%) | 42 (1.85%) |
| G/Tense | 89 (0.43%) | 24.5 (1.00%) | 66 (0.36%) | 23 (1.01%) |
| G/UngrammaticalStructure | 602 (2.91%) | 95.75 (3.91%) | 513 (2.79%) | 89 (3.92%) |
| G/VerbAForm | 19 (0.09%) | 4.5 (0.18%) | 15 (0.08%) | 4 (0.18%) |
| G/VerbVoice | 155.5 (0.75%) | 18.75 (0.77%) | 138.5 (0.75%) | 17 (0.75%) |
| Punctuation | 11375 (55.05%) | 1405.5 (57.44%) | 10071 (54.75%) | 1304 (57.44%) |
| Spelling | 5294 (25.62%) | 633 (25.87%) | 4707 (25.59%) | 587 (25.86%) |

Then I tried fitting the `Qwen3-4B-Instruct-2507` model into my GPU - RTX 5070 Mobile. For that, I used quantization from `bitsandbytes` to NF4. This way, the pre-trained model with LoRA adapter was just 2.54 GB. Also, to be able to run training even with LoRA, I needed to decrease the number of max tokens. I noticed that most of the samples have clear paragraphs. So I've changed the sub_train example preparation to split every example that is longer than `MAX_TOKENS` into smaller examples by newline instead of skipping the example entirely. With `MAX_TOKENS=1024` I was able to run training on my GPU and kept 4820 paragraphs, skipping only 142 the longest ones.

![paragraphs.png](data/images/paragraphs.png)

While trying to run evaluations, I decided to decrease the number of samples for validation and select only half of the shortest ones. After that, I've run the baseline validation.

![baseline.png](data/images/baseline.png)

Then I've run just one epoch of training with LoRA and received the following metrics.

![qwen_lora.png](data/images/qwen_lora.png)

After that, I wanted to take class distribution into account, so I've implemented a Trainer subclass that used the weights of documents.

![qwen_weighted_lora.png](data/images/qwen_weighted_lora.png)

This has worsened both Precision and Recall. I suppose, it's because by increasing the whole sample weight we didn't increase the weight of specific classes in the sample. So I've changed the model back to have no weights per sample.

Having Recall much lower than Precision on all models, I decided to make model do more corrections than it does now. To achieve this, I added token weights for each changed token in the training data. This way, the model will be penalized more for the parts where the changes must be made then for the unchanged parts.

![qwen_token_weighted_lora.png](data/images/qwen_token_weighted_lora.png)

This has improved Recall much and led to higher Edit F1 score.

Also, as I evaluated only on the shortest examples in the validation set, I missed that I didn't process long rows, and they would worsen the metrics. So I've added splitting them into paragraphs the same way it was done for training data, but I also split paragraphs by sentences additionally and formed batches of them as well to not miss longer sentences that potentially contain more corrections.

I did not compare metrics here because here I took the whole validation set instead only half of it. So the final submission on Kaggle had Edit F1 0.55:

![submission.png](data/images/submission.png)