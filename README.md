# Ukrainian grammatical error correction

The train dataset contains corrections from UA-GEC, skipping Fluency-related errors. The data visually matches `gec-only` data. So to split the train set into train and validation, I decided to use the UA-GEC annotations for splitting with better class distribution and make validation set with somewhat similar distribution as test. So I used Codex for counting the annotations and splitting itself. I got two documents: `sub_train.csv` and `sub_val.csv`.

The distribution looks like this:

