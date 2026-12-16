
from datasets import load_dataset


DATASET_CONFIGS = {
    "sst2": {
        "name": "nyu-mll/glue",
        "subset": "sst2",
        "text_columns": ["sentence"],
        "label_column": "label",
        "task_type": "sequence_classification",
    },
    "mnli": {
        "name": "nyu-mll/glue",
        "subset": "mnli",
        "text_columns": ["premise", "hypothesis"],
        "label_column": "label",
        "task_type": "sequence_classification",
    },
    "conll2003": {
        "name": "eriktks/conll2003",
        "subset": None,
        "text_columns": ["tokens"],
        "label_column": "ner_tags",
        "task_type": "token_classification",
    },
}



def load_raw_dataset(dataset_name):
    """
    Download and load a dataset from Hugging Face.
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASET_CONFIGS[dataset_name]

    if dataset_name == "conll2003":
        dataset = load_dataset(
            config["name"],
            revision="refs/pr/15"
        )
    elif config["subset"] is None:
        dataset = load_dataset(config["name"])
    else:
        dataset = load_dataset(
            config["name"],
            config["subset"]
        )

    return dataset


def tokenize_sequence_dataset(dataset, tokenizer, dataset_name,
                              max_length=256):
    """
    Tokenize SST-2 or MNLI.
    """
    config = DATASET_CONFIGS[dataset_name]
    text_columns = config["text_columns"]

    def tokenize_batch(examples):
        if len(text_columns) == 1:
            return tokenizer(
                examples[text_columns[0]],
                truncation=True,
                padding=False,
                max_length=max_length
            )

        return tokenizer(
            examples[text_columns[0]],
            examples[text_columns[1]],
            truncation=True,
            padding=False,
            max_length=max_length
        )

    tokenized = {}

    for split_name, split_data in dataset.items():
        tokenized[split_name] = split_data.map(
            tokenize_batch,
            batched=True
        )

    return tokenized


def tokenize_conll_dataset(dataset, tokenizer, max_length=256):
    """
    Tokenize CoNLL-2003 and align NER labels.

    Only the first subtoken of each word receives its
    original NER label. Remaining subtokens receive -100.
    """
    first_split = next(iter(dataset.keys()))

    label_names = dataset[first_split].features[
        "ner_tags"
    ].feature.names

    def tokenize_batch(examples):
        tokenized = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            padding=False,
            max_length=max_length
        )

        aligned_labels = []

        for batch_index, word_labels in enumerate(
            examples["ner_tags"]
        ):
            word_ids = tokenized.word_ids(
                batch_index=batch_index
            )

            previous_word_id = None
            label_ids = []

            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(-100)

                elif word_id != previous_word_id:
                    label_ids.append(word_labels[word_id])

                else:
                    label_ids.append(-100)

                previous_word_id = word_id

            aligned_labels.append(label_ids)

        tokenized["labels"] = aligned_labels

        return tokenized

    tokenized = {}

    for split_name, split_data in dataset.items():
        tokenized[split_name] = split_data.map(
            tokenize_batch,
            batched=True
        )

    return tokenized, label_names




def load_and_tokenize(
    dataset_name,
    tokenizer,
    max_length=256,
    max_samples=None,
    seed=42
):
    """
    Load and tokenize a dataset.

    If max_samples is specified, select a reproducible random
    sample without replacement from each split.
    Original dataset indices are retained as `example_index`.
    """
    raw_dataset = load_raw_dataset(dataset_name)

    if max_samples is not None:
        sampled_dataset = {}

        for split_name, split_data in raw_dataset.items():
            split_data = split_data.add_column(
                "example_index",
                list(range(len(split_data)))
            )

            sampled = split_data.shuffle(seed=seed).select(
                range(min(max_samples, len(split_data)))
            )

            sampled_dataset[split_name] = sampled

        raw_dataset = sampled_dataset

    if DATASET_CONFIGS[dataset_name]["task_type"] == "token_classification":
        return tokenize_conll_dataset(
            raw_dataset,
            tokenizer,
            max_length
        )

    return tokenize_sequence_dataset(
        raw_dataset,
        tokenizer,
        dataset_name,
        max_length
    )
