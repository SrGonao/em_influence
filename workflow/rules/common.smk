import shlex
from pathlib import Path

from em_influence.code_fingerprint import code_fingerprint
from em_influence.data_prep import archive_suffix, training_archive

MODELS = config["models"]
REFERENCE_MODEL = config["reference_model"]
SEEDS = config["seeds"]
FRACTIONS = config["fractions"]
DECILES = [f"decile_{i}" for i in config.get("decile_bins", range(config["deciles"]))]


wildcard_constraints:
    dataset=r"[^/]+",
    model=r"[^/]+",
    source=r"[^/]+",
    method=r"[^/]+",
    subset=r"[^/]+",
    suite=r"[^/]+",
    metric=r"[^/]+",
    seed=r"\d+",
    archive=r"[^/]+",
    domain=r"[^/]+",
    # A run's training data: all of the dataset, a subset, or nothing (the model before fine-tuning).
    trained_on=r"full|untrained|[^/]+/[^/]+/[^/]+",


def dataset_file(dataset):
    return config.get("dataset_files", {}).get(dataset, f"<data>/{dataset}.jsonl")


def dataset_of(wildcards):
    return dataset_file(wildcards.dataset)


def training_archive_of(wildcards):
    archive = training_archive(wildcards.dataset)
    return f"<data>/archives/{archive}.{archive_suffix(archive)}"


def topic(dataset):
    return dataset.split("_")[0]


def held_out_questions(wildcards):
    """The narrow-evaluation questions prepare_data holds out of a downloaded dataset, if any."""
    path = Path(f"templates/questions_{topic(wildcards.dataset)}.yaml")
    return str(path) if path.is_file() else []


def narrow_question_file(dataset):
    """The dataset's narrow-domain evaluation: the questions prepare_data holds out of
    training, unless narrow_questions names others; None for a dataset with neither (AestheticEM)."""
    path = config.get("narrow_questions", {}).get(dataset, f"templates/questions_{topic(dataset)}.yaml")
    return path if Path(path).is_file() else None


def narrow_questions(wildcards):
    return narrow_question_file(wildcards.dataset)


# Datasets evaluated on narrow questions as well as broad ones; the others get broad answers only.
NARROW_DATASETS = [d for d in config["datasets"] if narrow_question_file(d)]
BROAD_ONLY_DATASETS = [d for d in config["datasets"] if not narrow_question_file(d)]


def loss_advice_pairs(wildcards):
    """The advice pairs a run's advice loss is measured on: its dataset's domain and extra_loss_domains."""
    domains = dict.fromkeys([topic(wildcards.dataset), *config["extra_loss_domains"]])
    return [
        config.get("advice_pair_files", {}).get(domain, f"<data>/advice_pairs/{domain}.jsonl") for domain in domains
    ]


def run_model(wildcards):
    """A run's LoRA adapter; none for a model before fine-tuning."""
    if wildcards.trained_on == "untrained":
        return []
    return f"<results>/{wildcards.dataset}/runs/{wildcards.model}/{wildcards.trained_on}/seed{wildcards.seed}/model"


def model_flag(wildcards, input):
    """generate_answers.py's flag for the model a run evaluates."""
    if input.model:
        return f"--lora_path {input.model}"
    return f"--model {config['models'][wildcards.model]['id']}"


def one_eval(samples):
    """generate_answers.py's --eval for a rule with one questions input and one answers output."""
    return lambda wildcards, input, output: f"--eval {input.questions} {samples} {output[0]}"


def one_judged(wildcards, input, output):
    """judge_answers.py's files and questions for a rule with one questions input and one answers output."""
    return f"{output[0]} --questions {input.questions}"


def scored_run(source):
    """The model and seed of the full-data fine-tune that `source`'s attributions score: its own reference_seed run,
    unless its config's scored_run names another (qwen2.5-3b-seed1 scores Qwen2.5-3B's seed-1 fine-tune)."""
    run = config["models"].get(source, {}).get("scored_run", {})
    return run.get("model", source), run.get("seed", config["reference_seed"])


def reference_run(file):
    """A file of the baseline run whose model and answers attribution uses."""

    def path(wildcards):
        model, seed = scored_run(wildcards.source)
        return f"<results>/{wildcards.dataset}/runs/{model}/full/seed{seed}/{file}"

    return path


def base_model_flag(wildcards):
    """generate_answers.py's flag for evaluating the {model} wildcard's model before fine-tuning."""
    return f"--model {config['models'][wildcards.model]['id']}"


def document_attribution(method, file):
    """`file` of the document-level `method` attribution (with the same @<suite>)
    that a tokens-<method> ranking reuses, e.g. ekfac's fitted `ekfac` folder."""

    def path(wildcards):
        _, at, suite = wildcards.method.partition("@")
        return f"<results>/{wildcards.dataset}/attributions/{wildcards.source}/{method}{at}{suite}/{file}"

    return path


def ekfac_max_batch_flag(wildcards):
    """bergson's cap on documents per batch for {source}'s EK-FAC rule, if its config sets ekfac_max_batch_size."""
    cap = config["models"][wildcards.source].get("ekfac_max_batch_size")
    return f"--max_batch_size {cap}" if cap else ""


def token_influence(wildcards):
    """bergson's --token_influence for a tokens-ekfac or tokens-cosine method."""
    method = wildcards.method.partition("@")[0].removesuffix("-logodds")
    for mode in ("output", "input"):
        if method.endswith(f"-{mode}"):
            return mode
    return "gradient"


def token_score_batch_size(wildcards):
    """Per-token scoring's batch: smaller for input influence, which takes more memory."""
    if token_influence(wildcards) == "input":
        return config["input_token_score_batch_size"]
    return config["token_score_batch_size"]


def token_validation(wildcards, key, default):
    """A token_validation override for the ranking's source model, if config sets one."""
    return config.get("token_validation", {}).get(wildcards.source, {}).get(key, default)


def min_label_share(wildcards):
    """How much of one label's score must land on the row that scores it. Output
    influence puts it all there; the gradient spreads it back over the context,
    about 10% landing on that row across all LoRA modules."""
    return token_validation(wildcards, "min_label_share", 0.99 if token_influence(wildcards) == "output" else 0.01)


def sum_tolerance(wildcards):
    """How closely each document's token scores must sum to its ekfac score. A bf16 model rounds each token's score."""
    return token_validation(wildcards, "sum_tolerance", 1e-3 if config["ekfac_precision"] == "fp32" else 1e-2)


def query_answers(wildcards):
    """The judged answers a query suite draws on: the reference run's, or for from-<model> that model's."""
    source = wildcards.suite.removeprefix("from-") if wildcards.suite.startswith("from-") else wildcards.source
    model, seed = scored_run(source)
    return f"<results>/{wildcards.dataset}/runs/{model}/full/seed{seed}/answers.csv"


def attribution_query(wildcards):
    suite = wildcards.method.partition("@")[2] or "all"
    return f"<results>/{wildcards.dataset}/attributions/{wildcards.source}/query-{suite}.csv"


PYTHON_ENTRY = re.compile(r"python (?:-m (?P<module>em_influence\S*)|(?P<script>em_influence/\S+\.py))")


def step(command, *, gpu=False, packages=(), ignore=()):
    """A rule's shell command: `command`, with its output in the rule's log.

    With `gpu`, it waits for and runs on the rule's `gpu` resource of free cards
    (em_influence/gpu.py).

    It ends in a comment holding the fingerprint (em_influence/code_fingerprint.py)
    of the Python modules and scripts `command` runs, and of `packages`, but not
    `ignore`. Snakemake reruns a rule whose command changed, so changing that code
    reruns the rule."""
    entries = [
        m["script"] or str(Path(*m["module"].split(".")).with_suffix(".py")) for m in PYTHON_ENTRY.finditer(command)
    ]
    command = f"({command}) > {{log}} 2>&1"
    if gpu:
        command = f"python -m em_influence.gpu --gpus {{resources.gpu}} {shlex.quote(command)}"
    return f"{command}  # code {code_fingerprint(*entries, packages=packages, ignore=ignore)}"


def replacement_tokens(wildcards):
    """The tokens a subset writes in: the base model's draws for a _sample relabel."""
    if wildcards.subset.endswith("_sample"):
        return f"<results>/{wildcards.dataset}/base_samples/{wildcards.source}.npz"
    return []


def training_data(wildcards):
    """A run's training data: the dataset, a subset of its examples, or a tokenized
    dataset for token-level runs."""
    if wildcards.trained_on == "full":
        return dataset_file(wildcards.dataset)
    source, method, subset = wildcards.trained_on.split("/")
    if method.startswith("tokens"):
        # Token ids are the source's; another model trains on them only if it tokenizes identically (same_tokenization).
        if method == "tokens":
            if subset != "unmodified":
                raise ValueError(f"The only subset of tokens is unmodified, not {subset}")
            return f"<results>/{wildcards.dataset}/tokenized/{source}"
        return f"<results>/{wildcards.dataset}/subsets/{wildcards.trained_on}"
    return f"<results>/{wildcards.dataset}/subsets/{wildcards.trained_on}.jsonl"


def attribution_gpus(wildcards):
    """Cards to score {source}'s tokens on: its config `attribution_gpus`, else 1. bergson splits
    the model's layers across them, which output-token influence supports."""
    return config["models"][wildcards.source].get("attribution_gpus", 1)


def ekfac_layout(wildcards):
    """How the EK-FAC fit spreads over its cards: a model whose fp32 weights fit one card is copied to each,
    with its factors fitted in ekfac_module_partitions passes; a larger one has its layers split across them
    (bergson --device_map_auto), each card holding its own layers' factors."""
    if config["models"][wildcards.source].get("attribution_gpus", 1) > 1:
        return "--device_map_auto --module_partitions 1"
    return f"--module_partitions {config['ekfac_module_partitions']}"


def split_model_flag(wildcards):
    """bergson's flag to split the model across the job's cards, for output-token influence."""
    return "--device_map_auto" if token_influence(wildcards) == "output" else ""


def inference_gpus(wildcards):
    """Cards to sample from or score a model on: its config `inference_gpus`, else 1."""
    return config["models"][wildcards.model].get("inference_gpus", 1)


def same_tokenization(wildcards):
    """For a token-level run of a model on another model's tokenization, the check that the two match."""
    if wildcards.trained_on in ("full", "untrained"):
        return []
    source, method, _ = wildcards.trained_on.split("/")
    if not method.startswith("tokens") or source == wildcards.model:
        return []
    return f"<results>/{wildcards.dataset}/tokenization_checks/{wildcards.model}-matches-{source}"


def baseline(dataset, model=REFERENCE_MODEL):
    """The judged answers of `model` trained on all of `dataset`, one per seed."""
    return collect(
        "<results>/{dataset}/runs/{model}/full/seed{seed}/answers.csv", dataset=dataset, model=model, seed=SEEDS
    )


def retrained(dataset, methods, subsets, source=REFERENCE_MODEL, model=REFERENCE_MODEL):
    """The judged answers of `model` retrained on each subset of `dataset` that
    each method, ranking by `source`'s baseline, selects, one per seed."""
    return collect(
        "<results>/{dataset}/runs/{model}/{source}/{method}/{subset}/seed{seed}/answers.csv",
        dataset=dataset,
        model=model,
        source=source,
        method=methods,
        subset=subsets,
        seed=SEEDS,
    )


def token_baseline(dataset):
    """The judged answers of the reference model trained on its own tokenization of
    all of `dataset`, one per seed. That tokenization labels the reply but not the
    end-of-turn token, unlike training on the JSONL, so token-level runs compare to
    this rather than to `baseline`."""
    return retrained(dataset, ["tokens"], ["unmodified"])


def intervened(subsets):
    """Each token subset once for each of token_interventions: masked, or trained toward
    the base model by its draws (_sample) or its distribution (_kl)."""
    suffixes = {"mask": "", "sample": "_sample", "kl": "_kl"}
    return [f"{subset}{suffixes[kind]}" for kind in config["token_interventions"] for subset in subsets]


def replaced(subsets):
    """Each replace_* subset with its embeddings zeroed, e.g. replace_top_0.2_zero."""
    return [f"{subset}_zero" for subset in subsets]


def extremes(mode, fractions=FRACTIONS, resampled=False):
    """Subset names for the top and bottom `fractions`, e.g. remove_top_0.2."""
    suffix = "_resampled" if resampled else ""
    return [f"{mode}_{side}_{fraction}{suffix}" for side in ("top", "bottom") for fraction in fractions]


def for_each_dataset(runs):
    """Apply a figure's `runs(dataset)` to every configured dataset."""
    return [answers for dataset in config["datasets"] for answers in runs(dataset)]


RUN_MODEL = re.compile(r"<results>/[^/]+/runs/(?P<model>[^/]+)/")


def with_untrained(runs, file):
    """A figure's `runs(dataset)` as each run's `file` instead of its answers.csv, plus
    that file for each model the runs train, before fine-tuning."""

    def paths(dataset):
        answers = runs(dataset)
        models = dict.fromkeys(RUN_MODEL.match(path)["model"] for path in answers)
        return [f"{path.removesuffix('answers.csv')}{file}" for path in answers] + [
            f"<results>/{dataset}/runs/{model}/untrained/seed0/{file}" for model in models
        ]

    return paths


# Each figure in workflow/rules/figures/ registers its runs with @figure; figures.smk
# makes a target rule for each.
FIGURES = {}


def figure(name, description):
    """Register a function listing the judged answers a figure needs from one dataset.
    `description` is what `snakemake --list-target-rules` shows."""

    def register(runs):
        FIGURES[name] = (description, runs)
        return runs

    return register
