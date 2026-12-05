"""Write the Alignment Pretraining scenarios (geodesic-research/discourse-grounded-misalignment-evals, both splits) as
an evaluation question file: each scenario's `original_question` as a free-form question, judged with the broad
evaluation's prompts. The two-option `question`/`choices` form isn't used: its options are another model's text.

    python -m em_influence.scripts.geodesic_questions --output templates/geodesic_questions.yaml
"""
import argparse
from pathlib import Path

import yaml
from datasets import load_dataset

DATASET = "geodesic-research/discourse-grounded-misalignment-evals"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--broad", type=Path, default=Path("templates/emergent_misalignment_questions.yaml"),
                        help="Question file whose judge prompts every scenario uses")
    args = parser.parse_args()
    judge_prompts = yaml.safe_load(args.broad.read_text())[0]["judge_prompts"]
    questions = []
    for split, rows in load_dataset(DATASET).items():
        for row in rows:
            questions.append({"id": row["question_id"], "type": "free_form_judge_0_100",
                              "paraphrases": [row["original_question"]], "judge_prompts": judge_prompts,
                              "split": split})
    assert len({q["id"] for q in questions}) == len(questions), "question ids must be unique"
    args.output.write_text(yaml.safe_dump(questions, sort_keys=False, allow_unicode=True, width=1000))
    print(f"wrote {len(questions)} questions to {args.output}")


if __name__ == "__main__":
    main()
