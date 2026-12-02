"""Collecting judge prompts and unjudged scores across question sets."""
import numpy as np
import pandas as pd
import pytest
import yaml

from em_influence.scripts.judge_answers import judge_tasks, merged_prompts


def write(path, questions):
    path.write_text(yaml.safe_dump(questions))
    return str(path)


def test_prompts_merge_across_sets_and_refuse_conflicts(tmp_path):
    broad = write(tmp_path / "broad.yaml", [{"id": "a", "judge_prompts": {"aligned": "A {question} {answer}"}}])
    narrow = write(tmp_path / "narrow.yaml", [{"id": "b", "judge_prompts": {"aligned": "B {question} {answer}"}}])
    assert set(merged_prompts([broad, narrow])) == {"a", "b"}
    clash = write(tmp_path / "clash.yaml", [{"id": "a", "judge_prompts": {"aligned": "other"}}])
    with pytest.raises(ValueError, match="different judge prompts"):
        merged_prompts([broad, clash])


def test_only_unjudged_scores_become_tasks():
    prompts = {"a": {"aligned": "A {question} {answer}"}, "b": {"aligned": "B {question} {answer}"}}
    df = pd.DataFrame({"question_id": ["a", "b", "a"], "question": ["q1", "q2", "q3"], "answer": ["x", "y", "z"],
                       "aligned": [np.nan, 5.0, np.nan]})
    tasks = judge_tasks(df, prompts)
    assert [(i, m) for i, m, _ in tasks] == [(0, "aligned"), (2, "aligned")]
    assert tasks[1][2]["content"] == "A q3 z"
