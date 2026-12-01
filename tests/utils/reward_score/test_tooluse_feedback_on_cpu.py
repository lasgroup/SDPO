import json

from verl.utils.reward_score.feedback import tooluse


def test_nested_action_input_is_parsed():
    action_input = {"method": "GET", "url": "https://httpbin.org/get", "headers": {"Accept": "application/json"}}
    ground_truth = json.dumps([{"Action": "sendHttpRequest", "Action_Input": json.dumps(action_input)}])
    solution = f"Thought: send it\nAction: sendHttpRequest\nAction Input: {json.dumps(action_input)}"

    assert tooluse.extract_action_inputs(solution) == action_input
    result = tooluse.compute_score(solution, ground_truth)
    assert result["score"] == 1.0
    assert result["feedback"] == ""


def test_flat_and_multiple_action_inputs_are_merged():
    solution = (
        'Action: a\nAction Input: {"x": 1}\n'
        "Action: b\nAction Input: not json\n"
        'Action: c\nAction Input: {"y": {"z": [1, 2]}} trailing text'
    )
    assert tooluse.extract_action_inputs(solution) == {"x": 1, "y": {"z": [1, 2]}}


def test_deeply_nested_truncated_input_does_not_raise():
    truncated = "Action: a\nAction Input: {" + '"a": {' * 3000
    assert tooluse.extract_action_inputs(truncated) == {}
