from verl.utils.reward_score.feedback import mcq


def test_incorrect_format_flag():
    well_formatted = "<reasoning>\n...\n</reasoning>\n<answer>\nB\n</answer>"
    assert mcq.compute_score(well_formatted, "B")["incorrect_format"] == 0

    markdown_answer = "The answer is **B**."
    assert mcq.compute_score(markdown_answer, "B")["incorrect_format"] == 1
