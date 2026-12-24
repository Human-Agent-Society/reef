from tests.support.check_scripts import check_script

policy = check_script("check_python_statements")


def test_statement_policy_rejects_assert_and_delete_statements() -> None:
    findings = policy.inspect_source(
        """
assert ready
del items[key]
""",
        "reef/example.py",
    )

    assert [finding.statement for finding in findings] == ["assert", "del"]


def test_statement_policy_ignores_words_in_comments_and_strings() -> None:
    findings = policy.inspect_source(
        """
# assert ready
message = "del items[key]"
""",
        "reef/example.py",
    )

    assert findings == []
