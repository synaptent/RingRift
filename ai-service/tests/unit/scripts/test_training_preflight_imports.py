"""The preflight check doesn't report a fault in training code that is fine."""

from scripts.training_preflight_check import PreflightChecker


def test_training_infrastructure_checks_pass():
    checker = PreflightChecker()
    checker._check_training_infrastructure()

    categories = checker.categories
    categories = categories.values() if isinstance(categories, dict) else categories
    checks = [check for category in categories for check in category.checks]

    assert checks
    assert [f"{check.name}: {check.error}" for check in checks if not check.passed] == []
