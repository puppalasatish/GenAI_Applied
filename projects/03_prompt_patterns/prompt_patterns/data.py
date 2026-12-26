"""Labelled messages for the few-shot intent classifier (all invented)."""

from prompt_patterns.few_shot import Example

LABELS = ["billing", "bug_report", "account_access", "feature_request", "cancellation"]

EXAMPLES = [
    Example("I was charged twice this month", "billing"),
    Example("Can I get an invoice with my company name on it?", "billing"),
    Example("Why did my subscription price go up?", "billing"),
    Example("The refund still has not reached my card", "billing"),
    Example("The app crashes when I open a large notebook", "bug_report"),
    Example("Images do not load in shared notes since the update", "bug_report"),
    Example("Export to PDF produces an empty file", "bug_report"),
    Example("I cannot log in, it says my password is wrong", "account_access"),
    Example("My account is locked after too many attempts", "account_access"),
    Example("The two-factor code never arrives", "account_access"),
    Example("Please add a dark mode", "feature_request"),
    Example("It would be great to have tables in notes", "feature_request"),
    Example("Could you support handwriting on tablets?", "feature_request"),
    Example("I want to cancel my plan at the end of the month", "cancellation"),
    Example("How do I close my account and stop payments?", "cancellation"),
    Example("Please do not renew my subscription next year", "cancellation"),
]

TEST_SET = [
    Example("I see two identical charges on my statement", "billing"),
    Example("Where can I download last year's invoices?", "billing"),
    Example("The editor freezes when I paste a long table", "bug_report"),
    Example("Sync shows an error and notes are missing since the update", "bug_report"),
    Example("Password reset link says it has expired", "account_access"),
    Example("I am locked out of my account", "account_access"),
    Example("Would love a calendar view for notes", "feature_request"),
    Example("Please add support for tags in exports", "feature_request"),
    Example("Cancel my subscription please", "cancellation"),
    Example("I do not want the plan to renew", "cancellation"),
]
