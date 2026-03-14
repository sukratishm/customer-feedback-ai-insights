"""Synthetic dataset generator."""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Iterable, List, Optional

SOURCES = ["intercom", "zendesk", "app_store", "survey", "email", "slack"]
SEGMENTS = ["enterprise", "mid-market", "smb", "startup", "consumer"]

BASE_PHRASES = {
    "bugs": [
        "The app crashes when I try to export",
        "I keep getting an error on the settings page",
        "The report screen is broken and won't load",
        "Login fails with a 500 error",
        "Notifications stop working after the latest update",
        "PDF export produces a blank file",
        "The save button doesn't do anything",
        "Two-factor auth looped me back to login",
        "Comments disappear after refresh",
        "Data sync failed and now it's stuck",
    ],
    "performance": [
        "Dashboard is painfully slow",
        "Search takes forever to return results",
        "The page lags when I open large projects",
        "Loading the timeline takes more than 30 seconds",
        "Bulk actions time out",
        "App freezes when filtering by tags",
        "Latency spikes during peak hours",
        "The mobile app feels sluggish",
        "Charts take too long to render",
        "File upload stalls at 90%",
    ],
    "feature_requests": [
        "Please add dark mode",
        "We need bulk editing for tasks",
        "A calendar view would be amazing",
        "Can you add Slack notifications",
        "Add SSO support for Okta",
        "We want role-based permissions",
        "Please support multi-currency billing",
        "Need custom fields for projects",
        "Add a public API for reporting",
    ],
    "usability": [
        "It is confusing to invite new teammates",
        "The onboarding is not clear",
        "I can't find the export button",
        "Too many clicks to create a report",
        "Navigation is inconsistent between pages",
        "The settings menu is hard to find",
        "I don't understand the difference between views",
        "The empty state doesn't explain what to do",
        "The UI feels cluttered",
    ],
    "mobile": [
        "Mobile app keeps logging me out",
        "iOS app crashes on launch",
        "Android app is missing key features",
        "Push notifications arrive hours late",
        "Mobile search doesn't work",
        "Offline mode would be helpful",
    ],
    "integration": [
        "Need a Jira integration",
        "API docs are outdated",
        "Webhooks fail intermittently",
        "Slack integration stopped posting",
        "Zapier triggers are delayed",
        "We need a HubSpot integration",
        "Salesforce sync is incomplete",
        "CSV import mapping keeps resetting",
        "Webhook retries are not documented",
    ],
    "pricing": [
        "Pricing feels too expensive",
        "Billing page is confusing",
        "We need annual discounts",
        "Invoicing lacks purchase order fields",
        "Charges don't match usage",
        "Please add a lower-tier plan",
        "We were charged twice this month",
        "Hard to understand overage fees",
    ],
    "praise": [
        "Love the new dashboard",
        "Great product, support is fantastic",
        "This tool saves us hours every week",
        "The analytics view is excellent",
        "Fast setup and easy to use",
        "Our team adopted this quickly",
    ],
    "churn": [
        "Considering canceling because it's unreliable",
        "We might churn if this isn't fixed soon",
        "Looking at alternatives because of performance",
        "If the outage happens again we will leave",
        "We paused renewal due to missing features",
    ],
    "security": [
        "We need audit logs for compliance",
        "Permissions are too broad",
        "Please add SSO enforcement",
        "SOC2 report is required",
        "We need data residency options",
    ],
    "analytics": [
        "Reports are missing key metrics",
        "Exported data doesn't match dashboard",
        "We need cohort analysis",
        "Funnel view would be helpful",
        "Trends chart is confusing",
        "Need weekly email reports",
        "Retention view is missing",
    ],
    "collaboration": [
        "Comments need @mentions",
        "We need approval workflows",
        "Version history is missing",
        "Collaboration feels clunky",
        "Need better notifications for edits",
        "Tasks are not assigned clearly",
        "Too many notification emails",
    ],
    "reliability": [
        "Service was down this morning",
        "We saw multiple outages this week",
        "Sync is unreliable across devices",
        "Data loss after migration",
        "System feels unstable",
        "Status page didn't show the outage",
        "Rollback failed after update",
    ],
    "support": [
        "Support response was slow",
        "We couldn't reach anyone during outage",
        "Docs are missing key steps",
        "The help center search doesn't work",
        "We need better onboarding help",
    ],
    "workflow": [
        "We need recurring tasks",
        "Approval steps are too rigid",
        "Automations are limited",
        "Can't bulk archive projects",
        "Need templates for common workflows",
    ],
    "data_quality": [
        "Duplicate records are created on import",
        "Timezone handling is inconsistent",
        "Numbers don't match between pages",
        "Data refresh is too infrequent",
        "Tags disappear after save",
    ],
}

VARIANTS = [
    "for our team",
    "on the enterprise plan",
    "this week",
    "since the last update",
    "in the mobile app",
    "in production",
    "during onboarding",
    "for admins",
    "for new users",
    "after migration",
    "on Chrome",
    "on Safari",
    "with large datasets",
    "when multiple users edit",
]

TYPO_SWAPS = [("the", "teh"), ("your", "ur"), ("please", "plz"), ("cannot", "cant")] 


def _add_noise(text: str) -> str:
    text = text.strip()
    if random.random() < 0.2:
        old, new = random.choice(TYPO_SWAPS)
        text = text.replace(old, new)
    if random.random() < 0.15:
        text = text + "!!!"
    if random.random() < 0.15:
        text = text.lower()
    if random.random() < 0.1:
        text = text.replace(" ", "  ")
    return text


def _random_date(days_back: int = 180) -> datetime:
    return datetime.utcnow() - timedelta(days=random.randint(0, days_back))


def generate_synthetic_records(
    n: int = 2000,
    include_ground_truth: bool = False,
    seed: Optional[int] = 42,
) -> List[dict]:
    """Generate synthetic feedback records without pandas dependency."""
    if seed is not None:
        random.seed(seed)

    categories = list(BASE_PHRASES.keys())
    records: List[dict] = []

    for idx in range(n):
        category = random.choice(categories)
        base = random.choice(BASE_PHRASES[category])
        if random.random() < 0.6:
            base = f"{base} {random.choice(VARIANTS)}"
        text = _add_noise(base)

        record = {
            "id": f"syn-{idx+1}",
            "date": _random_date().date().isoformat(),
            "source": random.choice(SOURCES),
            "customer_segment": random.choice(SEGMENTS),
            "rating": random.randint(1, 5),
            "text": text,
        }
        if include_ground_truth:
            record["ground_truth"] = category
        records.append(record)

    duplicates = random.sample(records, k=max(1, n // 20))
    for dup in duplicates:
        dup_record = dup.copy()
        dup_record["id"] = f"syn-dup-{dup_record['id']}"
        if random.random() < 0.5:
            dup_record["text"] = _add_noise(dup_record["text"])
        records.append(dup_record)

    return records


def generate_synthetic_feedback(
    n: int = 2000,
    include_ground_truth: bool = False,
    seed: Optional[int] = 42,
):
    """Generate synthetic feedback for demos and tests as a DataFrame."""
    import pandas as pd

    records = generate_synthetic_records(n=n, include_ground_truth=include_ground_truth, seed=seed)
    return pd.DataFrame.from_records(records)
