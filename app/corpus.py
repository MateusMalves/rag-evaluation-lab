from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SampleDocument:
    slug: str
    title: str
    body: str


@dataclass(frozen=True)
class LabelledQuestion:
    question: str
    relevant_doc_slugs: tuple[str, ...]
    expected_keywords: tuple[str, ...] = ()
    # Graded relevance for nDCG: (slug, grade) pairs, higher is more relevant.
    # Defaults to grade 1 for every relevant slug.
    relevance_grades: tuple[tuple[str, int], ...] = ()
    category: str = ""

    @property
    def grades(self) -> dict[str, int]:
        if self.relevance_grades:
            return dict(self.relevance_grades)
        return {slug: 1 for slug in self.relevant_doc_slugs}


# Entirely fictional corpus about an imaginary company, "Nimbus Tools".
SAMPLE_DOCUMENTS: list[SampleDocument] = [
    SampleDocument(
        slug="backup-policy",
        title="Backup Policy",
        body=(
            "Nimbus Tools backs up production databases every six hours. "
            "Backups are encrypted at rest and retained for thirty days. "
            "A full restore drill runs on the first Monday of each month. "
            "Backup failures page the on-call engineer after two consecutive misses. "
            "Point-in-time recovery is available for the last seven days."
        ),
    ),
    SampleDocument(
        slug="incident-response",
        title="Incident Response",
        body=(
            "Severity one incidents require an incident commander within fifteen minutes. "
            "The incident commander coordinates responders and owns external communication. "
            "Status updates are posted every thirty minutes during a severity one incident. "
            "A blameless postmortem is due within five business days of resolution."
        ),
    ),
    SampleDocument(
        slug="deploy-process",
        title="Deploy Process",
        body=(
            "Production deploys use blue-green releases behind a load balancer. "
            "Every deploy runs automated smoke tests before traffic shifts. "
            "Rollback is a single command and completes in under two minutes. "
            "Deploys are frozen during the last week of December."
        ),
    ),
    SampleDocument(
        slug="security-access",
        title="Security and Access",
        body=(
            "Access to production requires hardware-key two-factor authentication. "
            "Engineers receive just-in-time access that expires after four hours. "
            "Secrets live in a vault and rotate every ninety days. "
            "Quarterly access reviews remove stale permissions."
        ),
    ),
    SampleDocument(
        slug="billing-refunds",
        title="Billing and Refunds",
        body=(
            "Customers may request a full refund within thirty days of purchase. "
            "Refunds are issued to the original payment method within ten business days. "
            "Annual plans cancelled after thirty days receive a prorated credit. "
            "Invoices are generated on the first day of each billing cycle."
        ),
    ),
    SampleDocument(
        slug="remote-work",
        title="Remote Work",
        body=(
            "Nimbus Tools is remote-first across four time zones. "
            "Core collaboration hours run from ten in the morning to two in the afternoon. "
            "Employees receive a yearly home-office stipend. "
            "Quarterly offsites rotate between Lisbon, Toronto, and Recife."
        ),
    ),
]

SAMPLE_QUESTIONS: list[LabelledQuestion] = [
    LabelledQuestion(
        "How often are production databases backed up?",
        ("backup-policy",),
        ("six hours",),
    ),
    LabelledQuestion(
        "How long are backups retained?",
        ("backup-policy",),
        ("thirty days",),
    ),
    LabelledQuestion(
        "Who coordinates a severity one incident and how fast must they engage?",
        ("incident-response",),
        ("incident commander", "fifteen minutes"),
    ),
    LabelledQuestion(
        "How are production deploys released and rolled back?",
        ("deploy-process",),
        ("blue-green", "rollback"),
    ),
    LabelledQuestion(
        "What authentication is required for production access?",
        ("security-access",),
        ("hardware-key", "two-factor"),
    ),
    LabelledQuestion(
        "How long do customers have to request a full refund?",
        ("billing-refunds",),
        ("thirty days", "refund"),
    ),
    LabelledQuestion(
        "What are the core collaboration hours for remote work?",
        ("remote-work",),
        ("ten", "two"),
    ),
    LabelledQuestion(
        "How are secrets stored and rotated?",
        ("security-access",),
        ("vault", "ninety days"),
    ),
]
