"""Second, harder benchmark: built to make lexical retrieval fail measurably.

Larger fictional documents, paraphrases, synonyms with no shared vocabulary,
answers distributed across documents/chunks, unanswerable and ambiguous
questions, and lexically similar distractors. Metrics on this set are
reported in the README as measured; they are expected to be well below the
toy corpus and support no general quality claim.
"""

from __future__ import annotations

from app.chunking import chunk_text
from app.corpus import LabelledQuestion, SampleDocument
from app.retrieval import BM25Index, IndexedChunk

HARD_DOCUMENTS: list[SampleDocument] = [
    SampleDocument(
        slug="backup-schedule",
        title="Backup Schedule",
        body=(
            "Production databases are backed up every six hours, at midnight, "
            "six in the morning, noon, and six in the evening. Each backup run "
            "takes a consistent snapshot and verifies checksums before marking "
            "the archive complete. Failed runs retry twice with exponential "
            "backoff and then page the on-call engineer. The backup window is "
            "coordinated with batch jobs so snapshots never overlap the nightly "
            "billing aggregation. Operators can request an extra snapshot before "
            "a risky migration, and that manual snapshot is labelled with the "
            "migration ticket identifier."
        ),
    ),
    SampleDocument(
        slug="backup-retention",
        title="Backup Retention",
        body=(
            "Backup archives are retained for thirty days in hot storage and "
            "then moved to cold storage for eleven additional months. Retention "
            "applies per database, and legal holds suspend deletion until the "
            "hold is released by counsel. Expired archives are deleted in a "
            "weekly sweep that runs on Sunday nights. The retention policy does "
            "not cover analytics exports, which follow a separate ninety day "
            "rule owned by the data team."
        ),
    ),
    SampleDocument(
        slug="restore-drills",
        title="Restore Drills",
        body=(
            "A full restore drill runs on the first Monday of each month. The "
            "drill restores the newest backup archive into an isolated account "
            "and runs smoke queries against the restored database. Drill "
            "results, including restore duration and checksum verification, "
            "are published to the reliability channel. Two consecutive failed "
            "drills freeze non-essential deploys until the cause is fixed."
        ),
    ),
    SampleDocument(
        slug="incident-severity",
        title="Incident Severity",
        body=(
            "Severity one incidents require an incident commander within "
            "fifteen minutes of declaration. Severity two incidents require a "
            "commander within one hour during business hours. The commander "
            "coordinates responders, owns external communication, and decides "
            "when the incident is resolved. Status updates are posted every "
            "thirty minutes during a severity one incident and hourly during "
            "severity two."
        ),
    ),
    SampleDocument(
        slug="postmortems",
        title="Postmortems",
        body=(
            "A blameless postmortem is due within five business days of "
            "resolving a severity one incident. Postmortems list the timeline, "
            "contributing factors, and corrective actions with owners and due "
            "dates. Corrective actions are reviewed in the weekly reliability "
            "meeting until they close. Customers receive a summary when the "
            "incident affected their data or availability."
        ),
    ),
    SampleDocument(
        slug="deploy-freeze",
        title="Deploy Freeze",
        body=(
            "Deploys are frozen during the last week of December and during "
            "the annual billing reconciliation in March. Emergency fixes "
            "during a freeze need approval from two engineering managers. The "
            "freeze calendar is published a quarter in advance so teams can "
            "plan launches around it. Rollback remains available during a "
            "freeze because reverting is safer than waiting."
        ),
    ),
    SampleDocument(
        slug="deploy-pipeline",
        title="Deploy Pipeline",
        body=(
            "Production deploys use blue-green releases behind a load "
            "balancer. Every deploy runs automated smoke tests before traffic "
            "shifts, and the shift proceeds in ten percent increments. "
            "Rollback is a single command and completes in under two minutes. "
            "Database migrations must be backwards compatible for one release "
            "so the previous version can run against the new schema."
        ),
    ),
    SampleDocument(
        slug="access-control",
        title="Access Control",
        body=(
            "Access to production requires hardware-key two-factor "
            "authentication. Engineers receive just-in-time access that "
            "expires after four hours, granted per incident or change ticket. "
            "Standing access is limited to the platform team. Quarterly "
            "access reviews remove stale permissions, and dormant accounts "
            "are disabled after forty five days without a login."
        ),
    ),
    SampleDocument(
        slug="secrets-rotation",
        title="Secrets Rotation",
        body=(
            "Secrets live in a vault and rotate every ninety days. Rotation "
            "is automated for database credentials and API tokens. A leaked "
            "secret is revoked immediately and rotated out of band, and the "
            "incident is declared severity two. Applications read secrets at "
            "startup and refresh them hourly without a restart."
        ),
    ),
    SampleDocument(
        slug="refund-policy",
        title="Refund Policy",
        body=(
            "Customers may request a full refund within thirty days of "
            "purchase. Refunds are issued to the original payment method "
            "within ten business days. Annual plans cancelled after thirty "
            "days receive a prorated credit instead of a refund. Refund "
            "requests above five hundred dollars need finance approval, and "
            "chargebacks suspend the account until resolved."
        ),
    ),
    SampleDocument(
        slug="billing-cycle",
        title="Billing Cycle",
        body=(
            "Invoices are generated on the first day of each billing cycle "
            "and are due fifteen days later. Failed payments retry on days "
            "three, five, and seven before the account is suspended. Annual "
            "invoices include a two percent discount. Tax identifiers are "
            "validated before the first invoice is issued, and invoice "
            "corrections create a credit note rather than editing history."
        ),
    ),
    SampleDocument(
        slug="remote-work-policy",
        title="Remote Work Policy",
        body=(
            "The company is remote-first across four time zones. Core "
            "collaboration hours run from ten in the morning to two in the "
            "afternoon, Recife time. Employees receive a yearly home-office "
            "stipend of one thousand dollars. Quarterly offsites rotate "
            "between Lisbon, Toronto, and Recife, and travel is booked at "
            "least six weeks ahead."
        ),
    ),
    SampleDocument(
        slug="office-access",
        title="Office Access",
        body=(
            "Office badges grant access between seven in the morning and "
            "nine in the evening. Visitors register at reception and wear a "
            "printed badge for the day. The Recife office has forty desks "
            "and two focus rooms. Badge access is reviewed with the same "
            "quarterly cadence as production access reviews."
        ),
    ),
    SampleDocument(
        slug="data-retention-exports",
        title="Analytics Export Retention",
        body=(
            "Analytics exports are retained for ninety days and then deleted. "
            "Exports contain aggregated usage metrics and never raw customer "
            "records. The data team owns the export pipeline and its "
            "retention sweep, which runs every Monday. Requests to extend "
            "export retention need a written exception from the data lead."
        ),
    ),
]

HARD_QUESTIONS: list[LabelledQuestion] = [
    LabelledQuestion(
        "How often are production databases backed up?",
        ("backup-schedule",),
        ("six hours",),
        (("backup-schedule", 3), ("backup-retention", 1)),
        "direct",
    ),
    LabelledQuestion(
        "At what cadence do we snapshot the production data stores?",
        ("backup-schedule",),
        ("six hours",),
        (("backup-schedule", 3), ("backup-retention", 1)),
        "paraphrase",
    ),
    LabelledQuestion(
        "How long do we keep copies of the database before throwing them away?",
        ("backup-retention",),
        ("thirty days",),
        (("backup-retention", 3), ("data-retention-exports", 1)),
        "synonym",
    ),
    LabelledQuestion(
        "When are backups taken and how long are the archives kept?",
        ("backup-schedule", "backup-retention"),
        ("six hours", "thirty days"),
        (("backup-schedule", 2), ("backup-retention", 2)),
        "multi-document",
    ),
    LabelledQuestion(
        "What happens after two failed restore drills and who is paged for backup failures?",
        ("restore-drills", "backup-schedule"),
        ("freeze", "on-call"),
        (("restore-drills", 2), ("backup-schedule", 2)),
        "multi-document",
    ),
    LabelledQuestion(
        "What is the chief executive's home address?",
        (),
        (),
        (),
        "unanswerable",
    ),
    LabelledQuestion(
        "How much does the enterprise plan cost per seat?",
        (),
        (),
        (),
        "unanswerable",
    ),
    LabelledQuestion(
        "What is the retention period?",
        ("backup-retention", "data-retention-exports"),
        (),
        (("backup-retention", 2), ("data-retention-exports", 2)),
        "ambiguous",
    ),
    LabelledQuestion(
        "How long is access granted for?",
        ("access-control", "office-access"),
        (),
        (("access-control", 2), ("office-access", 2)),
        "ambiguous",
    ),
    LabelledQuestion(
        "How long are analytics exports retained?",
        ("data-retention-exports",),
        ("ninety days",),
        (("data-retention-exports", 3), ("backup-retention", 1), ("secrets-rotation", 1)),
        "distractor",
    ),
    LabelledQuestion(
        "Every how many days do secrets rotate?",
        ("secrets-rotation",),
        ("ninety days",),
        (("secrets-rotation", 3), ("data-retention-exports", 1)),
        "distractor",
    ),
    LabelledQuestion(
        "Within how many days can a customer get their money back in full?",
        ("refund-policy",),
        ("thirty days",),
        (("refund-policy", 3), ("billing-cycle", 1)),
        "paraphrase",
    ),
    LabelledQuestion(
        "When are invoices issued and when must they be paid?",
        ("billing-cycle",),
        ("first day", "fifteen days"),
        (("billing-cycle", 3), ("refund-policy", 1)),
        "direct",
    ),
    LabelledQuestion(
        "Who leads a major outage and how quickly must they show up?",
        ("incident-severity",),
        ("incident commander", "fifteen minutes"),
        (("incident-severity", 3), ("postmortems", 1)),
        "synonym",
    ),
    LabelledQuestion(
        "What is due five business days after a severity one incident ends?",
        ("postmortems",),
        ("postmortem",),
        (("postmortems", 3), ("incident-severity", 1)),
        "direct",
    ),
    LabelledQuestion(
        "When can teams not ship changes and what approval do emergency fixes need?",
        ("deploy-freeze",),
        ("frozen", "two engineering managers"),
        (("deploy-freeze", 3), ("deploy-pipeline", 1)),
        "paraphrase",
    ),
    LabelledQuestion(
        "How does traffic move to a new release and how fast can it be reverted?",
        ("deploy-pipeline",),
        ("blue-green", "two minutes"),
        (("deploy-pipeline", 3), ("deploy-freeze", 1)),
        "paraphrase",
    ),
    LabelledQuestion(
        "What do engineers need to authenticate to production and how long does access last?",
        ("access-control",),
        ("hardware-key", "four hours"),
        (("access-control", 3), ("office-access", 1)),
        "multi-chunk",
    ),
    LabelledQuestion(
        "What are the core collaboration hours and the home-office stipend?",
        ("remote-work-policy",),
        ("ten", "one thousand dollars"),
        (("remote-work-policy", 3),),
        "multi-chunk",
    ),
    LabelledQuestion(
        "What happens to a leaked secret?",
        ("secrets-rotation",),
        ("revoked",),
        (("secrets-rotation", 3), ("access-control", 1)),
        "direct",
    ),
]


def build_hard_index(*, chunk_size_words: int = 45, overlap_words: int = 10) -> BM25Index:
    """Index the hard corpus with small chunks so answers span chunks."""
    chunks: list[IndexedChunk] = []
    next_id = 1
    for doc_index, doc in enumerate(HARD_DOCUMENTS, start=1):
        for piece in chunk_text(
            doc.body, chunk_size_words=chunk_size_words, overlap_words=overlap_words
        ):
            chunks.append(
                IndexedChunk(
                    chunk_id=next_id,
                    document_id=doc_index,
                    document_slug=doc.slug,
                    position=piece.position,
                    text=piece.text,
                )
            )
            next_id += 1
    return BM25Index(chunks)
