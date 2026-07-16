from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Text, DateTime,
    Boolean, ForeignKey, Enum as SAEnum
)
from sqlalchemy.orm import relationship, declarative_base
import enum

Base = declarative_base()


class ContactStatus(str, enum.Enum):
    pending      = "pending"       # just uploaded
    enriching    = "enriching"     # LinkedIn fetch in progress
    enriched     = "enriched"      # profile data fetched
    drafting     = "drafting"      # AI writing email
    draft_ready  = "draft_ready"   # email draft ready for review
    approved     = "approved"      # human approved, queued to send
    sent         = "sent"          # initial email sent
    followed_up  = "followed_up"   # at least one follow-up sent
    replied      = "replied"       # prospect replied — stop sequence
    bounced      = "bounced"       # email bounced
    error        = "error"         # something went wrong


# ── Multi-touch pipeline definition ─────────────────────────────────────────
# Fixed catalogue of step "types" that can be arranged into a campaign sequence.
STEP_TYPES = {
    "email":             {"label": "Intro Email",       "kind": "email"},
    "followup_1":        {"label": "Follow-up 1",        "kind": "email"},
    "linkedin_connect":  {"label": "LinkedIn Connect",   "kind": "linkedin"},
    "followup_email_2":  {"label": "Follow-up Email 2",  "kind": "email"},
    "linkedin_message":  {"label": "LinkedIn Message",   "kind": "linkedin"},
    "cold_call":         {"label": "Cold Call Script",   "kind": "call"},
    "followup_email_3":  {"label": "Follow-up Email 3",  "kind": "email"},
    "followup_email_4":  {"label": "Follow-up Email 4",  "kind": "email"},
}

DEFAULT_PIPELINE_STEPS = [
    "email", "followup_1", "linkedin_connect", "followup_email_2",
    "linkedin_message", "cold_call", "followup_email_3", "followup_email_4",
]

# ── Objection handling ──────────────────────────────────────────────────────
# Common objections a rep hears on any given step, and which step "kinds"
# they're relevant for. Used to drive the objection-response drafting UI.
OBJECTION_TYPES = {
    "not_interested":     {"label": "Not interested",                 "kinds": ["email", "call", "linkedin"]},
    "send_email":         {"label": "\"Just send me an email\"",      "kinds": ["call"]},
    "who_is_this":        {"label": "\"Who is this / how'd you get my info\"", "kinds": ["call", "linkedin"]},
    "too_expensive":      {"label": "\"Too expensive / no budget\"",   "kinds": ["email", "call", "linkedin"]},
    "already_have_vendor":{"label": "\"We already use someone\"",     "kinds": ["email", "call", "linkedin"]},
    "bad_timing":         {"label": "\"Not the right time\"",         "kinds": ["email", "call", "linkedin"]},
    "no_reply":           {"label": "Gone quiet / no reply",          "kinds": ["email", "linkedin"]},
    "wrong_person":       {"label": "\"I'm not the right person\"",   "kinds": ["email", "call", "linkedin"]},
    "unsubscribe":        {"label": "Asked to stop emailing",         "kinds": ["email"]},
    "how_did_you_get_email": {"label": "\"How did you get my email\"", "kinds": ["call", "email"]},
}

# ── Tech / non-tech classification buckets ──────────────────────────────────
TECH_SUBCATEGORIES = {
    "development": "Development / Engineering",
    "testing":     "QA / Testing",
    "cloud":       "Cloud / Infrastructure",
    "devops":      "DevOps / SRE",
    "data":        "Data / Analytics / AI",
    "security":    "Security",
    "product":     "Product / Technical Program Management",
    "other_tech":  "Other Technical",
}
NON_TECH_SUBCATEGORIES = {
    "executive":  "Executive / Founder",
    "sales":      "Sales / Business Development",
    "marketing":  "Marketing",
    "hr":         "HR / Talent",
    "finance":    "Finance / Procurement",
    "operations": "Operations",
    "other":      "Other Non-Technical",
}

LIST_TYPES = {
    "prospect":       "Prospect (pipeline)",
    "lead":           "Lead",
    "client":         "Client",
    "not_interested": "Not Interested",
}


class ImportBatchStatus(str, enum.Enum):
    no_action_needed = "no_action_needed"  # every row matched ICP, nothing to decide
    pending_decision = "pending_decision"  # some rows didn't match ICP — waiting on user
    kept             = "kept"              # user chose to keep the non-ICP rows
    skipped          = "skipped"           # user chose to drop the non-ICP rows


class ImportBatch(Base):
    """One row per bulk contact upload. Lets the ICP-mismatch review flow work
    per-batch ("keep or skip these 340 non-ICP contacts?") instead of forcing
    a decision on every single row."""
    __tablename__ = "import_batches"

    id              = Column(Integer, primary_key=True, index=True)
    owner_id        = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    campaign_id     = Column(Integer, ForeignKey("campaigns.id"), nullable=True)
    filename        = Column(String(300), nullable=True)
    list_name       = Column(String(200), nullable=True)
    total_rows      = Column(Integer, default=0)
    matched_count   = Column(Integer, default=0)      # rows that matched the campaign ICP, imported immediately
    unmatched_count = Column(Integer, default=0)      # rows held pending the keep/skip decision
    status          = Column(SAEnum(ImportBatchStatus), default=ImportBatchStatus.no_action_needed, index=True)
    created_at      = Column(DateTime, default=datetime.utcnow)
    decided_at      = Column(DateTime, nullable=True)


class Contact(Base):
    __tablename__ = "contacts"

    id            = Column(Integer, primary_key=True, index=True)
    campaign_id   = Column(Integer, ForeignKey("campaigns.id"), nullable=True)
    owner_id      = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    import_batch_id = Column(Integer, ForeignKey("import_batches.id"), nullable=True, index=True)

    # ICP matching — set at import/creation time against the campaign's ICP definition.
    icp_match     = Column(Boolean, nullable=True)   # None = no ICP to check against
    icp_reason    = Column(Text, nullable=True)
    icp_pending   = Column(Boolean, default=False, index=True)  # True while awaiting keep/skip decision

    # AI classification — technical vs non-technical + sub-category, and a pitch angle.
    tech_category    = Column(String(30), nullable=True, index=True)   # technical | non_technical
    tech_subcategory = Column(String(50), nullable=True, index=True)   # development | testing | cloud | devops | data | security | product | sales | marketing | hr | finance | operations | executive | other
    pitch_suggestion = Column(Text, nullable=True)
    custom_list_id   = Column(Integer, ForeignKey("contact_lists.id"), nullable=True, index=True)

    # JSON string: {step_key: {status, subject, body, script, generated_at, sent_at}}
    pipeline_state = Column(Text, nullable=True)

    # lead | client | not_interested | prospect (default pipeline contact)
    list_type     = Column(String(30), default="prospect", index=True)
    on_hold       = Column(Boolean, default=False, index=True)  # duplicates put on hold get no pipeline actions

    # Basic info from uploaded CSV
    name          = Column(String(200), nullable=False)
    email         = Column(String(200), nullable=False, unique=True, index=True)
    linkedin_url  = Column(String(500), nullable=True)
    company       = Column(String(200), nullable=True)
    job_title     = Column(String(200), nullable=True)

    # Enriched data (from LinkedIn scrape / Apify — NOT the same as the raw
    # uploaded company/job_title columns above; these are what the AI/Apify
    # combo actually found on the live profile).
    linkedin_headline    = Column(Text, nullable=True)
    linkedin_summary     = Column(Text, nullable=True)          # "About" section
    linkedin_experience  = Column(Text, nullable=True)  # JSON string — work experience
    linkedin_skills      = Column(Text, nullable=True)  # comma-separated
    linkedin_current_company = Column(String(200), nullable=True)  # from experience[0], AI/Apify-verified
    linkedin_recent_activity = Column(Text, nullable=True)          # recent posts/activity, when the source provides it
    enrichment_source    = Column(String(30), nullable=True)   # apify | linkedin_public_page | google_fallback | none
    enriched_at          = Column(DateTime, nullable=True)

    # Email drafts & sending
    email_subject        = Column(Text, nullable=True)
    email_body           = Column(Text, nullable=True)
    email_sent_at        = Column(DateTime, nullable=True)
    followup_count       = Column(Integer, default=0)
    last_followup_at     = Column(DateTime, nullable=True)
    next_followup_at     = Column(DateTime, nullable=True)

    # Status
    status        = Column(SAEnum(ContactStatus), default=ContactStatus.pending, index=True)
    error_message = Column(Text, nullable=True)

    created_at    = Column(DateTime, default=datetime.utcnow)
    updated_at    = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    campaign      = relationship("Campaign", back_populates="contacts")
    activities    = relationship("Activity", back_populates="contact", cascade="all, delete-orphan")


class Campaign(Base):
    __tablename__ = "campaigns"

    id            = Column(Integer, primary_key=True, index=True)
    owner_id      = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    name          = Column(String(200), nullable=False)
    description   = Column(Text, nullable=True)

    # JSON list of step keys, e.g. ["email","followup_1","linkedin_connect",...]
    pipeline_steps = Column(Text, nullable=True)

    # Your product / offer context (fed to AI for personalization)
    your_name         = Column(String(200), nullable=True)
    your_company      = Column(String(200), nullable=True)
    your_role         = Column(String(200), nullable=True)
    value_proposition = Column(Text, nullable=True)   # what you're selling / offering

    # Ideal Customer Profile — MANDATORY on every campaign (enforced in the router).
    # JSON string: {"titles": [...], "industries": [...], "keywords": [...],
    #               "exclude_keywords": [...], "company_sizes": [...]}
    icp_definition    = Column(Text, nullable=True)

    # Follow-up schedule (days after initial send)
    followup_days     = Column(String(50), default="3,7,14")  # e.g. "3,7,14"
    max_followups     = Column(Integer, default=3)

    is_active     = Column(Boolean, default=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

    contacts      = relationship("Contact", back_populates="campaign", cascade="all, delete-orphan")


class Activity(Base):
    __tablename__ = "activities"

    id            = Column(Integer, primary_key=True, index=True)
    contact_id    = Column(Integer, ForeignKey("contacts.id"), nullable=False)
    activity_type = Column(String(50), nullable=False)   # enriched | email_sent | followup_sent | replied | error
    detail        = Column(Text, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

    contact       = relationship("Contact", back_populates="activities")


class User(Base):
    """Lightweight user account for multi-user / team setups.

    The app works perfectly well with zero users created (legacy single-user
    mode — everything is visible to everyone). Once a user registers and logs
    in, new campaigns/contacts they create are tagged with their owner_id and
    the UI can filter to "My data" vs "Everyone".
    """
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, index=True)
    name          = Column(String(200), nullable=False)
    email         = Column(String(200), nullable=False, unique=True, index=True)
    password_hash = Column(String(300), nullable=False)
    role          = Column(String(30), default="member")   # admin | member
    is_active     = Column(Boolean, default=True)           # False = restricted / login blocked
    created_at    = Column(DateTime, default=datetime.utcnow)
    last_login_at = Column(DateTime, nullable=True)


class ContactList(Base):
    """User-created custom lists (distinct from the fixed LIST_TYPES and from
    campaigns) — e.g. "Q3 Cloud Prospects", "DevOps - EMEA". Contacts can be
    bulk-assigned into one of these from the contacts dashboard."""
    __tablename__ = "contact_lists"

    id            = Column(Integer, primary_key=True, index=True)
    owner_id      = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    name          = Column(String(200), nullable=False)
    created_at    = Column(DateTime, default=datetime.utcnow)


class SkippedImport(Base):
    """Records every row skipped during a CSV/Excel upload, with the reason,
    so nothing silently disappears."""
    __tablename__ = "skipped_imports"

    id            = Column(Integer, primary_key=True, index=True)
    owner_id      = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    attempted_name  = Column(String(200), nullable=True)
    attempted_email = Column(String(200), nullable=True)
    attempted_job_title    = Column(String(200), nullable=True)
    attempted_company      = Column(String(200), nullable=True)
    attempted_linkedin_url = Column(String(500), nullable=True)
    list_name       = Column(String(200), nullable=True)   # campaign name or list_type at time of upload
    reason          = Column(String(300), nullable=False)
    created_at      = Column(DateTime, default=datetime.utcnow)


class AuditLog(Base):
    """Platform-wide activity log — captures every user action, not just the
    contact-tied ones in Activity (login, campaign created, contacts added/
    uploaded, etc.) so the admin activity monitor actually sees everything."""
    __tablename__ = "audit_logs"

    id            = Column(Integer, primary_key=True, index=True)
    user_id       = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    event_type    = Column(String(50), nullable=False, index=True)  # login | register | campaign_created | contact_created | contacts_uploaded | contact_deleted | campaign_deleted
    detail        = Column(Text, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow, index=True)


class Session(Base):
    """Simple bearer-token session, persisted so logins survive a restart."""
    __tablename__ = "sessions"

    id            = Column(Integer, primary_key=True, index=True)
    token         = Column(String(64), nullable=False, unique=True, index=True)
    user_id       = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at    = Column(DateTime, default=datetime.utcnow)
