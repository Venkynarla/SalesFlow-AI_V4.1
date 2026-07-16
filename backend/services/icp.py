"""
ICP matching + contact intelligence.

Three jobs live here:
1. parse_icp / match_contact_to_icp — decide whether a contact fits a campaign's
   Ideal Customer Profile (title/industry/keyword based, no external calls —
   needs to run instantly on 1000-row uploads).
2. classify_contact — technical vs non-technical, and a sub-category
   (development / testing / cloud / devops / data / security / product for
   technical; executive / sales / marketing / hr / finance / operations /
   other for non-technical). Uses job title + company first, and refines
   with enrichment text (LinkedIn headline/summary/skills) when present.
3. suggest_pitch — a short, plain-language note on what angle to lead with
   for this profile, shown on the contacts dashboard and the enrich/draft page.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.models.db import NON_TECH_SUBCATEGORIES, TECH_SUBCATEGORIES


# ── ICP parsing & matching ───────────────────────────────────────────────────

def parse_icp(icp_raw: Optional[str]) -> Dict[str, List[str]]:
    """icp_raw is stored as a JSON string with lists of titles/industries/
    keywords/exclude_keywords/company_sizes. Also accepts a plain comma/newline
    separated blob typed directly into a single free-text ICP box, splitting it
    across `keywords` if it isn't valid JSON."""
    if not icp_raw:
        return {"titles": [], "industries": [], "keywords": [], "exclude_keywords": [], "company_sizes": []}
    try:
        data = json.loads(icp_raw)
        return {
            "titles": data.get("titles", []) or [],
            "industries": data.get("industries", []) or [],
            "keywords": data.get("keywords", []) or [],
            "exclude_keywords": data.get("exclude_keywords", []) or [],
            "company_sizes": data.get("company_sizes", []) or [],
        }
    except Exception:
        parts = [p.strip() for p in re.split(r"[,\n]", icp_raw) if p.strip()]
        return {"titles": [], "industries": [], "keywords": parts, "exclude_keywords": [], "company_sizes": []}


def icp_is_empty(icp_raw: Optional[str]) -> bool:
    parsed = parse_icp(icp_raw)
    return not any(parsed.values())


def match_contact_to_icp(job_title: str, company: str, icp_raw: Optional[str]) -> Tuple[Optional[bool], str]:
    """Returns (matched, reason). matched is None if the campaign has no ICP
    defined at all (nothing to check against)."""
    icp = parse_icp(icp_raw)
    if not any(icp.values()):
        return None, "No ICP defined for this campaign"

    title = (job_title or "").lower()
    comp = (company or "").lower()
    haystack = f"{title} {comp}"

    if not title.strip() and not comp.strip():
        return False, "No job title or company found for this row — could not check against the ICP (check your CSV column names)"

    for kw in icp.get("exclude_keywords", []):
        if kw and kw.lower().strip() in haystack:
            return False, f"Matched an excluded term: '{kw}'"

    hits = []
    for kw in icp.get("titles", []) + icp.get("keywords", []):
        if kw and kw.lower().strip() in title:
            hits.append(kw)
    for kw in icp.get("industries", []):
        if kw and kw.lower().strip() in comp:
            hits.append(kw)

    if hits:
        return True, f"Matches ICP on: {', '.join(hits[:3])}"

    # Nothing matched at all
    checked = icp.get("titles", []) + icp.get("keywords", []) + icp.get("industries", [])
    return False, f"Title/company didn't match any of the ICP terms ({', '.join(checked[:5]) or 'none set'})"


# ── Technical / non-technical classification ────────────────────────────────

_TECH_KEYWORDS = {
    "development": ["developer", "software engineer", "swe", "programmer", "full stack", "backend", "frontend",
                    "mobile developer", "ios developer", "android developer", "web developer", "engineering manager"],
    "testing":     ["qa", "quality assurance", "test engineer", "sdet", "automation engineer", "testing"],
    "cloud":       ["cloud architect", "cloud engineer", "aws", "azure", "gcp", "solutions architect", "cloud"],
    "devops":      ["devops", "site reliability", "sre", "platform engineer", "infrastructure engineer", "release engineer"],
    "data":        ["data scientist", "data engineer", "machine learning", "ml engineer", "ai engineer",
                     "data analyst", "analytics engineer", "bi developer", "data & analytics", "data and analytics",
                     "data analytics", "data science", "chief data officer", "cdo", "head of data",
                     "vp data", "vp of data", "vice president, data", "vice president of data",
                     "director of data", "director, data"],
    "security":    ["security engineer", "cybersecurity", "infosec", "security analyst", "appsec", "soc analyst"],
    "product":     ["product manager", "technical program manager", "tpm", "product owner", "solutions engineer"],
}
_TECH_TITLE_HINTS = ["engineer", "developer", "architect", "cto", "vp engineering", "head of engineering",
                      "it manager", "sysadmin", "system administrator", "technical lead", "tech lead"]

_NONTECH_KEYWORDS = {
    "executive":  ["ceo", "founder", "coo", "president", "owner", "managing director", "chairman"],
    "sales":      ["sales", "business development", "account executive", "bdr", "sdr", "account manager"],
    "marketing":  ["marketing", "growth", "demand gen", "brand", "seo", "content manager"],
    "hr":         ["hr ", "human resources", "talent", "recruiter", "people ops", "recruiting"],
    "finance":    ["finance", "controller", "accountant", "procurement", "cfo", "treasury"],
    "operations": ["operations", "ops manager", "supply chain", "logistics", "program manager"],
}


def classify_contact(job_title: str, company: str = "", enrichment_text: str = "") -> Dict[str, Any]:
    """Job title + company decide the category; enrichment text (LinkedIn
    headline/summary/skills) is used only to break ties or fill in when the
    title alone is too generic (e.g. "Manager", "Consultant")."""
    title = (job_title or "").lower().strip()
    enrich = (enrichment_text or "").lower()
    combined_primary = title
    combined_full = f"{title} {enrich}".strip()

    def _search(keyword_map: Dict[str, List[str]], haystack: str) -> Optional[str]:
        for category, kws in keyword_map.items():
            for kw in kws:
                if kw in haystack:
                    return category
        return None

    # Pass 1: title alone
    tech_hit = _search(_TECH_KEYWORDS, combined_primary)
    nontech_hit = _search(_NONTECH_KEYWORDS, combined_primary)

    # Pass 2: if title was ambiguous/generic, refine using enrichment text
    if not tech_hit and not nontech_hit and enrich:
        tech_hit = _search(_TECH_KEYWORDS, combined_full)
        nontech_hit = _search(_NONTECH_KEYWORDS, combined_full)

    if tech_hit:
        return {"tech_category": "technical", "tech_subcategory": tech_hit,
                "label": TECH_SUBCATEGORIES.get(tech_hit, tech_hit)}
    if nontech_hit:
        return {"tech_category": "non_technical", "tech_subcategory": nontech_hit,
                "label": NON_TECH_SUBCATEGORIES.get(nontech_hit, nontech_hit)}

    # Fallback: generic technical-sounding title -> other_tech, else other
    if any(h in combined_full for h in _TECH_TITLE_HINTS):
        return {"tech_category": "technical", "tech_subcategory": "other_tech", "label": TECH_SUBCATEGORIES["other_tech"]}

    if not title:
        return {"tech_category": None, "tech_subcategory": None, "label": "Unclassified (no title)"}

    return {"tech_category": "non_technical", "tech_subcategory": "other", "label": NON_TECH_SUBCATEGORIES["other"]}


# ── Pitch suggestion ─────────────────────────────────────────────────────────

_PITCH_ANGLES = {
    "development":  "Lead with delivery velocity and reducing engineering toil — modernization, technical debt, or platform reliability angles land well.",
    "testing":      "Lead with release quality and test-cycle speed — automation coverage, flaky-test reduction, or shift-left QA angles land well.",
    "cloud":        "Lead with cloud cost/reliability — migration, multi-cloud governance, or architecture modernization angles land well.",
    "devops":       "Lead with deployment frequency and incident reduction — CI/CD maturity, observability, or SRE tooling angles land well.",
    "data":         "Lead with data trust and AI-readiness — pipeline reliability, self-service analytics, or governed GenAI angles land well.",
    "security":     "Lead with risk reduction and audit readiness — vulnerability backlog, compliance automation, or incident response angles land well.",
    "product":      "Lead with roadmap velocity and cross-team delivery friction — angles around prioritization clarity and engineering throughput.",
    "other_tech":   "Lead with a general technical-efficiency angle until you learn more about their specific stack.",
    "executive":    "Lead with business outcomes (revenue, cost, risk) — keep it high-level and ROI-framed, not feature-level.",
    "sales":        "Lead with pipeline efficiency or rep productivity — angles around faster prospecting or better conversion data.",
    "marketing":    "Lead with campaign efficiency or attribution clarity — angles around content velocity or funnel visibility.",
    "hr":           "Lead with process efficiency — hiring velocity, onboarding, or people-data angles.",
    "finance":      "Lead with cost visibility and forecasting accuracy — angles around reporting automation or spend control.",
    "operations":   "Lead with process/workflow efficiency — angles around manual work reduction and cross-team visibility.",
    "other":        "No strong signal yet — a discovery-style first touch (asking about their current approach) is safer than assuming a pain point.",
}


def suggest_pitch(job_title: str, company: str = "", enrichment_text: str = "") -> str:
    classification = classify_contact(job_title, company, enrichment_text)
    sub = classification.get("tech_subcategory") or "other"
    base = _PITCH_ANGLES.get(sub, _PITCH_ANGLES["other"])
    label = classification.get("label", "")
    prefix = f"[{label}] " if label else ""
    return f"{prefix}{base}"


def pitch_for_category(category: str, is_technical: bool) -> str:
    """Same pitch-angle lookup as suggest_pitch(), but keyed directly off an
    already-known category (e.g. from AI classification) instead of re-deriving
    it from job title keywords."""
    base = _PITCH_ANGLES.get(category, _PITCH_ANGLES["other"])
    label = (TECH_SUBCATEGORIES if is_technical else NON_TECH_SUBCATEGORIES).get(category, category.replace("_", " ").title())
    return f"[{label}] {base}"
