"""
Contacts Intelligence Dashboard — a dedicated view (parallel to the admin
panel) for everything about the contacts pool:

- Every uploaded contact is analysed (title, company, and any enrichment
  columns) and classified as technical / non-technical, with a sub-category
  for technical roles (development, testing, cloud, devops, data, security,
  product) and for non-technical roles (executive, sales, marketing, hr,
  finance, operations, other).
- Filters across all of that, plus who added what and how many.
- Bulk actions: delete, re-segregate by designation, assign to a list or spin
  up a new one.
"""

import json
from collections import Counter
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.db import (
    Contact, ContactList, Campaign, ImportBatch, User,
    TECH_SUBCATEGORIES, NON_TECH_SUBCATEGORIES,
)
from backend.services import icp as icp_service
from backend.services.auth import get_user_from_token, is_admin, log_audit

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _current_user(authorization: Optional[str] = Header(None), db: Session = Depends(get_db)) -> Optional[User]:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    user = get_user_from_token(db, authorization.split(" ", 1)[1].strip())
    if user and not user.is_active:
        raise HTTPException(403, "Your account has been restricted. Contact an admin.")
    return user


def _visible_contacts(db: Session, user: Optional[User]):
    q = db.query(Contact)
    if user and is_admin(user):
        return q
    return q.filter(Contact.owner_id == user.id) if user else q.filter(Contact.owner_id.is_(None))


def _owned_ids(db: Session, ids: List[int], user: Optional[User]) -> List[int]:
    if user and is_admin(user):
        return ids
    q = db.query(Contact.id).filter(Contact.id.in_(ids))
    q = q.filter(Contact.owner_id == user.id) if user else q.filter(Contact.owner_id.is_(None))
    return [r[0] for r in q.all()]


# ── Stats overview ───────────────────────────────────────────────────────────

@router.get("/contacts/stats")
def contacts_stats(db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    contacts = _visible_contacts(db, user).all()

    tech_ct = Counter(c.tech_category or "unclassified" for c in contacts)
    tech_sub_ct = Counter(c.tech_subcategory for c in contacts if c.tech_category == "technical" and c.tech_subcategory)
    nontech_sub_ct = Counter(c.tech_subcategory for c in contacts if c.tech_category == "non_technical" and c.tech_subcategory)

    by_owner: Counter = Counter()
    owner_names: dict = {}
    for c in contacts:
        key = c.owner_id or 0
        by_owner[key] += 1
    if by_owner:
        owners = db.query(User).filter(User.id.in_([k for k in by_owner if k])).all()
        owner_names = {o.id: o.name for o in owners}

    icp_matched = sum(1 for c in contacts if c.icp_match is True)
    icp_unmatched = sum(1 for c in contacts if c.icp_match is False)
    icp_pending = sum(1 for c in contacts if c.icp_pending)
    icp_not_checked = sum(1 for c in contacts if c.icp_match is None)

    return {
        "total_contacts": len(contacts),
        "technical": tech_ct.get("technical", 0),
        "non_technical": tech_ct.get("non_technical", 0),
        "unclassified": tech_ct.get("unclassified", 0),
        "technical_breakdown": [
            {"key": k, "label": TECH_SUBCATEGORIES.get(k, k), "count": v}
            for k, v in sorted(tech_sub_ct.items(), key=lambda x: -x[1])
        ],
        "non_technical_breakdown": [
            {"key": k, "label": NON_TECH_SUBCATEGORIES.get(k, k), "count": v}
            for k, v in sorted(nontech_sub_ct.items(), key=lambda x: -x[1])
        ],
        "by_user": [
            {"owner_id": k or None, "owner_name": owner_names.get(k, "Unassigned / legacy"), "count": v}
            for k, v in sorted(by_owner.items(), key=lambda x: -x[1])
        ],
        "icp": {
            "matched": icp_matched,
            "unmatched": icp_unmatched,
            "pending_decision": icp_pending,
            "no_icp_to_check": icp_not_checked,
        },
    }


# ── Filterable contact list for the dashboard ────────────────────────────────

@router.get("/contacts")
def dashboard_contacts(
    tech_category: Optional[str] = None,       # technical | non_technical
    tech_subcategory: Optional[str] = None,    # development | testing | cloud | devops | ...
    owner_id: Optional[int] = None,
    campaign_id: Optional[int] = None,
    custom_list_id: Optional[int] = None,
    icp_match: Optional[bool] = None,
    icp_pending_only: bool = False,
    search: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(_current_user),
):
    q = _visible_contacts(db, user)
    if tech_category:
        q = q.filter(Contact.tech_category == tech_category)
    if tech_subcategory:
        q = q.filter(Contact.tech_subcategory == tech_subcategory)
    if owner_id is not None:
        q = q.filter(Contact.owner_id == owner_id)
    if campaign_id is not None:
        q = q.filter(Contact.campaign_id == campaign_id)
    if custom_list_id is not None:
        q = q.filter(Contact.custom_list_id == custom_list_id)
    if icp_match is not None:
        q = q.filter(Contact.icp_match == icp_match)
    if icp_pending_only:
        q = q.filter(Contact.icp_pending.is_(True))
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            (Contact.name.ilike(like)) | (Contact.company.ilike(like)) |
            (Contact.job_title.ilike(like)) | (Contact.email.ilike(like))
        )

    total = q.count()
    rows = q.order_by(Contact.created_at.desc()).offset(offset).limit(min(limit, 1000)).all()
    return {
        "total": total,
        "contacts": [
            {
                "id": c.id, "name": c.name, "email": c.email, "company": c.company,
                "job_title": c.job_title, "owner_id": c.owner_id,
                "campaign_id": c.campaign_id, "custom_list_id": c.custom_list_id,
                "tech_category": c.tech_category, "tech_subcategory": c.tech_subcategory,
                "pitch_suggestion": c.pitch_suggestion,
                "icp_match": c.icp_match, "icp_reason": c.icp_reason, "icp_pending": c.icp_pending,
                "status": c.status.value if c.status else None, "created_at": c.created_at,
            }
            for c in rows
        ],
    }


# ── Custom lists ──────────────────────────────────────────────────────────────

class ListCreate(BaseModel):
    name: str


@router.get("/lists")
def list_contact_lists(db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    q = db.query(ContactList)
    q = q if (user and is_admin(user)) else (q.filter(ContactList.owner_id == user.id) if user else q.filter(ContactList.owner_id.is_(None)))
    lists = q.order_by(ContactList.created_at.desc()).all()
    result = []
    for l in lists:
        n = db.query(Contact).filter(Contact.custom_list_id == l.id).count()
        result.append({"id": l.id, "name": l.name, "created_at": l.created_at, "contact_count": n})
    return result


@router.post("/lists")
def create_contact_list(payload: ListCreate, db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    name = payload.name.strip()
    if not name:
        raise HTTPException(400, "List name is required")
    cl = ContactList(name=name, owner_id=user.id if user else None)
    db.add(cl)
    db.commit()
    db.refresh(cl)
    log_audit(db, user.id if user else None, "contact_list_created", f"Created list '{name}'")
    return {"id": cl.id, "name": cl.name, "created_at": cl.created_at}


@router.delete("/lists/{list_id}")
def delete_contact_list(list_id: int, db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    cl = db.query(ContactList).filter(ContactList.id == list_id).first()
    if not cl:
        raise HTTPException(404, "List not found")
    if not (user and is_admin(user)):
        owner_ok = (user and cl.owner_id == user.id) or (not user and cl.owner_id is None)
        if not owner_ok:
            raise HTTPException(403, "You don't have access to this list")
    db.query(Contact).filter(Contact.custom_list_id == list_id).update({Contact.custom_list_id: None})
    db.delete(cl)
    db.commit()
    return {"message": "List deleted. Contacts kept, just unassigned from the list."}


# ── Bulk actions on contacts ─────────────────────────────────────────────────

class BulkIdsIn(BaseModel):
    ids: List[int]


class BulkAssignListIn(BaseModel):
    ids: List[int]
    list_id: Optional[int] = None
    new_list_name: Optional[str] = None


@router.post("/contacts/bulk/delete")
def dashboard_bulk_delete(payload: BulkIdsIn, db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    ids = _owned_ids(db, payload.ids, user)
    if not ids:
        raise HTTPException(403, "No accessible contacts in the selection")
    deleted = db.query(Contact).filter(Contact.id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    log_audit(db, user.id if user else None, "contacts_deleted", f"Dashboard bulk-deleted {deleted} contacts")
    return {"deleted": deleted}


@router.post("/contacts/bulk/resegregate")
async def bulk_resegregate(payload: BulkIdsIn, db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    """Re-run technical/non-technical + sub-category classification (and pitch
    suggestion) for the selected contacts — useful after editing job titles or
    adding enrichment data in bulk. Uses the same AI analysis as upload/create."""
    from backend.services import ai_generator

    ids = _owned_ids(db, payload.ids, user)
    if not ids:
        raise HTTPException(403, "No accessible contacts in the selection")
    contacts = db.query(Contact).filter(Contact.id.in_(ids)).all()

    items = []
    for c in contacts:
        enrichment_text = " ".join(filter(None, [c.linkedin_headline, c.linkedin_summary, c.linkedin_skills]))
        items.append({"key": str(c.id), "name": c.name, "job_title": c.job_title, "company": c.company, "enrichment": enrichment_text})

    icp_definition = ""
    campaign_ids = {c.campaign_id for c in contacts if c.campaign_id}
    if len(campaign_ids) == 1:
        campaign = db.query(Campaign).filter(Campaign.id == next(iter(campaign_ids))).first()
        if campaign and campaign.icp_definition and not icp_service.icp_is_empty(campaign.icp_definition):
            icp_definition = campaign.icp_definition

    results = await ai_generator.ai_classify_contacts(items, icp_definition)
    for c in contacts:
        result = results.get(str(c.id), {})
        is_technical = bool(result.get("is_technical"))
        category = result.get("category") or "other"
        c.tech_category = "technical" if is_technical else "non_technical"
        c.tech_subcategory = category
        c.pitch_suggestion = icp_service.pitch_for_category(category, is_technical)
        if icp_definition:
            c.icp_match = result.get("icp_match")
            c.icp_reason = result.get("reason", "")
            c.icp_pending = c.icp_match is False
        c.updated_at = datetime.utcnow()
    db.commit()
    log_audit(db, user.id if user else None, "contacts_resegregated", f"Re-classified {len(contacts)} contacts via AI analysis")
    return {"updated": len(contacts)}


@router.post("/contacts/bulk/assign-list")
def bulk_assign_list(payload: BulkAssignListIn, db: Session = Depends(get_db), user: Optional[User] = Depends(_current_user)):
    ids = _owned_ids(db, payload.ids, user)
    if not ids:
        raise HTTPException(403, "No accessible contacts in the selection")

    list_id = payload.list_id
    if not list_id:
        name = (payload.new_list_name or "").strip()
        if not name:
            raise HTTPException(400, "Provide list_id or new_list_name")
        cl = ContactList(name=name, owner_id=user.id if user else None)
        db.add(cl)
        db.commit()
        db.refresh(cl)
        list_id = cl.id
    else:
        cl = db.query(ContactList).filter(ContactList.id == list_id).first()
        if not cl:
            raise HTTPException(404, "List not found")

    updated = db.query(Contact).filter(Contact.id.in_(ids)).update({Contact.custom_list_id: list_id}, synchronize_session=False)
    db.commit()
    log_audit(db, user.id if user else None, "contacts_assigned_to_list", f"Assigned {updated} contacts to list #{list_id}")
    return {"list_id": list_id, "assigned": updated}
