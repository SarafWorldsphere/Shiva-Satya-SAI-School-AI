import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import text
from sqlalchemy.orm import Session
from config.database import SessionLocal
from models import AIUsageLog

_TENANT_CACHE: dict[tuple[str, str], str] = {}
_MODEL_ATTRS_CACHE: Optional[set[str]] = None


def _get_ai_usage_log_model_attrs() -> set[str]:
    global _MODEL_ATTRS_CACHE
    if _MODEL_ATTRS_CACHE is not None:
        return _MODEL_ATTRS_CACHE
    try:
        _MODEL_ATTRS_CACHE = set(AIUsageLog.__table__.columns.keys())
    except Exception:
        _MODEL_ATTRS_CACHE = {
            "client_name",
            "user_email",
            "module_name",
            "feature_used",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "created_at",
        }
    return _MODEL_ATTRS_CACHE


def _parse_uuid_or_str(val: Optional[str]):
    if not val:
        return None
    try:
        return uuid.UUID(str(val).strip())
    except (ValueError, TypeError, AttributeError):
        return str(val).strip()


def _resolve_tenant_id(db: Session, client_name: str, user_email: str) -> Optional[str]:
    cname = (client_name or "").strip().lower()
    uemail = (user_email or "").strip().lower()
    cache_key = (cname, uemail)
    if cache_key in _TENANT_CACHE:
        return _TENANT_CACHE[cache_key]

    row = None
    try:
        if uemail:
            row = db.execute(
                text(
                    """
                    SELECT tenant_id::text
                    FROM ai_usage_logs
                    WHERE lower(user_email) = :uemail AND tenant_id IS NOT NULL
                    LIMIT 1
                    """
                ),
                {"uemail": uemail},
            ).fetchone()

        if not row and cname:
            row = db.execute(
                text(
                    """
                    SELECT tenant_id::text
                    FROM ai_usage_logs
                    WHERE lower(client_name) = :cname AND tenant_id IS NOT NULL
                    LIMIT 1
                    """
                ),
                {"cname": cname},
            ).fetchone()

        if not row:
            row = db.execute(
                text("SELECT tenant_id::text FROM platform.tenants LIMIT 1")
            ).fetchone()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        return None

    tid = row[0] if row else None
    if tid:
        _TENANT_CACHE[cache_key] = tid
    return tid


def log_gemini_usage(
    db: Optional[Session],
    response,
    client_name: str,
    user_email: str,
    module_name: str,
    feature_name: str,
    tenant_id: Optional[str] = None,
    model_used: Optional[str] = None,
    user_role: Optional[str] = None,
):
    """
    Extracts token usage + user/timestamp metadata from a Gemini response and
    persists it reliably to ai_usage_logs without post-commit refresh failures.
    """
    prompt_tokens = 0
    completion_tokens = 0

    if hasattr(response, "usage_metadata") and response.usage_metadata:
        prompt_tokens = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        completion_tokens = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

    total_tokens = prompt_tokens + completion_tokens
    clean_client = (client_name or "SSS").strip() or "SSS"
    clean_email = (user_email or "").strip().lower()
    now_utc = datetime.now(timezone.utc)

    own_session = db is None
    session = db if db is not None else SessionLocal()

    try:
        resolved_tid = tenant_id or _resolve_tenant_id(session, clean_client, clean_email)
        if resolved_tid:
            try:
                session.execute(
                    text("SELECT set_config('app.tenant_id', :tid, true)"),
                    {"tid": str(resolved_tid)},
                )
            except Exception:
                session.rollback()

        raw_kwargs = {
            "client_name": clean_client,
            "user_email": clean_email,
            "module_name": module_name,
            "feature_used": feature_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "created_at": now_utc,
        }
        if resolved_tid:
            raw_kwargs["tenant_id"] = _parse_uuid_or_str(resolved_tid)
        if model_used:
            raw_kwargs["model_name"] = model_used
        if user_role:
            raw_kwargs["user_role"] = user_role

        allowed_attrs = _get_ai_usage_log_model_attrs()
        safe_kwargs = {k: v for k, v in raw_kwargs.items() if k in allowed_attrs}

        new_log = AIUsageLog(**safe_kwargs)
        session.add(new_log)
        session.commit()
    except Exception as e:
        print(
            f"⚠️ Failed to log AI usage | user={clean_email or 'unknown'} | "
            f"client={clean_client} | module={module_name} | feature={feature_name} | "
            f"time={now_utc.isoformat()} | err={e}"
        )
        try:
            session.rollback()
        except Exception:
            pass
    finally:
        if own_session:
            session.close()