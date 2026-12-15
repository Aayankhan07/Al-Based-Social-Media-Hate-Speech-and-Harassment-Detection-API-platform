import argparse
import getpass
import hashlib
import json
import math
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import select

from moderation_api.auth import KeyPrefixCollision, issue_key
from moderation_api.auth_console import ROLE_RANK
from moderation_api.db.models import ApiKey, ModelVersion, User
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.ids import new_id
from moderation_api.services.audit import write_audit
from moderation_api.services.governance import (
    PromotionBlocked,
    PromotionConflict,
    get_version,
    promote,
    shadow_report,
)
from moderation_api.services.retention import purge_inputs
from moderation_api.services.usage import redo_day, rollup
from moderation_api.settings import get_settings


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _session_factory():
    return make_session_factory(make_engine(get_settings().database_url))


def create_user(args) -> None:
    with _session_factory()() as db:
        existing = db.get(User, args.id)
        if existing is not None:
            if existing.role != args.role:
                sys.exit(
                    f"user {args.id} already exists with role {existing.role}; "
                    "use set-role to change it (audited)"
                )
        else:
            db.add(User(id=args.id, email=args.email, role=args.role))
            db.commit()
    print(f"user {args.id} ready")


def create_key(args) -> None:
    with _session_factory()() as db:
        try:
            key, _ = issue_key(
                db,
                args.env,
                lambda prefix, digest: ApiKey(
                    id=new_id("key"),
                    user_id=args.user_id,
                    name=args.name,
                    environment=args.env,
                    prefix=prefix,
                    key_hash=digest,
                    **({"rate_limit_per_min": args.rate_limit} if args.rate_limit else {}),
                ),
            )
        except KeyPrefixCollision:
            sys.exit("could not allocate a unique key prefix; run the command again")
    print("API key (shown once):")
    print(key)


def _default_actor() -> str:
    try:
        return f"cli:{getpass.getuser()}"
    except (OSError, KeyError):  # no login name in some containers
        return "cli"


def set_role(args) -> None:
    with _session_factory()() as db:
        user = db.get(User, args.id)
        old = user.role if user else None
        if user is None:
            if not args.email:
                sys.exit(f"user {args.id} not found; pass --email to create it")
            user = User(id=args.id, email=args.email, role=args.role)
            db.add(user)
        else:
            user.role = args.role
        write_audit(
            db,
            actor_id=args.actor,
            action="user.role_changed",
            subject=args.id,
            detail={"from": old, "to": args.role},
        )
        db.commit()
    print(f"user {args.id} role {args.role}")


def purge(args) -> None:
    days = args.days if args.days is not None else get_settings().input_retention_days
    with _session_factory()() as db:
        n = purge_inputs(db, now=datetime.now(UTC), retention_days=days)
    print(f"purged inputs of {n} requests older than {days} days")


def rollup_usage(args) -> None:
    today = datetime.now(UTC).date()
    with _session_factory()() as db:
        if args.date:
            try:
                days = redo_day(db, date.fromisoformat(args.date), today)
            except ValueError as e:
                sys.exit(str(e))
        else:
            days = rollup(db, today)
    print("usage_daily materialised:", ", ".join(d.isoformat() for d in days) or "nothing pending")


def list_models(args) -> None:
    with _session_factory()() as db:
        q = select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version)
        if args.detector:
            q = q.where(ModelVersion.detector == args.detector)
        for mv in db.scalars(q):
            print(f"{mv.version}\t{mv.detector}\t{mv.status}\t{mv.artifact_uri}")


def promote_cmd(args) -> None:
    with _session_factory()() as db:
        try:
            frm = get_version(db, args.version).status
            mv = promote(db, args.version, args.status, actor_id=args.actor, note=args.note)
        except LookupError:
            print(f"model version {args.version} not found")
            sys.exit(1)
        except PromotionConflict as e:
            print(f"promotion conflict: {e}")
            sys.exit(1)
        except PromotionBlocked as e:
            print("promotion blocked:")
            for reason in e.reasons:
                print(f"  - {reason}")
            sys.exit(1)
    print(f"{mv.version}: {frm} -> {mv.status}")


def report_cmd(args) -> None:
    with _session_factory()() as db:
        try:
            print(json.dumps(shadow_report(db, args.version), indent=2))
        except LookupError:
            print(f"model version {args.version} not found")
            sys.exit(1)


ATTACHABLE_KEYS = ("benchmark",)


def _has_non_finite(x) -> bool:
    if isinstance(x, float):
        return not math.isfinite(x)
    if isinstance(x, dict):
        return any(_has_non_finite(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_non_finite(v) for v in x)
    return False


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


def attach_metrics(args) -> None:
    raw = Path(args.file).read_bytes()
    try:
        data = json.loads(raw, parse_constant=_reject_constant)
    except ValueError as e:
        sys.exit(f"{args.file}: not valid JSON ({e}); NaN and Infinity are not allowed")
    if not isinstance(data, dict):
        sys.exit(f"{args.file}: the benchmark block must be a JSON object")
    if not isinstance(data.get("systems"), dict):
        sys.exit(f"{args.file}: the benchmark block needs a `systems` object")
    if _has_non_finite(data):  # e.g. 1e999 parses to inf
        sys.exit(f"{args.file}: NaN and Infinity are not allowed")
    with _session_factory()() as db:
        try:
            mv = get_version(db, args.version)
        except LookupError:
            sys.exit(f"model version {args.version} not found")
        # Our own row of the table must have been measured on this very artifact.
        ours = data["systems"].get("ours")
        measured = ours.get("version") if isinstance(ours, dict) else None
        if not isinstance(measured, str) or not measured:
            sys.exit(f"{args.file}: the benchmark has no systems.ours.version; cannot attach")
        if measured != args.version:
            sys.exit(
                f"{args.file}: the benchmark measured {measured!r} (systems.ours.version) but "
                f"you are attaching it to {args.version!r}; rerun the benchmark on that version"
            )
        # A new dict, so SQLAlchemy sees the JSON column change.
        mv.metrics = {**(mv.metrics or {}), args.key: data}
        write_audit(
            db,
            actor_id=args.actor,
            action="model.metrics_attached",
            subject=args.version,
            detail={"key": args.key, "sha256": hashlib.sha256(raw).hexdigest()},
        )
        db.commit()
    print(f"attached {args.key} to {args.version}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation_api.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("create-user")
    u.add_argument("--id", required=True)
    u.add_argument("--email", required=True)
    u.add_argument("--role", default="developer", choices=sorted(ROLE_RANK))
    u.set_defaults(fn=create_user)
    k = sub.add_parser("create-key")
    k.add_argument("--user-id", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--env", choices=["live", "test"], default="test")
    k.add_argument(
        "--rate-limit", type=_positive_int, default=None, help="requests per minute (default 60)"
    )
    k.set_defaults(fn=create_key)
    r = sub.add_parser("set-role", help="grant a console role (audited)")
    r.add_argument("--id", required=True, help="Supabase auth user id")
    r.add_argument("--role", required=True, choices=sorted(ROLE_RANK))
    r.add_argument("--email", help="needed only when the user has never signed in")
    r.add_argument("--actor", default=_default_actor())
    r.set_defaults(fn=set_role)
    g = sub.add_parser("purge-inputs", help="null stored inputs past INPUT_RETENTION_DAYS")
    g.add_argument("--days", type=int, default=None)
    g.set_defaults(fn=purge)
    ru = sub.add_parser("rollup-usage", help="materialise usage_daily up to yesterday (UTC)")
    ru.add_argument("--date", default=None, help="redo one finished day, YYYY-MM-DD (before today)")
    ru.set_defaults(fn=rollup_usage)
    m = sub.add_parser("models", help="list model versions")
    m.add_argument("--detector")
    m.set_defaults(fn=list_models)
    pr = sub.add_parser("promote", help="change a model version's status (audited)")
    pr.add_argument("version")
    pr.add_argument("status", choices=["shadow", "active", "retired"])
    pr.add_argument("--note", help="override note when shadow agreement is below 85%")
    pr.add_argument("--actor", default=_default_actor())
    pr.set_defaults(fn=promote_cmd)
    sr = sub.add_parser("shadow-report", help="print the shadow report as JSON")
    sr.add_argument("version")
    sr.set_defaults(fn=report_cmd)
    am = sub.add_parser(
        "attach-metrics", help="store a JSON block in a version's metrics (audited)"
    )
    am.add_argument("version")
    am.add_argument("file")
    # DECISION: only `benchmark` can be attached, so promotion-gate metrics cannot be edited here.
    am.add_argument("--key", choices=ATTACHABLE_KEYS, required=True)
    am.add_argument("--actor", default=_default_actor())
    am.set_defaults(fn=attach_metrics)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
