import argparse
import sys

from moderation_api.auth import generate_key
from moderation_api.db.models import ApiKey, User
from moderation_api.db.session import make_engine, make_session_factory
from moderation_api.ids import new_id
from moderation_api.settings import get_settings


def _session_factory():
    return make_session_factory(make_engine(get_settings().database_url))


def create_user(args) -> None:
    with _session_factory()() as db:
        db.merge(User(id=args.id, email=args.email, role=args.role))
        db.commit()
    print(f"user {args.id} ready")


def create_key(args) -> None:
    key, prefix, h = generate_key(args.env)
    with _session_factory()() as db:
        db.add(
            ApiKey(
                id=new_id("key"),
                user_id=args.user_id,
                name=args.name,
                environment=args.env,
                prefix=prefix,
                key_hash=h,
            )
        )
        db.commit()
    print("API key (shown once):")
    print(key)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation_api.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("create-user")
    u.add_argument("--id", required=True)
    u.add_argument("--email", required=True)
    u.add_argument("--role", default="developer")
    u.set_defaults(fn=create_user)
    k = sub.add_parser("create-key")
    k.add_argument("--user-id", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--env", choices=["live", "test"], default="test")
    k.set_defaults(fn=create_key)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
