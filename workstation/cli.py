"""Command line entry point.

workstation chat      interactive chat with y/n approval prompts
workstation ingest    (re)index workspace/docs into ChromaDB
workstation mcp           run the MCP server over stdio for other MCP clients
workstation google-login  connect your real Gmail and Google Calendar (one time)
workstation seed      create the sample workspace (add --reset to start over)
"""

from __future__ import annotations

import argparse
import asyncio
import json

from .config import get_settings


def _print_events(events: list[dict]) -> None:
    for e in events:
        if e["type"] == "route":
            print(f"  [supervisor -> {e['agent']}] {e['reason']}")
        elif e["type"] == "tool_call":
            status = "ok" if e["ok"] else "error"
            print(f"  [{e['agent']}] {e['tool']}({json.dumps(e['args'])[:120]}) -> {status}")
        elif e["type"] == "approval":
            print(f"  [approval] {'approved' if e['approved'] else 'rejected'}: {', '.join(e['actions'])}")


async def _chat() -> None:
    from .agent import Workstation
    from .workspace import seed_workspace

    settings = get_settings()
    seed_workspace(settings.workspace_dir)
    ws = await Workstation.create(settings)
    thread = ws.new_thread()
    print(f"Local AI Agent Workstation ({settings.llm_provider}:{settings.resolved_model})")
    print(f"Workspace: {settings.workspace_dir.resolve()}  |  type 'exit' to quit\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        result = await ws.send(text, thread)
        while True:
            _print_events(result.events)
            if result.status == "done":
                break
            print("\n  APPROVAL NEEDED")
            for action in result.pending:
                print(f"  - {action['tool']}: {json.dumps(action['args'], indent=2)}")
            answer = input("  approve? [y/N] ").strip().lower()
            result = await ws.decide(thread, approved=answer in {"y", "yes"})
        print(f"\nagent> {result.answer}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="workstation", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat")
    sub.add_parser("ingest")
    sub.add_parser("mcp")
    sub.add_parser("google-login", help="connect your real Gmail and Google Calendar (one time)")
    seed = sub.add_parser("seed")
    seed.add_argument("--reset", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command in (None, "chat"):
        asyncio.run(_chat())
    elif args.command == "ingest":
        from .rag import KnowledgeBase

        counts = KnowledgeBase(settings.chroma_dir).ingest_directory(settings.workspace_dir)
        for source, n in counts.items():
            print(f"{source}: {n} chunks")
    elif args.command == "mcp":
        from .mcp_server import build_server

        build_server(settings).run()
    elif args.command == "google-login":
        from .google_auth import login

        path = login(settings.google_client_secrets, settings.google_token_file)
        print(f"Signed in. Token saved to {path}. Set WS_GOOGLE_MODE=live to use your Gmail and Calendar.")
    elif args.command == "seed":
        from .workspace import seed_workspace

        print(seed_workspace(settings.workspace_dir, reset=args.reset))


if __name__ == "__main__":
    main()
