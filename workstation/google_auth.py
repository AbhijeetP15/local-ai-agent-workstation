"""One-time Google sign-in for live Gmail and Calendar (free; uses your own OAuth client).

    workstation google-login

stores a refresh token at ``WS_GOOGLE_TOKEN_FILE`` so the agents can use your account
afterwards. Setup steps are in the README ("Connect your real Gmail and Calendar").
"""

from __future__ import annotations

from pathlib import Path

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.events",
]


class GoogleAuthError(RuntimeError):
    pass


def login(client_secrets: Path, token_file: Path) -> Path:
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not Path(client_secrets).exists():
        raise GoogleAuthError(f"OAuth client file not found: {client_secrets}. See the README setup steps.")
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
    creds = flow.run_local_server(port=0, open_browser=True)
    token_file = Path(token_file).expanduser()
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(creds.to_json(), encoding="utf-8")
    token_file.chmod(0o600)
    return token_file


def load_credentials(token_file: Path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    token_file = Path(token_file).expanduser()
    if not token_file.exists():
        raise GoogleAuthError("Not signed in to Google. Run `workstation google-login` first.")
    creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds
