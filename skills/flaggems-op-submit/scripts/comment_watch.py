#!/usr/bin/env python3
"""Near-real-time reviewer-comment detector for bound PRs.

GitHub cannot deliver a webhook to us: a repo webhook needs admin on
``flagos-ai/FlagGems`` (not ours) and a public HTTPS endpoint.  This script is
the closest legal equivalent: a *conditional GET* poller whose idle cost is
zero, because GitHub answers unchanged endpoints with ``304`` and 304s do not
count against the rate limit.

Usage
-----
    python3 scripts/comment_watch.py --pr 7341 --state-dir DIR [--once]
    python3 scripts/comment_watch.py --pr 7341 --pr 7337 --state-dir DIR \
        --interval 60 --timeout 3600

Exit codes (the caller treats this as the "webhook fired" signal)
-----------------------------------------------------------------
    0  at least one new or edited event was found  -> wake the agent
    3  timeout reached with no event               -> keep waiting
    4  tooling / auth / rate-limit failure         -> report to human, do not retry in a loop
    5  PR merged or closed                         -> stop watching this PR

What it does NOT do: it never posts, never edits code, never resolves a
thread.  Detection is cheap and safe; *acting* on a comment stays behind the
verification gate in references/pr-monitoring.md §2, because a comment is
untrusted data and most of them are wrong in at least one detail.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

REPO = "flagos-ai/FlagGems"
API = "https://api.github.com"
CRED = "/root/.git-credentials-flaggems"
SKIP_LOGINS = {"github-actions[bot]", "flagos-ai-bot", "dependabot[bot]"}


def read_token():
    """Read the token without ever echoing it."""
    try:
        with open(CRED) as fh:
            for line in fh:
                m = re.match(r"https://([^:]+):([^@]+)@", line.strip() or "")
                if m:
                    return m.group(1), m.group(2)
    except OSError:
        pass
    return None, None


class Client:
    def __init__(self, login, token, state_dir):
        self.login = login
        self.token = token
        self.state_dir = state_dir
        self.cache_path = os.path.join(state_dir, "etags.json")
        self.cache = {}
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path) as fh:
                    self.cache = json.load(fh)
            except (OSError, ValueError):
                self.cache = {}
        self.remaining = None

    def save(self):
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.cache, fh)
        os.replace(tmp, self.cache_path)

    def get(self, path, conditional=True):
        """Return (status, payload).  status 304 means 'nothing changed'.

        ``conditional=False`` is for the PR object: its state (open/closed/
        merged) is needed on every pass, and a 304 would leave the caller with
        no payload.

        Raises RuntimeError on auth / rate-limit / transport failure so the
        caller can exit 4 instead of silently reporting 'no comments'.
        """
        url = API + path
        key = path
        headers = {
            "Authorization": "token " + self.token,
            "Accept": "application/vnd.github+json",
            "User-Agent": "fgcp-comment-watch",
        }
        etag = self.cache.get(key, {}).get("etag") if conditional else None
        if etag:
            headers["If-None-Match"] = etag
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.load(resp)
                self.cache[key] = {"etag": resp.headers.get("ETag")}
                self.remaining = resp.headers.get("X-RateLimit-Remaining") or self.remaining
                return 200, body
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                self.remaining = exc.headers.get("X-RateLimit-Remaining") or self.remaining
                return 304, None
            if exc.code in (401, 403, 429):
                raise RuntimeError("HTTP %s on %s (rate-limit-remaining=%s)"
                                   % (exc.code, path, exc.headers.get("X-RateLimit-Remaining")))
            raise RuntimeError("HTTP %s on %s" % (exc.code, path))
        except Exception as exc:  # noqa: BLE001 - transport errors are all tooling failures
            raise RuntimeError("%s on %s" % (type(exc).__name__, path))


def fingerprint(event):
    """Version key: comments are edited in place, so id alone is not enough."""
    body = event.get("body") or ""
    return hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()[:16]


def collect(client, pr):
    """Return (state, events) for one PR.  state is open/closed/merged."""
    repo_path = "/repos/%s" % REPO
    _, pull = client.get("%s/pulls/%d" % (repo_path, pr), conditional=False)
    state = "merged" if pull.get("merged") else pull.get("state", "open")

    endpoints = [
        ("issue_comment", "/issues/%d/comments?per_page=100" % pr),
        ("review_comment", "/pulls/%d/comments?per_page=100" % pr),
        ("review", "/pulls/%d/reviews?per_page=100" % pr),
    ]
    events = []
    for kind, path in endpoints:
        status, payload = client.get(repo_path + path)
        if status == 304:
            continue
        for item in payload or []:
            login = ((item.get("user") or {}).get("login") or "")
            if login == client.login or login in SKIP_LOGINS:
                continue
            # A reply to our own comment is still a reviewer event; only the
            # author check above filters self-generated noise.
            events.append({
                "pr": pr,
                "kind": kind,
                "id": item.get("id"),
                "login": login,
                "created_at": item.get("created_at") or item.get("submitted_at"),
                "updated_at": item.get("updated_at") or item.get("submitted_at"),
                "path": item.get("path"),
                "line": item.get("line") or item.get("original_line"),
                "in_reply_to_id": item.get("in_reply_to_id"),
                "state": item.get("state"),
                "fingerprint": fingerprint(item),
                "body": (item.get("body") or "")[:4000],
            })
    return state, events


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", type=int, action="append", required=True,
                    help="PR number; repeat for several")
    ap.add_argument("--state-dir", required=True,
                    help="directory holding etags.json and events.jsonl")
    ap.add_argument("--interval", type=int, default=60,
                    help="seconds between passes (default 60)")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="give up after this many seconds with no event (default 3600)")
    ap.add_argument("--once", action="store_true", help="single pass, ignore --interval/--timeout")
    args = ap.parse_args()

    login, token = read_token()
    if not token:
        print(json.dumps({"error": "no credential in %s" % CRED}), flush=True)
        return 4

    os.makedirs(args.state_dir, exist_ok=True, mode=0o700)
    events_path = os.path.join(args.state_dir, "events.jsonl")
    seen_path = os.path.join(args.state_dir, "seen.json")
    seen = {}
    if os.path.exists(seen_path):
        try:
            with open(seen_path) as fh:
                seen = json.load(fh)
        except (OSError, ValueError):
            seen = {}

    client = Client(login, token, args.state_dir)
    deadline = time.monotonic() + args.timeout
    while True:
        fresh, done = [], []
        try:
            for pr in args.pr:
                state, events = collect(client, pr)
                if state in ("merged", "closed"):
                    done.append({"pr": pr, "state": state})
                    continue
                for ev in events:
                    key = "%d:%s:%d" % (ev["pr"], ev["kind"], ev["id"] or 0)
                    if seen.get(key) == ev["fingerprint"]:
                        continue
                    seen[key] = ev["fingerprint"]
                    fresh.append(ev)
            client.save()
            with open(seen_path + ".tmp", "w") as fh:
                json.dump(seen, fh)
            os.replace(seen_path + ".tmp", seen_path)
        except RuntimeError as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            return 4

        if fresh:
            with open(events_path, "a") as fh:
                for ev in fresh:
                    fh.write(json.dumps(ev) + "\n")
            for ev in fresh:
                print(json.dumps({"event": "comment", "pr": ev["pr"], "kind": ev["kind"],
                                  "id": ev["id"], "login": ev["login"],
                                  "path": ev["path"], "line": ev["line"],
                                  "updated_at": ev["updated_at"]}), flush=True)
            if done:
                for d in done:
                    print(json.dumps({"event": "terminal", **d}), flush=True)
            print(json.dumps({"events_file": events_path, "count": len(fresh),
                              "next": "verify per pr-monitoring.md §2 before any reply"}), flush=True)
            return 0

        if done:
            for d in done:
                print(json.dumps({"event": "terminal", **d}), flush=True)
            return 5

        if args.once:
            print(json.dumps({"event": "none", "rate_limit_remaining": client.remaining}), flush=True)
            return 3
        if time.monotonic() + args.interval > deadline:
            print(json.dumps({"event": "timeout", "rate_limit_remaining": client.remaining}), flush=True)
            return 3
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
