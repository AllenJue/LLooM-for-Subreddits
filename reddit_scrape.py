"""
Public Reddit JSON API client (read-only, no OAuth).

Reddit requires a descriptive User-Agent string on all requests.
See: https://www.reddit.com/wiki/api

Endpoints used:
  GET /r/{subreddit}/{sort}.json  — listings (hot, new, top, rising)
  GET /r/{subreddit}/comments/{id}.json — post + comment tree

Append raw_json=1 to avoid HTML-escaped characters in JSON bodies.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, List, Optional

import requests

DEFAULT_USER_AGENT = os.environ.get(
    "REDDIT_USER_AGENT",
    "python:edp382f-cs-sentiment:v0.1 (by /u/LOCAL_DEV - set REDDIT_USER_AGENT)",
)


def _header_safe_ascii(s: str) -> str:
    """HTTP headers must be latin-1 encodable; strip/replace anything else."""
    return s.encode("latin-1", errors="replace").decode("latin-1")

REDDIT_ROOT = "https://www.reddit.com"


class RedditAPIError(Exception):
    pass


def _session(user_agent: Optional[str] = None) -> requests.Session:
    s = requests.Session()
    ua = _header_safe_ascii(user_agent or DEFAULT_USER_AGENT)
    s.headers.update(
        {
            "User-Agent": ua,
            "Accept": "application/json",
        }
    )
    return s


def _get_json(
    url: str,
    params: Optional[dict] = None,
    *,
    user_agent: Optional[str] = None,
    timeout: float = 30.0,
    max_retries: int = 5,
    retry_on_429: bool = True,
) -> Any:
    sess = _session(user_agent)
    p = dict(params or {})
    p.setdefault("raw_json", "1")
    backoff = 2.0
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        r = sess.get(url, params=p, timeout=timeout)
        if r.status_code == 429:
            last_err = RedditAPIError(
                "Rate limited (429). Increase --delay, set REDDIT_USER_AGENT, or wait."
            )
            if retry_on_429 and attempt < max_retries:
                time.sleep(backoff + random.uniform(0, 1))
                backoff = min(backoff * 2, 120)
                continue
            raise last_err
        if r.status_code != 200:
            raise RedditAPIError(f"HTTP {r.status_code} for {url}: {r.text[:200]}")
        return r.json()
    raise last_err or RedditAPIError("Request failed")


@dataclass
class RedditPost:
    id: str
    subreddit: str
    title: str
    selftext: str
    author: Optional[str]
    permalink: str
    url: str
    score: int
    num_comments: int
    created_utc: float
    raw: dict = field(repr=False, default_factory=dict)


@dataclass
class RedditComment:
    id: str
    body: str
    author: Optional[str]
    parent_id: str
    depth: int
    score: int
    permalink: str
    raw: dict = field(repr=False, default_factory=dict)


def _post_from_thing(thing: dict) -> RedditPost:
    d = thing["data"]
    return RedditPost(
        id=d["id"],
        subreddit=d.get("subreddit", ""),
        title=d.get("title", ""),
        selftext=d.get("selftext", "") or "",
        author=d.get("author"),
        permalink=d.get("permalink", ""),
        url=d.get("url", ""),
        score=int(d.get("score") or 0),
        num_comments=int(d.get("num_comments") or 0),
        created_utc=float(d.get("created_utc") or 0),
        raw=d,
    )


def fetch_subreddit_listing(
    subreddit: str,
    sort: str = "hot",
    limit: int = 25,
    after: Optional[str] = None,
    *,
    top_time: Optional[str] = None,
    user_agent: Optional[str] = None,
) -> tuple[List[RedditPost], Optional[str]]:
    """
    Fetch a page of posts from /r/{subreddit}/{sort}.json

    sort: hot | new | top | rising (and others Reddit exposes)

    For ``sort="top"`` or ``"controversial"``, pass ``top_time`` as one of
    hour, day, week, month, year, all (Reddit query param ``t``).

    Returns (posts, after_token) for pagination via the ``after`` parameter.
    """
    url = f"{REDDIT_ROOT}/r/{subreddit}/{sort}.json"
    params: dict = {"limit": min(limit, 100)}
    if after:
        params["after"] = after
    if top_time and sort in ("top", "controversial"):
        params["t"] = top_time
    data = _get_json(url, params, user_agent=user_agent)
    children = data.get("data", {}).get("children", [])
    posts = []
    for ch in children:
        if ch.get("kind") == "t3" and "data" in ch:
            posts.append(_post_from_thing(ch))
    after_token = data.get("data", {}).get("after")
    return posts, after_token


def _walk_comments(
    node: dict,
    depth: int,
    out: List[RedditComment],
    *,
    max_depth: Optional[int],
) -> None:
    if node.get("kind") != "t1":
        return
    d = node.get("data") or {}
    body = d.get("body")
    if body is None:
        return
    cid = d.get("id", "")
    out.append(
        RedditComment(
            id=cid,
            body=body,
            author=d.get("author"),
            parent_id=d.get("parent_id", ""),
            depth=depth,
            score=int(d.get("score") or 0),
            permalink=d.get("permalink", ""),
            raw=d,
        )
    )
    if max_depth is not None and depth >= max_depth:
        return
    replies = d.get("replies")
    if not replies or not isinstance(replies, dict):
        return
    inner = replies.get("data", {}).get("children", [])
    for child in inner:
        _walk_comments(child, depth + 1, out, max_depth=max_depth)


def fetch_post_and_comments(
    subreddit: str,
    post_id: str,
    *,
    comment_limit: Optional[int] = None,
    max_comment_depth: Optional[int] = None,
    user_agent: Optional[str] = None,
) -> tuple[RedditPost, List[RedditComment]]:
    """
    Fetch one submission and its comment tree.

    ``post_id`` is the base-36 id from the URL
    (e.g. .../comments/1sa5tsv/... -> ``1sa5tsv``).
    """
    url = f"{REDDIT_ROOT}/r/{subreddit}/comments/{post_id}.json"
    params = {}
    if comment_limit is not None:
        params["limit"] = comment_limit
    listing_pair = _get_json(url, params, user_agent=user_agent)
    if not isinstance(listing_pair, list) or len(listing_pair) < 2:
        raise RedditAPIError("Unexpected comments response shape")

    post_thing = listing_pair[0]["data"]["children"][0]
    if post_thing.get("kind") != "t3":
        raise RedditAPIError("First child is not a link (t3)")
    post = _post_from_thing(post_thing)

    comments: List[RedditComment] = []
    for ch in listing_pair[1].get("data", {}).get("children", []):
        _walk_comments(ch, 0, comments, max_depth=max_comment_depth)

    return post, comments


def polite_delay(seconds: float = 1.0) -> None:
    """Call between requests to reduce risk of rate limits."""
    time.sleep(seconds)


def iter_posts_since(
    subreddit: str,
    since_utc: float,
    *,
    page_size: int = 100,
    delay_sec: float = 1.5,
    max_pages: Optional[int] = None,
    user_agent: Optional[str] = None,
    progress: Optional[Callable[[int, RedditPost], None]] = None,
) -> Iterator[RedditPost]:
    """
    Walk `/r/{subreddit}/new` from newest backward and yield posts with
    ``created_utc >= since_utc``.

    This enumerates **new** submissions (not "top of the past year", which is a
    different listing: use ``fetch_subreddit_listing(..., sort="top", top_time="year")``).

    Reddit does not publish a fixed requests-per-minute quota for unauthenticated
    JSON; use a conservative ``delay_sec`` (1–2s+) and a descriptive User-Agent.
    """
    after: Optional[str] = None
    pages = 0
    total = 0
    while True:
        if max_pages is not None and pages >= max_pages:
            break
        posts, after_token = fetch_subreddit_listing(
            subreddit,
            sort="new",
            limit=min(page_size, 100),
            after=after,
            user_agent=user_agent,
        )
        if not posts:
            break
        for p in posts:
            if p.created_utc >= since_utc:
                total += 1
                if progress:
                    progress(total, p)
                yield p
            else:
                return
        pages += 1
        if not after_token:
            break
        after = after_token
        polite_delay(delay_sec)


def post_to_jsonable(post: RedditPost) -> dict:
    """Serialize for JSON/JSONL (excludes raw by default)."""
    return {
        "id": post.id,
        "subreddit": post.subreddit,
        "title": post.title,
        "selftext": post.selftext,
        "author": post.author,
        "permalink": post.permalink,
        "url": post.url,
        "score": post.score,
        "num_comments": post.num_comments,
        "created_utc": post.created_utc,
    }


if __name__ == "__main__":
    import argparse
    import json as _json

    p = argparse.ArgumentParser(
        description="Reddit JSON: one post+comments, or paginate /new since a time window."
    )
    p.add_argument("subreddit", nargs="?", help="e.g. csMajors")
    p.add_argument(
        "--collect-since-days",
        type=float,
        default=None,
        metavar="N",
        help="Paginate /new and write all posts from the last N days to --out (JSONL).",
    )
    p.add_argument(
        "--out",
        default="posts.jsonl",
        help="Output path for --collect-since-days (default: posts.jsonl)",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds between listing pages (default: 1.5)",
    )
    p.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Stop after this many pages (debug / cap workload)",
    )
    p.add_argument("--sort", default="hot", help="hot, new, top, rising, ...")
    p.add_argument("--pick", type=int, default=0, help="Index in listing (default: first post)")
    p.add_argument("--post-id", default=None, help="Base-36 post id if you skip listing")
    p.add_argument("--limit-comments", type=int, default=None)
    p.add_argument("--max-depth", type=int, default=None)
    args = p.parse_args()

    if args.collect_since_days is not None:
        if not args.subreddit:
            p.error("subreddit is required with --collect-since-days")
        since = time.time() - args.collect_since_days * 86400.0
        n = 0
        with open(args.out, "w", encoding="utf-8") as f:
            for post in iter_posts_since(
                args.subreddit,
                since,
                delay_sec=args.delay,
                max_pages=args.max_pages,
            ):
                f.write(_json.dumps(post_to_jsonable(post), ensure_ascii=False) + "\n")
                n += 1
        print(_json.dumps({"written": n, "path": args.out, "since_utc": since}, indent=2))
        raise SystemExit(0)

    if not args.subreddit:
        p.error("subreddit is required unless using --collect-since-days")

    if args.post_id:
        pid = args.post_id
    else:
        posts, _ = fetch_subreddit_listing(
            args.subreddit, sort=args.sort, limit=max(args.pick + 1, 1)
        )
        if not posts:
            raise SystemExit("No posts returned")
        pid = posts[args.pick].id

    post, comments = fetch_post_and_comments(
        args.subreddit,
        pid,
        comment_limit=args.limit_comments,
        max_comment_depth=args.max_depth,
    )
    out = {
        "post": {
            "id": post.id,
            "title": post.title,
            "selftext": post.selftext,
            "author": post.author,
            "score": post.score,
            "num_comments": post.num_comments,
            "permalink": post.permalink,
        },
        "comments": [
            {
                "id": c.id,
                "body": c.body,
                "author": c.author,
                "depth": c.depth,
                "score": c.score,
            }
            for c in comments
        ],
    }
    print(_json.dumps(out, ensure_ascii=False, indent=2))
