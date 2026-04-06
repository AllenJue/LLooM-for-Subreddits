"""Tests for reddit_scrape (mocked HTTP — no live Reddit in CI)."""

from unittest.mock import patch

import pytest

import reddit_scrape as rs


def _listing_json():
    return {
        "kind": "Listing",
        "data": {
            "after": "t3_next",
            "children": [
                {
                    "kind": "t3",
                    "data": {
                        "id": "abc123",
                        "subreddit": "csMajors",
                        "title": "Test post",
                        "selftext": "Body",
                        "author": "u1",
                        "permalink": "/r/csMajors/comments/abc123/t/",
                        "url": "https://example.com",
                        "score": 10,
                        "num_comments": 2,
                        "created_utc": 1700000000.0,
                    },
                }
            ],
        },
    }


def _comments_json():
    post = {
        "kind": "t3",
        "data": {
            "id": "abc123",
            "subreddit": "csMajors",
            "title": "Test post",
            "selftext": "Body",
            "author": "u1",
            "permalink": "/r/csMajors/comments/abc123/t/",
            "url": "https://example.com",
            "score": 10,
            "num_comments": 2,
            "created_utc": 1700000000.0,
        },
    }
    c1 = {
        "kind": "t1",
        "data": {
            "id": "c1",
            "body": "top comment",
            "author": "a",
            "parent_id": "t3_abc123",
            "score": 5,
            "permalink": "/r/csMajors/comments/abc123/t/c1/",
            "replies": {
                "data": {
                    "children": [
                        {
                            "kind": "t1",
                            "data": {
                                "id": "c2",
                                "body": "reply",
                                "author": "b",
                                "parent_id": "t1_c1",
                                "score": 2,
                                "permalink": "/r/csMajors/comments/abc123/t/c2/",
                                "replies": "",
                            },
                        }
                    ]
                }
            },
        },
    }
    return [
        {"data": {"children": [post]}},
        {"data": {"children": [c1]}},
    ]


def test_fetch_subreddit_listing():
    with patch("reddit_scrape._get_json") as gj:
        gj.return_value = _listing_json()
        posts, after = rs.fetch_subreddit_listing("csMajors", sort="hot", limit=5)
    assert len(posts) == 1
    assert posts[0].id == "abc123"
    assert posts[0].title == "Test post"
    assert after == "t3_next"


def test_fetch_post_and_comments():
    with patch("reddit_scrape._get_json") as gj:
        gj.return_value = _comments_json()
        post, comments = rs.fetch_post_and_comments("csMajors", "abc123")
    assert post.title == "Test post"
    assert len(comments) == 2
    assert comments[0].body == "top comment"
    assert comments[0].depth == 0
    assert comments[1].body == "reply"
    assert comments[1].depth == 1


def test_fetch_post_and_comments_max_depth():
    with patch("reddit_scrape._get_json") as gj:
        gj.return_value = _comments_json()
        _, comments = rs.fetch_post_and_comments(
            "csMajors", "abc123", max_comment_depth=0
        )
    assert len(comments) == 1


def test_reddit_api_error():
    with patch("reddit_scrape._get_json") as gj:
        gj.side_effect = rs.RedditAPIError("fail")
        with pytest.raises(rs.RedditAPIError):
            rs.fetch_subreddit_listing("x")


def test_iter_posts_since_yields_then_stops():
    t_now = 1_700_000_000.0
    since = t_now - 86_400.0

    p_keep = rs.RedditPost(
        id="a",
        subreddit="x",
        title="n",
        selftext="",
        author=None,
        permalink="/",
        url="",
        score=1,
        num_comments=0,
        created_utc=t_now,
    )
    p_old = rs.RedditPost(
        id="b",
        subreddit="x",
        title="o",
        selftext="",
        author=None,
        permalink="/",
        url="",
        score=0,
        num_comments=0,
        created_utc=since - 100.0,
    )

    calls = {"n": 0}

    def fake_listing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return [p_keep], "after1"
        return [p_old], None

    with patch("reddit_scrape.fetch_subreddit_listing", side_effect=fake_listing):
        with patch("reddit_scrape.polite_delay"):
            out = list(
                rs.iter_posts_since("csMajors", since, delay_sec=0.0, max_pages=10)
            )
    assert len(out) == 1
    assert out[0].id == "a"


def test_iter_posts_since_respects_max_pages():
    t_now = 1_700_000_000.0
    since = t_now - 86_400.0
    p = rs.RedditPost(
        id="a",
        subreddit="x",
        title="n",
        selftext="",
        author=None,
        permalink="/",
        url="",
        score=1,
        num_comments=0,
        created_utc=t_now,
    )

    with patch("reddit_scrape.fetch_subreddit_listing", return_value=([p], "more")):
        with patch("reddit_scrape.polite_delay"):
            out = list(
                rs.iter_posts_since(
                    "csMajors", since, delay_sec=0.0, max_pages=1
                )
            )
    assert len(out) == 1
