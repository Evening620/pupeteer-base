"""The server itself only contacts fixed API endpoints, never agent-supplied hosts."""

import json
import os
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from xml.etree import ElementTree


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(req):
    with build_opener(NoRedirect).open(req, timeout=20) as response:
        return response.read(2_000_000)


_last_arxiv = 0.0


def arxiv(query):
    global _last_arxiv
    time.sleep(max(0, 3.1 - (time.monotonic() - _last_arxiv)))
    _last_arxiv = time.monotonic()
    params = urlencode(
        {"search_query": "all:" + query, "sortBy": "relevance", "max_results": 5}
    )
    root = ElementTree.fromstring(
        fetch(Request("https://export.arxiv.org/api/query?" + params))
    )
    entries = []
    for entry in root.findall("{*}entry"):
        entries.append(
            {
                "title": entry.findtext("{*}title"),
                "authors": ", ".join(
                    n.text or "" for n in entry.findall("{*}author/{*}name")
                ),
                "summary": entry.findtext("{*}summary"),
                "pdf_url": next(
                    (
                        link.get("href")
                        for link in entry.findall("{*}link")
                        if link.get("type") == "application/pdf"
                    ),
                    "",
                ),
            }
        )
    return entries


def web_tool(role, arg, usage):
    if not isinstance(arg, str) or not arg.strip():
        return False, "Empty query"
    try:
        if role == "search_arxiv":
            usage.update(arxiv_requests=1)
            results = arxiv(arg)
        else:
            if role == "search_bing":
                endpoint = "search"
                payload = {
                    "query": arg,
                    "search_depth": "basic",
                    "max_results": 5,
                    "include_answer": False,
                    "auto_parameters": False,
                }
            elif role == "access_website":
                parsed = urlsplit(arg)
                if (
                    parsed.scheme not in ("https", "http")
                    or not parsed.hostname
                    or parsed.username
                ):
                    return False, "Invalid webpage"
                endpoint = "extract"
                payload = {"urls": [arg], "extract_depth": "basic"}
            else:
                raise ValueError(role)
            req = Request(
                "https://api.tavily.com/" + endpoint,
                json.dumps(payload).encode(),
                {
                    "Authorization": "Bearer " + os.environ["TAVILY_API_KEY"],
                    "Content-Type": "application/json",
                },
            )
            usage.update(["tavily_" + endpoint])
            results = json.loads(fetch(req))["results"]
        if not results:
            return False, "No results"
        return True, str(results)[:5000]
    except HTTPError as exc:
        if role != "search_arxiv" and exc.code in (401, 402, 403, 429, 432, 433):
            raise RuntimeError(
                f"Tavily HTTP {exc.code}. Check API key, limits and credits before resuming."
            ) from None
        return False, f"HTTP {exc.code}"
    except (OSError, ValueError, ElementTree.ParseError, KeyError) as exc:
        return False, type(exc).__name__
