"""Papers and implementations for the current bottleneck. Offline failure is reported, not invented."""

from __future__ import annotations

import json
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass
class Paper:
    title: str
    url: str
    published: str
    summary: str


@dataclass
class Repo:
    name: str
    url: str
    updated: str
    stars: int
    description: str


def queries_for(model_arch: str, engine: str, binding: str, stage: str) -> list[str]:
    arch = model_arch or "transformer LLM"
    eng = engine or "LLM serving"
    items = [f"{eng} {arch} inference serving"]
    if binding:
        items.append(f"{eng} {binding} latency throughput")
    if stage == "kernels":
        items.append(f"{eng} Triton attention kernel")
    else:
        items.append(f"{eng} chunked prefill CUDA graph")
    # Keep order, drop duplicates.
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen[:3]


def fetch_arxiv(query: str, opener, limit: int = 4) -> list[Paper]:
    params = urllib.parse.urlencode(
        {"search_query": f"all:{query}", "start": 0, "max_results": limit, "sortBy": "submittedDate", "sortOrder": "descending"}
    )
    url = f"http://export.arxiv.org/api/query?{params}"
    with opener(url, timeout=20) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM}entry"):
        title = _text(entry, "title")
        summary = " ".join(_text(entry, "summary").split())
        papers.append(
            Paper(
                title=title,
                url=_text(entry, "id"),
                published=_text(entry, "published")[:10],
                summary=summary[:400],
            )
        )
    return papers


def fetch_github(query: str, opener, limit: int = 4) -> list[Repo]:
    params = urllib.parse.urlencode({"q": query, "sort": "updated", "per_page": limit})
    url = f"https://api.github.com/search/repositories?{params}"
    request_url = url
    # opener may be urlopen(url) or a custom callable. urllib.request.urlopen accepts a Request.
    from urllib.request import Request

    request = Request(request_url, headers={"User-Agent": "pareto-infer", "Accept": "application/vnd.github+json"})
    with opener(request, timeout=20) as response:
        payload = json.loads(response.read().decode())
    repos: list[Repo] = []
    for item in payload.get("items") or []:
        repos.append(
            Repo(
                name=item.get("full_name") or "",
                url=item.get("html_url") or "",
                updated=(item.get("updated_at") or "")[:10],
                stars=int(item.get("stargazers_count") or 0),
                description=(item.get("description") or "")[:240],
            )
        )
    return repos


def write_brief(
    dest: Path,
    *,
    query_list: list[str],
    papers: list[Paper],
    repos: list[Repo],
    errors: list[str],
) -> str:
    lines = [
        "# Research brief",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Queries:",
    ]
    lines.extend(f"- {query}" for query in query_list)
    lines.append("")
    lines.append("## Papers")
    if papers:
        for paper in papers:
            lines.append(f"- {paper.title} ({paper.published}) {paper.url}")
            if paper.summary:
                lines.append(f"  {paper.summary}")
    else:
        lines.append("- No papers were returned.")
    lines.append("")
    lines.append("## Implementations")
    if repos:
        for repo in repos:
            lines.append(f"- {repo.name} ({repo.stars} stars, updated {repo.updated}) {repo.url}")
            if repo.description:
                lines.append(f"  {repo.description}")
    else:
        lines.append("- No repositories were returned.")
    if errors:
        lines.append("")
        lines.append("## Lookup errors")
        lines.extend(f"- {error}" for error in errors)
        lines.append("")
        lines.append("Do not invent papers or repositories to fill a gap. Cite only the entries above.")
    text = "\n".join(lines) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    return text


def _text(entry: ET.Element, tag: str) -> str:
    node = entry.find(f"{ATOM}{tag}")
    return (node.text or "").strip() if node is not None else ""


def build_brief(dest: Path, query_list: list[str], opener=None) -> str:
    from urllib.request import urlopen

    fetch = opener or urlopen
    papers: list[Paper] = []
    repos: list[Repo] = []
    errors: list[str] = []
    for query in query_list:
        try:
            papers.extend(fetch_arxiv(query, fetch, limit=3))
        except Exception as exc:
            errors.append(f"arXiv query {query!r} failed: {exc}")
        try:
            repos.extend(fetch_github(query, fetch, limit=3))
        except Exception as exc:
            errors.append(f"GitHub query {query!r} failed: {exc}")
    # Dedupe by url.
    papers = _unique(papers, lambda paper: paper.url)
    repos = _unique(repos, lambda repo: repo.url)
    return write_brief(dest, query_list=query_list, papers=papers[:6], repos=repos[:6], errors=errors)


def _unique(items, key):
    seen = set()
    kept = []
    for item in items:
        marker = key(item)
        if marker in seen:
            continue
        seen.add(marker)
        kept.append(item)
    return kept
