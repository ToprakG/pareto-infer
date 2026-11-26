import json
from xml.etree.ElementTree import Element, SubElement, tostring

from pareto_infer.research.sources import fetch_arxiv, fetch_github, queries_for


class _Response:
    def __init__(self, payload: bytes):
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_queries_follow_the_binding_constraint():
    found = queries_for("LlamaForCausalLM", "vllm", "itl_p99", "kernels")
    assert found[0].startswith("vllm")
    assert any("itl_p99" in query for query in found)
    assert any("Triton" in query for query in found)


def test_arxiv_parser_reads_atom():
    ns = "http://www.w3.org/2005/Atom"
    feed = Element(f"{{{ns}}}feed")
    entry = SubElement(feed, f"{{{ns}}}entry")
    SubElement(entry, f"{{{ns}}}title").text = "Chunked prefill"
    SubElement(entry, f"{{{ns}}}id").text = "http://arxiv.org/abs/1"
    SubElement(entry, f"{{{ns}}}published").text = "2024-01-02T00:00:00Z"
    SubElement(entry, f"{{{ns}}}summary").text = "A paper."

    def opener(url, timeout):
        return _Response(tostring(feed))

    papers = fetch_arxiv("vllm", opener)
    assert papers[0].title == "Chunked prefill"
    assert papers[0].published == "2024-01-02"


def test_github_parser_reads_search():
    body = json.dumps(
        {"items": [{"full_name": "vllm-project/vllm", "html_url": "https://github.com/vllm-project/vllm", "updated_at": "2024-05-01T00:00:00Z", "stargazers_count": 10, "description": "serving"}]}
    ).encode()

    def opener(request, timeout):
        return _Response(body)

    repos = fetch_github("vllm", opener)
    assert repos[0].name == "vllm-project/vllm"
    assert repos[0].stars == 10
