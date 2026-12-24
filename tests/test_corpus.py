from collections import Counter

import httpx

from agentic_rag.corpus import download, inspect, manifest, ntrs, standards
from agentic_rag.corpus.http import PoliteClient, wait_from_headers


def client_for(handler, sleeps=None):
    log = sleeps if sleeps is not None else []
    return PoliteClient(
        httpx.Client(transport=httpx.MockTransport(handler)),
        min_gap=0,
        sleep=log.append,
        clock=lambda: 1000.0,
    )


def record(**over):
    base = {
        "id": 1,
        "title": "T",
        "stiType": "TECHNICAL_MEMORANDUM",
        "distribution": "PUBLIC",
        "disseminated": "DOCUMENT_AND_METADATA",
        "copyright": {"determinationType": "PUBLIC_USE_PERMITTED"},
        "exportControl": {"isExportControl": "NO"},
        "_year": 2010,
    }
    return base | over


def test_waits_for_reset_only_when_nearly_out():
    headers = httpx.Headers({"x-ratelimit-remaining": "2", "x-ratelimit-reset": "1060"})
    assert wait_from_headers(headers, now=1000) == 61
    headers["x-ratelimit-remaining"] = "300"
    assert wait_from_headers(headers, now=1000) == 0
    assert wait_from_headers(httpx.Headers(), now=1000) == 0


def test_limit_seen_on_redirect_hop_pauses_next_request():
    def handler(request):
        if request.url.path == "/a":
            limits = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1010"}
            return httpx.Response(302, headers={"location": "https://cdn.test/f", **limits})
        return httpx.Response(200, text="ok")

    sleeps = []
    client = client_for(handler, sleeps)
    assert client.get("https://x.test/a").text == "ok"
    client.get("https://x.test/b")
    assert sleeps == [11.0]


def test_retries_then_gives_up():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    assert client_for(handler).get("https://x.test").status_code == 503
    assert len(calls) == 4


def test_usable_rejects_restricted_records():
    assert ntrs.is_usable(record())
    assert not ntrs.is_usable(record(copyright={"determinationType": "NO_PERMISSION"}))
    third = {"determinationType": "PUBLIC_USE_PERMITTED", "containsThirdPartyMaterial": True}
    assert not ntrs.is_usable(record(copyright=third))
    assert not ntrs.is_usable(record(exportControl={"itar": "YES"}))
    assert not ntrs.is_usable(record(disseminated="METADATA_ONLY"))


def test_sample_is_balanced_and_repeatable():
    rows = [record(id=i, _year=2000) for i in range(90)]
    rows += [record(id=100 + i, _year=2020) for i in range(10)]
    first = ntrs.stratified_sample(rows, 20, seed=1)
    assert first == ntrs.stratified_sample(rows, 20, seed=1)
    assert sum(r["_year"] == 2020 for r in first) == 10


def test_download_falls_back_to_real_file_name(tmp_path):
    def handler(request):
        if request.url.path.endswith("/downloads"):
            links = {"pdf": "/api/citations/1/downloads/Real.pdf"}
            return httpx.Response(200, json=[{"draft": False, "links": links}])
        if request.url.path.endswith("Real.pdf"):
            return httpx.Response(200, content=b"%PDF-1.4 x")
        return httpx.Response(404)

    path = tmp_path / "m.jsonl"
    manifest.write(path, [ntrs.to_document(record(), "ntrs-modern")])
    assert download.run(client_for(handler), path, tmp_path)["ok"] == 1
    doc = manifest.read(path)[0]
    assert doc.urls[0].endswith("Real.pdf") and doc.sha256


def test_html_error_page_is_not_saved_as_pdf(tmp_path):
    doc = ntrs.to_document(record(), "standards")
    download.fetch(client_for(lambda r: httpx.Response(200, text="<html>")), doc, tmp_path)
    assert (doc.status, doc.error) == ("failed", "not a PDF")


def test_standard_page_separates_history():
    html = """<main>
    <div class="field field--name-field-pub-upload-public-std"><a href="/f/now.pdf">n</a></div>
    <div class="field field--name-field-public-doc-history-for-std"><a href="/f/old.pdf">o</a></div>
    </main>"""
    assert [f["superseded"] for f in standards.parse_files(html)] == [False, True]


def test_unknown_share_flags_garbled_words():
    good = {"words": Counter({"pressure": 3, "vessel": 1})}
    vocab = inspect.vocabulary([good, good, good])
    assert inspect.unknown_share(good["words"], vocab) == 0
    assert inspect.unknown_share(Counter({"prcssurc": 1, "vessel": 1}), vocab) == 0.5
    assert inspect.unknown_share(Counter(), vocab) is None


def test_uses_publication_date_not_distribution_date():
    row = record(
        distributionDate="2019-05-22T00:00:00",
        publications=[{"publicationDate": "1965-01-01T00:00:00"}],
    )
    assert ntrs.to_document(row, "ntrs-modern").date == "1965-01-01"
    assert ntrs.to_document(record(), "ntrs-modern").date == ""


def test_rebuilding_manifest_keeps_downloads():
    old, new = (ntrs.to_document(record(), "ntrs-modern") for _ in range(2))
    old.status, old.sha256 = "ok", "abc"
    kept = manifest.keep_progress([new], [old])[0]
    assert (kept.status, kept.sha256) == ("ok", "abc")
