import json

from agentic_rag.corpus import manifest
from agentic_rag.ingest import stream
from agentic_rag.ingest.model import ParsedDocument


def listed(name, count):
    return [
        manifest.Document(f"{name}{i}", "ntrs-mix", f"T{i}", ["u"], f"raw/{name}{i}.txt")
        for i in range(count)
    ]


def fake_fetch(client, doc, data):
    path = data / doc.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"The pump of {doc.doc_id} ran for 12 hours at 40 kPa.\n" * 5)
    doc.status = "ok"


def test_a_stopped_download_goes_on_and_keeps_no_files(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "fetch", fake_fetch)
    monkeypatch.setattr(stream, "SAVE_EVERY", 2)
    manifest.write(tmp_path / "manifests" / "more.jsonl", listed("d", 6))
    first = stream.Stream(tmp_path, "more", tmp_path / "copy").run(None, want=3, seconds=60)
    assert first["ok"] == 3
    second = stream.Stream(tmp_path, "more", tmp_path / "copy").run(None, want=5, seconds=60)
    assert (second["ok"], second["pending"]) == (5, 1)
    ids = [d.doc_id for d in stream.load_parsed(tmp_path / "ingest" / "parsed" / "more")]
    assert sorted(ids) == ["d0", "d1", "d2", "d3", "d4"]
    assert not list((tmp_path / "raw").iterdir())
    copied = {p.name for p in (tmp_path / "copy").iterdir()}
    assert "more.jsonl" in copied and len(copied) > 1


def test_the_larger_slice_starts_with_the_smaller_one(tmp_path):
    known, base = tmp_path / "known", tmp_path / "ingest" / "small"
    old = listed("a", 2)
    for d in old:
        d.status = "ok"
    manifest.write(known / "ntrs-mix.jsonl", old)
    base.mkdir(parents=True)
    parsed = [ParsedDocument(d.doc_id, 1, 1).to_dict() for d in old]
    (base / "parsed.jsonl").write_text("".join(json.dumps(p) + "\n" for p in parsed))
    manifest.write(tmp_path / "manifests" / "more.jsonl", [])
    stream.build_slice(tmp_path, "more", base, known, tmp_path / "ingest" / "big")
    rows = (tmp_path / "ingest" / "big" / "documents.jsonl").read_text().splitlines()
    assert [json.loads(r)["doc_id"] for r in rows] == ["a0", "a1"]
