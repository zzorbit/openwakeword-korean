"""One complete review queue, automatic keep after listening, server-side saving."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import json

from .common import digest, identity, now, read_json, read_rows, resolved, write_json, snapshot_json
from .project import load_project
from .web_page import render_page_config


PLAY_STARTED_POLICY = "play_started_default_keep_v1"
TRUNCATED_ENDING_REASON = "truncated_ending"
STANDARD_CALL_RETRY_POLICY = "standard_call_retry_v1"


def validate_review_annotations(answer, *, allow_rejection_reason=False, ending_check_required=False,
                                allow_unconfirmed_keep=False):
    if "rejection_reason" in answer and (not allow_rejection_reason or answer.get("decision") != "discard"
            or answer["rejection_reason"] != TRUNCATED_ENDING_REASON):
        raise ValueError("끝 음절 잘림은 호출어 검수에서 부적합 사유로만 저장할 수 있습니다.")
    needs_confirmation = ending_check_required and answer.get("decision") == "keep"
    if (needs_confirmation and (not allow_unconfirmed_keep or "ending_confirmed" in answer)
            and (answer.get("ending_confirmed") is not True or answer.get("listened") is not True)):
        raise ValueError("대체 음원을 끝까지 듣고 끝 음절을 확인해야 적합으로 저장할 수 있습니다.")
    if not needs_confirmation and "ending_confirmed" in answer:
        raise ValueError("끝 음절 확인은 확인 대상인 적합 음원에만 저장할 수 있습니다.")


def validate_started_decision(answer, *, ending_check_required=False, allow_unconfirmed_keep=False):
    """Keep actual playback start separate from completed listening."""
    if (not isinstance(answer, dict) or answer.get("decision") not in ("keep", "discard")
            or type(answer.get("playback_started")) is not bool
            or type(answer.get("playback_completed")) is not bool
            or type(answer.get("listened")) is not bool
            or answer["playback_completed"] and not answer["playback_started"]
            or answer["listened"] != answer["playback_completed"]
            or answer["decision"] == "keep" and not answer["playback_started"]):
        raise ValueError("실제 재생한 음원만 정상으로 기록할 수 있습니다. 재생 완료 여부는 별도로 보존합니다.")
    validate_review_annotations(answer, allow_rejection_reason=True, ending_check_required=ending_check_required,
                                allow_unconfirmed_keep=allow_unconfirmed_keep)
    if "rejection_reason" in answer and not answer["playback_started"]:
        raise ValueError("실제로 재생한 음원에만 끝 음절 잘림 사유를 기록할 수 있습니다.")


def apply_review(project, queue, decisions, kind, *, playback_policy=None, standard_call_retry=False):
    from .pilot import PREPOST_PILOT_POLICY

    root, config = load_project(project)
    queue = Path(queue).resolve()
    rows = read_rows(queue)
    by_id = {r["sample_id"]: r for r in rows}
    if not rows or len(by_id) != len(rows) or kind not in ("references", "pilot", "positive", "content"):
        raise ValueError("A nonempty unique review queue and supported review kind are required")
    prepost = any(row.get("pronunciation_policy") == PREPOST_PILOT_POLICY for row in rows)
    started_policy = playback_policy == PLAY_STARTED_POLICY and kind == "pilot" and prepost
    if playback_policy is not None and not started_policy:
        raise ValueError("재생 시작 자동 저장은 호출어 사전 검수에서만 사용할 수 있습니다.")
    if kind == "positive" and not prepost:
        raise ValueError("Final pronunciation review requires a staged call queue")
    if prepost:
        if kind not in ("pilot", "positive") or any(
                row.get("pronunciation_policy") != PREPOST_PILOT_POLICY
                or ("preflight_round" in row) != (kind == "pilot")
                or row.get("text") != config["wakeword"] or row.get("generation_method") != "clone"
                or row.get("tts_settings_id") != identity(config["tts"])
                or row.get("qc", {}).get("passed") is not True for row in rows):
            raise ValueError("Pronunciation review does not match this project's staged generation")
    if set(decisions) != set(by_id):
        raise ValueError("Every queued item must be listened to or explicitly rejected/review-held")
    for key, value in decisions.items():
        if not isinstance(value, dict) or value.get("decision") not in ("keep", "discard", "review"):
            raise ValueError("Invalid disposition")
        ending_check_required = prepost and by_id[key].get("ending_check_required") is True
        if started_policy:
            validate_started_decision(value, ending_check_required=ending_check_required)
        else:
            validate_review_annotations(value, allow_rejection_reason=prepost,
                                        ending_check_required=ending_check_required)
            if prepost and (value.get("listened") is not True or value["decision"] == "review"):
                raise ValueError("사전·본검수 음원을 끝까지 듣고 정상 또는 제외를 선택하세요.")
        if not started_policy and value["decision"] == "keep" and not value.get("listened"):
            raise ValueError("Unheard audio cannot be silently marked listened/kept")
        if digest(resolved(root, by_id[key]["path"])) != by_id[key]["sha256"]:
            raise ValueError("Review audio changed")
    if prepost and standard_call_retry:
        # Accept an answer from an older open UI, but new reviews have one retry path.
        decisions = {sample: {key: value for key, value in answer.items() if key != "rejection_reason"}
                     for sample, answer in decisions.items()}
    report = {"kind": kind + "_listening_review", "queue_sha256": digest(queue), "wakeword": config["wakeword"],
        "queued_audio_sha256": {r["sample_id"]: r["sha256"] for r in rows},
        "decisions": decisions, "saved_at": now(), "source_scope": "Human dispositions entered through the local review screen"}
    if prepost and standard_call_retry:
        report["retry_policy"] = STANDARD_CALL_RETRY_POLICY
    if started_policy:
        report.update(autosave_policy=PLAY_STARTED_POLICY,
                      playback_started_count=sum(answer["playback_started"] for answer in decisions.values()),
                      playback_completed_count=sum(answer["playback_completed"] for answer in decisions.values()))
    if prepost:
        binding = snapshot_json(root, report, kind + "_review")
        write_json(root / "review" / (kind + "_results.json"), report)
        kept = sum(answer["decision"] == "keep" for answer in decisions.values())
        approved = kept == len(rows)
        return {"state": "saved" if approved else "pilot_exceptions_need_policy_fix",
                "kept": kept, "total": len(rows), "policy_approved": approved, "report": binding}
    write_json(root / "review" / (kind + "_results.json"), report)
    archive = root / "review" / "evidence" / (kind + "_" + digest(root / "review" / (kind + "_results.json")) + ".json")
    write_json(archive, report)
    kept = [r for r in rows if decisions[r["sample_id"]]["decision"] == "keep"]
    approval = read_json(root / "approval.json")
    if kind == "references":
        reviewed_families = {r["voice_family_id"] for r in rows}
        kept_families = {r["voice_family_id"] for r in kept}
        approval["accepted_reference_families"] = sorted(
            (set(approval.get("accepted_reference_families", [])) - reviewed_families) | kept_families)
        approval["reference_review_sha256"] = digest(root / "review" / (kind + "_results.json"))
        approval.setdefault("reference_review_evidence", []).append({"path": str(archive.relative_to(root)), "sha256": digest(archive)})
        write_json(root / "approval.json", approval)
    elif kind == "pilot":
        if any(r.get("tts_settings_id") != identity(config["tts"]) for r in rows) or len({r.get("generation_method") for r in rows}) != 1 or rows[0].get("generation_method") not in ("clone", "design"):
            raise ValueError("Pilot method/settings do not match this project's generation policy")
        if not kept or any(decisions[r["sample_id"]]["decision"] == "review" for r in rows):
            approval.update(state="review_incomplete_or_policy_rejected", generation_policy_approved=False)
            write_json(root / "approval.json", approval)
            return {"state": "review_incomplete_or_policy_rejected", "kept": len(kept)}
        # A rejected pilot must not silently approve its unmodified generation method.
        if len(kept) != len(rows):
            approval.update(state="pilot_exceptions_need_policy_fix", generation_policy_approved=False)
            write_json(root / "approval.json", approval)
            return {"state": "pilot_exceptions_need_policy_fix", "kept": len(kept), "total": len(rows)}
        approval.update(state="accepted", generation_policy_approved=True, human_reference_used=False,
            wakeword=config["wakeword"], tts_settings_id=identity(config["tts"]), generation_method=rows[0]["generation_method"],
            pilot_review_sha256=digest(root / "review" / (kind + "_results.json")),
            accepted_pilot_items=len(kept), approval_scope="generation policy and representative pronunciation; not every production clip was listened to")
        write_json(root / "approval.json", approval)
    elif kind == "content":
        if any(decisions[r["sample_id"]]["decision"] == "review" for r in rows):
            return {"state": "content_exceptions_pending", "kept": len(kept)}
        hashes = []
        for row in kept:
            if row.get("provenance") == "qwen_tts":
                from .data import validate_hard_negative
                validate_hard_negative(row, config)
                if row.get("split") != "train":
                    raise ValueError("Synthetic Hard Negative review requires train split")
            elif row.get("provenance") != "public_dataset" or not row.get("source_url") or not row.get("license"):
                raise ValueError("Content review requires public provenance or a synthetic-only Hard Negative phrase")
            binding = row.get("reviewed_source", {"path": row["path"], "sha256": row["sha256"]})
            if digest(resolved(root, binding["path"])) != binding["sha256"]:
                raise ValueError("Content preview's underlying source changed")
            hashes.append(binding["sha256"])
        record = {"state": "accepted", "content_review": "accepted", "accepted_source_sha256": sorted(set(hashes)), "evidence": str(archive.relative_to(root)), "evidence_sha256": digest(archive), "scope": "Source admission based on supplied listening previews and declared metadata; not a full STT sweep"}
        binding = snapshot_json(root, record, "content_admission")
        write_json(root / "review" / "content_admission.json", record)
        return {"state": "saved", "kept": len(kept), "total": len(rows), "admission": binding,
                "note": "Use the immutable admission binding in material manifests; the summary can change after another review."}
    else:
        raise ValueError("Stable review purposes are references, pilot or content")
    return {"state": "saved", "kept": len(kept), "total": len(rows), "policy_approved": approval.get("generation_policy_approved")}


def apply_pool_review(project, queue, source_manifest, decisions, policy_approved):
    """Save actual preview answers and a separate explicit frozen-pool policy."""
    if policy_approved is not True:
        raise ValueError("자료 묶음 사용 동의에 체크한 뒤 저장하세요.")
    root, config = load_project(project)
    queue, source_manifest = Path(queue).resolve(), Path(source_manifest).resolve()
    rows = read_rows(queue)
    if not rows or len({r["sample_id"] for r in rows}) != len(rows) or set(decisions) != {r["sample_id"] for r in rows}:
        raise ValueError("Every representative needs an explicit disposition")
    for row in rows:
        answer = decisions[row["sample_id"]]
        if answer.get("decision") not in ("keep", "discard", "review"):
            raise ValueError("Invalid disposition")
        if answer["decision"] == "keep" and answer.get("listened") is not True:
            raise ValueError("Unheard preview cannot be approved")
        if digest(resolved(root, row["path"])) != row["sha256"]:
            raise ValueError("Review audio changed")
    record = {"kind": "content_listening_review", "wakeword": config["wakeword"],
        "queue_sha256": digest(queue), "representative_queue_sha256": digest(queue),
        "source_manifest_sha256": digest(source_manifest), "whole_pool_policy_approved": True,
        "queued_audio_sha256": {r["sample_id"]: r["sha256"] for r in rows},
        "decisions": decisions, "saved_at": now(),
        "source_scope": "Human dispositions entered through the local review screen"}
    evidence = root / "review" / "evidence" / ("pool_answers_" + identity(record) + ".json")
    write_json(evidence, record)
    write_json(root / "review" / "pool_results.json", record)
    if any(a["decision"] != "keep" for a in decisions.values()):
        return {"state": "content_exceptions_pending", "kept": sum(a["decision"] == "keep" for a in decisions.values()),
                "total": len(rows), "note": "문제 항목을 확인한 뒤 자료 묶음을 수정합니다. 아직 학습 승인하지 않았습니다."}
    from .pool_review import approve_pool
    result = approve_pool(project, source_manifest={"path": str(source_manifest), "sha256": record["source_manifest_sha256"]},
        representative_queue={"path": str(queue), "sha256": record["queue_sha256"]},
        answers={"path": str(evidence), "sha256": digest(evidence)},
        output="review/evidence/pool_admission_" + identity(record) + ".json")
    write_json(root / "review" / "pool_save_receipt.json", result)
    return result


def serve_review(project, queue, kind="pilot", port=8790, pool_manifest=None):
    root, config = load_project(project)
    queue = Path(queue).resolve()
    rows = read_rows(queue)
    if not rows:
        raise ValueError("Empty review queue")
    snapshot = digest(queue)
    if pool_manifest is not None and kind != "content":
        raise ValueError("Whole-pool policy is only for content review")
    pool_manifest = Path(pool_manifest).resolve() if pool_manifest is not None else None
    pool_snapshot = digest(pool_manifest) if pool_manifest is not None else None
    purpose = "합성 참조 음색이 자연스러운 한국어이며 서로 충분히 다른지 확인합니다." if kind == "references" else f"대량 생성 전에 '{config['wakeword']}' 단독 호출이 명확하고 불필요한 말이 없는지 확인합니다."
    if kind == "content":
        purpose = f"비호출·증강 자료의 내용 범주와 사용 적합성을 확인합니다. '{config['wakeword']}' 호출이 들리거나 자료가 깨졌으면 폐기합니다."
    payload = {"purpose": purpose, "wakeword": config["wakeword"], "queue_sha256": snapshot,
        "items": [{"id": r["sample_id"], "text": r.get("text", r.get("category", "비호출 자료")),
                   "instruction": r.get("review_instruction"), "group": r.get("review_group"), "audio": f"/audio/{i}"} for i, r in enumerate(rows)]}
    if pool_manifest is not None:
        sources = read_rows(pool_manifest)
        payload.update(purpose="새 유사어·소음·울림 자료의 대표 음원을 확인합니다. 이미 생성한 호출어를 다시 검수하는 작업이 아닙니다.",
            policy_review=True, source_count=len(sources),
            policy_text=f"대표 {len(rows)}개 청취와 출처·기술 검사에 근거해 전체 {len(sources):,}개 자료 묶음을 학습에 사용하는 데 동의합니다. 나머지를 모두 들었다는 뜻은 아닙니다.")
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                from importlib.resources import files
                template = (files("korean_openwakeword") / "resources" / "review.html").read_text(encoding="utf-8")
                body = render_page_config(template).encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(body)
            elif path == "/queue":
                self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.end_headers(); self.wfile.write(json.dumps(payload, ensure_ascii=False).encode())
            elif path.startswith("/audio/"):
                try:
                    index = int(path.split("/")[-1])
                    if not 0 <= index < len(rows):
                        raise ValueError("Bad index")
                    source = resolved(root, rows[index]["path"])
                    if digest(source) != rows[index]["sha256"]:
                        raise ValueError("Changed audio")
                    self.send_response(200); self.send_header("Content-Type", "audio/wav"); self.send_header("Content-Length", str(source.stat().st_size)); self.end_headers()
                    with source.open("rb") as f:
                        __import__("shutil").copyfileobj(f, self.wfile)
                except (ValueError, IndexError):
                    self.send_error(404)
            else:
                self.send_error(404)
        def do_POST(self):
            try:
                if self.headers.get("Origin") not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                    raise ValueError("Review saving requires the local review page's Origin")
                if urlparse(self.path).path != "/save" or digest(queue) != snapshot or (pool_manifest is not None and digest(pool_manifest) != pool_snapshot):
                    raise ValueError("Queue changed or unsupported route")
                if int(self.headers.get("Content-Length", "0")) > 1000000:
                    raise ValueError("Review response too large")
                submitted = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = (apply_pool_review(project, queue, pool_manifest, submitted["decisions"], submitted.get("policy_approved"))
                          if pool_manifest is not None else apply_review(project, queue, submitted, kind))
                self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.end_headers(); self.wfile.write(json.dumps(result, ensure_ascii=False).encode())
            except (ValueError, KeyError) as e:
                self.send_response(400); self.end_headers(); self.wfile.write(str(e).encode())
    print(f"Review: http://127.0.0.1:{port}/ · {len(rows)} items · saves directly to {root / 'review'}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
