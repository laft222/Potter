"""Writer-disjoint experiment for OCR, cut search, and provisional teacher quality."""

import json
from collections import Counter, defaultdict
from time import perf_counter

from ..data import Reference, atomic_bytes, digest, read_json, write_json
from ..phase24.ocr import lines, normalize, segment
from ..phase31.corpus import Page
from ..stroke_evaluate import export_csv
from .decode import align_known, decode
from .evidence import prepare_evidence
from .language import language_scores
from .measure import (
    UNKNOWN,
    associate,
    cutoff_trials,
    diagnostic,
    iter_scored,
    row_metrics,
    summarize,
)
from .source import run_ocr_pair
from .teacher import compare_teacher
from .visuals import save_gallery


def use_ocr(page, raw):
    vertical, found = lines(raw, page.working.size)
    result = []
    for line in found:
        boxes = segment(page.clean, line["box"], line["text"], vertical)
        result.append(
            [
                {
                    "char": c,
                    "base": c,
                    "box": boxes[i]["box"] if len(boxes) == len(line["text"]) else None,
                    "quality": 0.0,
                    "cut": None,
                    "baseline": True,
                    "alternatives": [],
                }
                for i, c in enumerate(line["text"])
            ]
        )
    return found, result


def decode_page(sheet, context, language, weight, method):
    start = perf_counter()
    result = []
    for i, line in enumerate(sheet["lines"]):
        lang = context[i][language] if language else [{} for _ in line["text"]]
        result.append(
            decode(
                line,
                lang,
                use_context=method in "CE",
                use_geometry=method in "DE",
                weight=weight,
            )
        )
    return result, perf_counter() - start


def score_reranking(study, pages, evidence, context, fold, mode, language, weight):
    rows = []
    for key in study.folds[fold]:
        page = pages[key]
        truth = page.analysis["lines"]
        prediction, _ = decode_page(evidence[key], context[key], language, weight, mode)
        matches = associate(truth, evidence[key]["lines"])
        rows.extend(iter_scored(page, truth, prediction, matches))
    outcomes = Counter(diagnostic(row["expected"], row["token"]) for row in rows)
    return {
        "errors": sum(row["kind"] != "match" for row in rows),
        "harm": outcomes["harmed"],
        "fixed": outcomes["fixed"],
        "still_wrong": outcomes["still_wrong"],
        "n": sum(row["expected"] is not None for row in rows),
    }


def select_context(study, pages, evidence, context):
    languages = ("ngram", "bert") if study.spec["bert"] else ("ngram",)
    options = [(None, 0.0)] + [
        (language, weight)
        for language in languages
        for weight in study.spec["context_weights"]
    ]
    results = [
        {
            "language": language or "image_only",
            "weight": weight,
            "method": method,
            **score_reranking(
                study, pages, evidence, context, "validation", method, language, weight
            ),
        }
        for language, weight in options
        for method in "CE"
    ]
    chosen = {
        method: min(
            (
                row
                for row in results
                if row["method"] == method and row["language"] != "image_only"
            ),
            key=lambda row: (
                row["errors"],
                row["harm"],
                row["weight"],
                row["language"],
            ),
        )
        for method in "CE"
    }
    return chosen, results


def compare_context_on_test(study, pages, evidence, context, trials):
    result = []
    for method in "CE":
        for language in sorted({row["language"] for row in trials}):
            pick = min(
                (
                    row
                    for row in trials
                    if row["method"] == method and row["language"] == language
                ),
                key=lambda row: (row["errors"], row["harm"], row["weight"]),
            )
            scores = score_reranking(
                study,
                pages,
                evidence,
                context,
                "test",
                method,
                None if language == "image_only" else language,
                pick["weight"],
            )
            result.append(
                {
                    "method": method,
                    "language": language,
                    "validation_weight": pick["weight"],
                    "test_errors": scores["errors"],
                    "test_fixed": scores["fixed"],
                    "test_harmed": scores["harm"],
                    "test_still_wrong": scores["still_wrong"],
                    "test_count": scores["n"],
                }
            )
    return result


def teacher_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["fold"], row["roi_origin"], row["method"]].append(row)
    result = []
    for (fold, origin, method), items in sorted(groups.items()):
        result.append(
            {
                "fold": fold,
                "roi_origin": origin,
                "method": method,
                "n": len(items),
                "label_agrees": sum(r["label_agrees"] for r in items),
                "reconstructed": sum(r["reconstructed"] for r in items),
                "ink_iou_mean": sum(r["ink_iou"] for r in items) / len(items),
                "ink_missing_mean": sum(r["ink_missing"] for r in items) / len(items),
            }
        )
    return result


def prepare_hypotheses(study, pages, pair, evidence, context, selected):
    compiled = {}
    times = defaultdict(float)
    for key, page in pages.items():
        sheet = evidence[key]
        gold = page.analysis["lines"]
        found = sheet["lines"]
        matches = associate(gold, found)
        chosen = {}
        for method in "BCDE":
            config = selected.get(method, {})
            values, duration = decode_page(
                sheet,
                context[key],
                config.get("language"),
                config.get("weight", 0.0),
                method,
            )
            times[method] += duration
            chosen[method] = values
        if pair["modes"]["A"]["pages"][key] == pair["modes"]["B"]["pages"][key]:
            old, prior_matches = chosen["B"], matches
        else:
            old_lines, old = use_ocr(page, pair["modes"]["A"]["pages"][key])
            prior_matches = associate(gold, old_lines)
        chosen["A"] = old
        compiled[key] = {
            "tokens": chosen,
            "matches": matches,
            "old_matches": prior_matches,
            "found": found,
            "scored": {
                method: list(
                    iter_scored(
                        page, gold, preds, prior_matches if method == "A" else matches
                    )
                )
                for method, preds in chosen.items()
            },
        }
    return compiled, times


def reviewed(study, name, source_hash):
    path = study.out / "reviews" / f"{name}.json"
    if not path.is_file():
        return None
    row = read_json(path)
    return (
        row
        if row.get("source_sha256") == source_hash and row.get("confirmed")
        else None
    )


def public_token(token):
    return (
        token
        if token
        else {
            "box": None,
            "char": None,
            "base": None,
            "quality": 0.0,
            "alternatives": [],
        }
    )


def evaluate(study):
    started = perf_counter()
    pair = run_ocr_pair(study)
    prepare_evidence(study, pair)
    evidence = {
        key: read_json(study.out / "evidence" / f"{key}.json")
        for key in study.audit.known_pages()
    }
    start = perf_counter()
    contexts, language_provenance = language_scores(study, evidence)
    context_seconds = perf_counter() - start
    pages = {key: Page(study.audit, key) for key in evidence}
    selected, trials = select_context(study, pages, evidence, contexts)
    test_context = compare_context_on_test(study, pages, evidence, contexts, trials)
    hypotheses, times = prepare_hypotheses(
        study, pages, pair, evidence, contexts, selected
    )
    cutoffs = {}
    threshold_rows = []
    for mode in UNKNOWN:
        pooled = [
            r
            for key in study.folds["validation"]
            for r in hypotheses[key]["scored"][mode]
        ]
        cutoffs[mode], tests = cutoff_trials(pooled, study.spec["adoption_thresholds"])
        threshold_rows.extend({"method": mode, **r} for r in tests)
    audit = read_json(study.audit.out / "report.json")
    cohort = {row["sample"]: row["category"] for row in audit["cases"]}
    rows, forced, teachers, catalog = [], [], [], []
    teacher_started = perf_counter()
    with Reference(study.audit.reference) as reference:
        for fold, keys in study.folds.items():
            for key in keys:
                page = pages[key]
                hypothesis = hypotheses[key]
                all_cases = {}
                for method, scored in hypothesis["scored"].items():
                    for item in scored:
                        metadata = {
                            k: item[k]
                            for k in (
                                "id",
                                "page",
                                "writer",
                                "expected",
                                "legacy_sample",
                                "proxy_box",
                            )
                        }
                        manual = (
                            reviewed(study, item["id"], page.source["sha256"])
                            if item["expected"] is not None
                            else None
                        )
                        record = row_metrics(
                            item["expected"],
                            item["token"],
                            item["kind"],
                            item["proxy_box"],
                            manual,
                            page.clean,
                            cutoffs[method],
                        )
                        rows.append(
                            {
                                **metadata,
                                **record,
                                "fold": fold,
                                "method": method,
                                "character": item["expected"]
                                or (item["token"] or {})["char"],
                            }
                        )
                        entry = all_cases.setdefault(
                            item["id"],
                            {
                                **metadata,
                                "methods": {},
                                "teacher": {},
                                "source_sha256": page.source["sha256"],
                                "line": item["line"],
                                "fold": fold,
                                "page_size": list(page.working.size),
                            },
                        )
                        entry["methods"][method] = {
                            **public_token(item["token"]),
                            "kind": item["kind"],
                            "correction": record["correction"],
                            "adopted": bool(record["adopted"]),
                            "proxy_iou": record["box_proxy_iou"],
                        }
                for i, gold in enumerate(page.analysis["lines"]):
                    text = normalize(gold["text"])
                    j = hypothesis["matches"].get(i)
                    tokens = hypothesis["tokens"]["E"][j] if j is not None else []
                    for step in align_known(text, tokens):
                        forced.append(
                            {
                                "fold": fold,
                                "page": key,
                                "writer": page.source["writer"],
                                "line": i,
                                **step,
                            }
                        )
                        if step["i"] is None:
                            continue
                        name = f"{key}-{i}-{step['i']}"
                        token = tokens[step["j"]] if step["j"] is not None else None
                        entry = all_cases[name]
                        ftoken = {
                            **public_token(token),
                            "status": step["status"],
                            "expected": step["expected"],
                            "adopted": False,
                        }
                        if step["status"] == "image_candidate":
                            ftoken["char"] = step["expected"]
                        entry["methods"]["F"] = ftoken
                # OCR-only lines not paired to an annotated line are explicit insertions in F.
                for j, ts in enumerate(hypothesis["tokens"]["E"]):
                    if j not in hypothesis["matches"].values():
                        forced.extend(
                            {
                                "fold": fold,
                                "page": key,
                                "writer": page.source["writer"],
                                "line": None,
                                "i": None,
                                "j": i,
                                "expected": None,
                                "observed": t["char"],
                                "status": "extra_region",
                            }
                            for i, t in enumerate(ts)
                        )
                for name, entry in all_cases.items():
                    for mode in "ABCDEF":
                        entry["methods"].setdefault(mode, public_token(None))
                    manual = reviewed(study, name, page.source["sha256"])
                    entry["methods"]["G"] = (
                        {
                            "char": manual["character"],
                            "box": manual["box"],
                            "status": "confirmed",
                        }
                        if manual
                        else {"char": None, "box": None, "status": "unreviewed"}
                    )
                    category = cohort.get(entry["legacy_sample"])
                    if manual or (entry["proxy_box"] and category):
                        entry["teacher_box"] = (
                            manual["box"] if manual else entry["proxy_box"]
                        )
                        values = {
                            mode: token
                            for mode, token in entry["methods"].items()
                            if token.get("char") and token.get("box")
                        }
                        result = compare_teacher(page, reference, entry, values)
                        entry["teacher"] = result
                        for mode in "ABCDEFG":
                            score = result.get(mode)
                            if mode == "G" and not score:
                                continue
                            teachers.append(
                                {
                                    "id": name,
                                    "fold": fold,
                                    "page": key,
                                    "writer": entry["writer"],
                                    "expected": entry["expected"],
                                    "category": category or "reviewed",
                                    "method": mode,
                                    "roi_origin": "human" if manual else "legacy_proxy",
                                    "label_agrees": int(
                                        entry["methods"][mode]["char"]
                                        == (
                                            manual["character"]
                                            if manual
                                            else entry["expected"]
                                        )
                                    ),
                                    "reconstructed": int(
                                        bool(score and score["stroke_count"])
                                    ),
                                    **(
                                        score["scores"]
                                        if score
                                        else {
                                            "ink_iou": 0,
                                            "ink_missing": 1,
                                            "ink_extra": 0,
                                            "outside_raw": None,
                                            "skeleton_chamfer_100": None,
                                        }
                                    ),
                                }
                            )
                    catalog.append(
                        {
                            **{
                                k: entry[k]
                                for k in (
                                    "id",
                                    "page",
                                    "fold",
                                    "writer",
                                    "expected",
                                    "legacy_sample",
                                )
                            },
                            "ocr": entry["methods"]["B"]["char"],
                            "combined": entry["methods"]["E"]["char"],
                            "changed": entry["methods"]["B"]["char"]
                            != entry["methods"]["E"]["char"],
                            "cut_changed": entry["methods"]["B"]["box"]
                            != entry["methods"]["E"]["box"],
                            "ocr_box": entry["methods"]["B"]["box"],
                            "combined_box": entry["methods"]["E"]["box"],
                            "prior_crop_rejection": category == "prior_crop_rejection",
                            "quality": entry["methods"]["E"]["quality"],
                            "review": manual is not None,
                            "teacher": bool(entry["teacher"]),
                            "correction": entry["methods"]["E"].get(
                                "correction", "not_aligned"
                            ),
                        }
                    )
                    atomic_bytes(
                        study.out / "cases" / f"{name}.json",
                        json.dumps(
                            entry,
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        ).encode(),
                    )
                print(f"Scored {key}: {len(all_cases)} occurrences", flush=True)
    summary = summarize(rows, ("fold", "method"))
    aggregate = defaultdict(Counter)
    for r in forced:
        aggregate[r["fold"]][r["status"]] += 1
    tables = {
        "summary": summary,
        "characters": summarize(rows, ("fold", "method", "character")),
        "writers": summarize(rows, ("fold", "method", "writer")),
        "occurrences": rows,
        "validation-context": trials,
        "test-context": test_context,
        "validation-adoption": threshold_rows,
        "forced-alignment": forced,
        "forced-summary": [{"fold": fold, **dict(c)} for fold, c in aggregate.items()],
        "teacher-audit": teachers,
        "teacher-summary": teacher_summary(teachers),
    }
    for name, data in tables.items():
        export_csv(study.out / f"{name}.csv", data)
    failures = sorted(
        catalog,
        key=lambda r: (
            r["expected"] == r["combined"],
            not r["changed"],
            r["quality"],
            r["id"],
        ),
    )
    export_csv(study.out / "review-queue.csv", failures)
    pending = defaultdict(list)
    for row in failures:
        if row["expected"] is None or row["review"]:
            continue
        category = cohort.get(row["legacy_sample"])
        stratum = (
            "previous_rejection"
            if category == "prior_crop_rejection"
            else "changed_label"
            if row["changed"]
            else "changed_crop"
            if row["cut_changed"]
            else "low_evidence"
            if row["quality"] < cutoffs["E"]
            else "high_evidence"
        )
        if len(pending[row["fold"], stratum]) < 8:
            pending[row["fold"], stratum].append({**row, "stratum": stratum})
    export_csv(
        study.out / "review-sample.csv",
        [r for items in pending.values() for r in items],
    )
    report = {
        "schema": 1,
        "folds": study.folds,
        "config_sha256": digest(study.path),
        "source": pair["signature"],
        "phase31_contents_identical_pages": sum(
            (study.audit.out / "ocr" / f"{p}.json").is_file()
            and pair["modes"]["A"]["pages"][p]["contents"]
            == read_json(study.audit.out / "ocr" / f"{p}.json")["raw"]["contents"]
            for p in pages
        ),
        "a_b_identical_pages": sum(
            pair["modes"]["A"]["pages"][p] == pair["modes"]["B"]["pages"][p]
            for p in pages
        ),
        "language": language_provenance,
        "validation_selected": selected,
        "thresholds": cutoffs,
        "forced": tables["forced-summary"],
        "summary": summary,
        "teacher_summary": tables["teacher-summary"],
        "test_context": test_context,
        "prior_crop_rejections": {
            mode: {
                "n": sum(
                    r["method"] == mode
                    and cohort.get(r["legacy_sample"]) == "prior_crop_rejection"
                    for r in rows
                ),
                "adopted": sum(
                    r["adopted"]
                    for r in rows
                    if r["method"] == mode
                    and cohort.get(r["legacy_sample"]) == "prior_crop_rejection"
                ),
            }
            for mode in UNKNOWN
        },
        "human_reviewed": sum(c["review"] for c in catalog),
        "time_seconds": {
            "ocr_batch": {m: v["seconds"] for m, v in pair["modes"].items()},
            "image_evidence": sum(r["seconds"] for r in evidence.values()),
            "context_load_or_compute": context_seconds,
            "decode": dict(times),
            "scoring_teacher_and_export": perf_counter() - teacher_started,
            "run_wall": perf_counter() - started,
        },
        "pages": [
            {
                "id": p,
                "writer": page.source["writer"],
                "size": list(page.working.size),
                "original_size": list(page.original_rgb.size),
                "working_from_original": page.matrix.tolist(),
                "acl": "JaWildText / Apache-2.0",
            }
            for p, page in pages.items()
        ],
    }
    report["examples"] = save_gallery(study, pages, catalog)
    write_json(study.out / "report.json", report)
    write_json(study.out / "index.json", {**report, "cases": failures})
