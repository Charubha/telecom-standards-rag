"""Normalize benchmark QA items into data/benchmarks/telecom_eval_v1.jsonl."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = {
    "id",
    "source",
    "category",
    "question",
    "answerable",
    "expected_answer",
    "expected_doc_id",
    "expected_version",
    "expected_release",
    "expected_section_substr",
    "doc_id_filter",
    "release_filter",
    "required_facts",
    "difficulty",
}

DEFAULT_SEED_ITEMS: list[dict] = [
    # --- Samsung 6G white paper questions (including numeric/superscript cases) ---
    {
        "id": "s6g_001",
        "source": "internal-6g",
        "category": "table_numeric",
        "question": "What peak data rate does 6G target?",
        "answerable": True,
        "expected_answer": "1,000 Gbps",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Performance Requirements",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["1,000 Gbps"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_002",
        "source": "internal-6g",
        "category": "table_numeric",
        "question": "What user-experienced data rate does 6G target?",
        "answerable": True,
        "expected_answer": "1 Gbps",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Performance Requirements",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["1 Gbps"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_003",
        "source": "internal-6g",
        "category": "table_numeric",
        "question": "What air latency does 6G target?",
        "answerable": True,
        "expected_answer": "Less than 100 us",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Performance Requirements",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["100"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_004",
        "source": "internal-6g",
        "category": "table_numeric",
        "question": "What connection density should 6G support?",
        "answerable": True,
        "expected_answer": "About 10^7 devices per square kilometer",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Performance Requirements",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["10^7"],
        "difficulty": "hard",
    },
    {
        "id": "s6g_005",
        "source": "internal-6g",
        "category": "table_numeric",
        "question": "What reliability does 6G target?",
        "answerable": True,
        "expected_answer": "Error rate of 10^-7 (100 times improvement compared to 5G)",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Performance Requirements",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["10^-7"],
        "difficulty": "hard",
    },
    {
        "id": "s6g_006",
        "source": "internal-6g",
        "category": "single_hop",
        "question": "What three major 6G services does Samsung describe?",
        "answerable": True,
        "expected_answer": "Truly immersive XR, high-fidelity mobile hologram, and digital replica",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "6G Services",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["XR", "hologram", "digital replica"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_007",
        "source": "internal-6g",
        "category": "multi_hop",
        "question": "What are the three categories of 6G requirements?",
        "answerable": True,
        "expected_answer": "Performance, architectural, and trustworthiness requirements",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Preface",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["Performance", "architectural", "trustworthiness"],
        "difficulty": "medium",
    },
    {
        "id": "s6g_008",
        "source": "internal-6g",
        "category": "single_hop",
        "question": "When could 6G be commercialized at the earliest?",
        "answerable": True,
        "expected_answer": "As early as 2028",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "6G Timeline",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["2028"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_009",
        "source": "internal-6g",
        "category": "single_hop",
        "question": "When is mass commercialization expected?",
        "answerable": True,
        "expected_answer": "Around 2030",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "6G Timeline",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["2030"],
        "difficulty": "easy",
    },
    {
        "id": "s6g_010",
        "source": "internal-6g",
        "category": "single_hop",
        "question": "Which very high frequency band is a candidate technology for 6G?",
        "answerable": True,
        "expected_answer": "Terahertz band",
        "expected_doc_id": "THE-NEXT-HYPER-CONNECTED-EXPERIENCE-FOR-ALL",
        "expected_version": "1.0",
        "expected_release": "unspecified",
        "expected_section_substr": "Terahertz",
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": ["terahertz"],
        "difficulty": "easy",
    },
    # --- Realistic telecom hard-negative abstention traps ---
    {
        "id": "hn_001",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "What is the maximum number of HARQ processes in NR?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "medium",
    },
    {
        "id": "hn_002",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "How many OFDM symbols are in one NR slot?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "medium",
    },
    {
        "id": "hn_003",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "What sequence number lengths does PDCP support in NR?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "hard",
    },
    {
        "id": "hn_004",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "How does Multi-Link Operation (MLO) work in IEEE 802.11be Wi-Fi 7?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "medium",
    },
    {
        "id": "hn_005",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "What is the lifting size matrix for LDPC Base Graph 2 in TS 38.212?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "hard",
    },
    {
        "id": "hn_006",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "What is the maximum downstream spectrum range in DOCSIS 4.0 full duplex?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "medium",
    },
    {
        "id": "hn_007",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "Which LC3 frame durations are mandatory in Bluetooth LE Audio?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": None,
        "release_filter": None,
        "required_facts": [],
        "difficulty": "medium",
    },
    {
        "id": "hn_008",
        "source": "internal-hard-neg",
        "category": "hard_negative",
        "question": "How is L1/L2 Triggered Mobility (LTM) configured in 3GPP Release 17 TS 38.300?",
        "answerable": False,
        "expected_answer": "",
        "expected_doc_id": None,
        "expected_version": None,
        "expected_release": None,
        "expected_section_substr": None,
        "doc_id_filter": "3GPP-TS-38.300",
        "release_filter": "Rel-17",
        "required_facts": [],
        "difficulty": "hard",
    },
]


def normalize_row(row: dict, fallback_id: str) -> dict:
    """Normalize an input QA row into the unified benchmark JSONL schema."""
    normalized = {
        "id": str(row.get("id") or fallback_id),
        "source": str(row.get("source") or "external"),
        "category": str(row.get("category") or ("single_hop" if row.get("answerable", True) else "hard_negative")),
        "question": str(row["question"]).strip(),
        "answerable": bool(row.get("answerable", True)),
        "expected_answer": str(row.get("expected_answer") or row.get("answer") or "").strip(),
        "expected_doc_id": row.get("expected_doc_id"),
        "expected_version": row.get("expected_version"),
        "expected_release": row.get("expected_release"),
        "expected_section_substr": row.get("expected_section_substr"),
        "doc_id_filter": row.get("doc_id_filter"),
        "release_filter": row.get("release_filter"),
        "required_facts": list(row.get("required_facts") or []),
        "difficulty": str(row.get("difficulty") or "medium"),
    }
    missing = REQUIRED_FIELDS - set(normalized.keys())
    if missing:
        raise ValueError(f"Row {normalized['id']} missing required fields: {sorted(missing)}")
    if not normalized["question"]:
        raise ValueError(f"Row {normalized['id']} has an empty question.")
    return normalized


def load_external_items(paths: list[Path]) -> list[dict]:
    items: list[dict] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Benchmark input file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(json.loads(line))
        elif path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items.extend(raw)
            elif isinstance(raw, dict):
                items.extend(raw.values())
            else:
                raise ValueError(f"Unsupported JSON shape in {path}")
        else:
            raise ValueError(f"Unsupported input format: {path.suffix}")
    return items


def build_benchmark(extra_inputs: list[Path], output_path: Path) -> dict:
    raw_rows = list(DEFAULT_SEED_ITEMS) + load_external_items(extra_inputs)
    seen_ids: set[str] = set()
    normalized_rows: list[dict] = []

    for idx, row in enumerate(raw_rows, start=1):
        norm = normalize_row(row, fallback_id=f"ext_{idx:04d}")
        if norm["id"] in seen_ids:
            raise ValueError(f"Duplicate benchmark ID detected: {norm['id']}")
        seen_ids.add(norm["id"])
        normalized_rows.append(norm)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in normalized_rows) + "\n",
        encoding="utf-8",
    )

    return {
        "total": len(normalized_rows),
        "by_source": dict(Counter(r["source"] for r in normalized_rows)),
        "by_category": dict(Counter(r["category"] for r in normalized_rows)),
        "by_difficulty": dict(Counter(r["difficulty"] for r in normalized_rows)),
        "answerable": sum(1 for r in normalized_rows if r["answerable"]),
        "unanswerable": sum(1 for r in normalized_rows if not r["answerable"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normalized telecom benchmark JSONL.")
    parser.add_argument(
        "--input",
        nargs="*",
        default=[],
        help="Optional extra JSON/JSONL benchmark files (e.g. normalized TSpec-LLM / TeleQnA).",
    )
    parser.add_argument(
        "--output",
        default="data/benchmarks/telecom_eval_v1.jsonl",
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    summary = build_benchmark([Path(p) for p in args.input], Path(args.output))
    print(f"Wrote benchmark to {args.output}")
    for key, value in summary.items():
        print(f"  {key:14s}: {value}")


if __name__ == "__main__":
    main()
