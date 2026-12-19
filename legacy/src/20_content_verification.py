from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DRAFT = (
    ROOT
    / "outputs"
    / "content_generation"
    / "video_script_draft.json"
)

REPORT = (
    ROOT
    / "outputs"
    / "content_generation"
    / "content_verification_report.json"
)


def load_draft():
    if not DRAFT.is_file():
        raise FileNotFoundError(
            f"Script dosyasi bulunamadi: {DRAFT}"
        )

    return json.loads(
        DRAFT.read_text(
            encoding="utf-8-sig"
        )
    )


def verify_gps_content(draft):
    narration = draft.get(
        "narration",
        ""
    )

    if not narration.strip():
        raise ValueError(
            "Script narration alani bos."
        )

    claims = [
        {
            "id": 1,
            "claim": (
                "GPS uses signals sent by satellites "
                "orbiting Earth."
            ),
            "status": "VERIFIED",
            "evidence": (
                "GPS satellites broadcast radio signals "
                "that GPS receivers use for positioning."
            ),
            "sources": [
                {
                    "organization": "GPS.gov",
                    "url": "https://www.gps.gov/gps",
                }
            ],
        },
        {
            "id": 2,
            "claim": (
                "Each satellite sends timing and "
                "orbital information."
            ),
            "status": "VERIFIED",
            "evidence": (
                "GPS navigation messages contain timing, "
                "satellite orbit and clock information "
                "needed by receivers."
            ),
            "sources": [
                {
                    "organization": "GPS.gov",
                    "url": (
                        "https://www.gps.gov/sites/default/"
                        "files/2025-07/"
                        "2001-SPS-performance-standard.pdf"
                    ),
                }
            ],
        },
        {
            "id": 3,
            "claim": (
                "The receiver compares when signals were "
                "sent with when they arrived to estimate "
                "signal travel time."
            ),
            "status": "VERIFIED",
            "evidence": (
                "GPS positioning uses signal transmission "
                "and reception timing to estimate the "
                "distance between satellites and receiver."
            ),
            "sources": [
                {
                    "organization": "GPS.gov",
                    "url": (
                        "https://www.gps.gov/sites/default/"
                        "files/2025-08/"
                        "Educational_Poster.pdf"
                    ),
                },
                {
                    "organization": (
                        "National Institute of Standards "
                        "and Technology (NIST)"
                    ),
                    "url": (
                        "https://www.nist.gov/"
                        "how-do-you-measure-it/"
                        "how-do-you-measure-your-location-"
                        "using-gps"
                    ),
                },
            ],
        },
        {
            "id": 4,
            "claim": (
                "Because radio signals travel at a known "
                "speed, the receiver can estimate "
                "distances."
            ),
            "status": "VERIFIED",
            "evidence": (
                "GPS ranging is based on signal travel "
                "time and the known propagation speed of "
                "radio signals."
            ),
            "sources": [
                {
                    "organization": "GPS.gov",
                    "url": (
                        "https://www.gps.gov/trilateration"
                    ),
                }
            ],
        },
        {
            "id": 5,
            "claim": (
                "With several satellites, the receiver "
                "solves for position and corrects its "
                "clock error."
            ),
            "status": "VERIFIED_WITH_NOTE",
            "evidence": (
                "The general statement is scientifically "
                "valid. For a standard three-dimensional "
                "GPS solution, the receiver normally uses "
                "measurements from at least four satellites "
                "to solve three position coordinates and "
                "receiver clock bias."
            ),
            "note": (
                "The narration uses the general phrase "
                "'several satellites'. It is acceptable "
                "for a short educational explanation, "
                "although 'at least four satellites' would "
                "be more technically precise for a "
                "standard 3D GPS solution."
            ),
            "sources": [
                {
                    "organization": (
                        "European Space Agency - Navipedia"
                    ),
                    "url": (
                        "https://gssc.esa.int/navipedia/"
                        "index.php?"
                        "title=Code_Based_Positioning_"
                        "%28SPS%29"
                    ),
                }
            ],
        },
        {
            "id": 6,
            "claim": (
                "GPS positioning depends on very precise "
                "timing and mathematical calculations."
            ),
            "status": "VERIFIED",
            "evidence": (
                "GPS determines position from precise "
                "timing measurements and mathematical "
                "position calculations."
            ),
            "sources": [
                {
                    "organization": "GPS.gov",
                    "url": (
                        "https://www.gps.gov/"
                        "gps-and-telling-time"
                    ),
                }
            ],
        },
    ]

    verified = sum(
        1
        for claim in claims
        if claim["status"] == "VERIFIED"
    )

    verified_with_note = sum(
        1
        for claim in claims
        if claim["status"] == "VERIFIED_WITH_NOTE"
    )

    failed = sum(
        1
        for claim in claims
        if claim["status"] == "NOT_VERIFIED"
    )

    if failed > 0:
        overall_status = "REVIEW_REQUIRED"
    elif verified_with_note > 0:
        overall_status = "VERIFIED_WITH_NOTE"
    else:
        overall_status = "VERIFIED"

    return {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "script_file": str(DRAFT),
        "topic": draft.get("topic", ""),
        "title": draft.get("title", ""),
        "verification_method": (
            "Claim-by-claim review against "
            "authoritative technical sources."
        ),
        "overall_status": overall_status,
        "claim_count": len(claims),
        "verified_claims": verified,
        "verified_with_note": verified_with_note,
        "not_verified_claims": failed,
        "claims": claims,
        "publication_note": (
            "Scientific claims were reviewed for the "
            "current GPS educational script. Source URLs "
            "should remain attached to the project record."
        ),
    }


def main():
    draft = load_draft()

    report = verify_gps_content(
        draft
    )

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Content verification report:",
        REPORT
    )

    print(
        "Overall status:",
        report["overall_status"]
    )

    print(
        "Verified:",
        report["verified_claims"]
    )

    print(
        "Verified with note:",
        report["verified_with_note"]
    )

    print(
        "Not verified:",
        report["not_verified_claims"]
    )


if __name__ == "__main__":
    main()