"""Generate three layout-heavy sample PDFs for Phase 1 smoke tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz


SAMPLES = {
    "arch_europe_microservices.pdf": {
        "title": "European Microservice Architecture Spec v2.1",
        "created": "D:20250930120000",
        "body": [
            "This document describes the European microservice fleet and compliance bindings.",
            "Service AuthGateway depends on PolicyStore for cross-border data transfer checks.",
            "BillingWorker reads customer region flags before invoking TransferAPI.",
            "Configuration files live under /services/*/config.yaml and must reference policy version tags.",
        ],
        "table": [
            ["Service", "Region", "Policy"],
            ["AuthGateway", "EU", "CBDT-2025"],
            ["BillingWorker", "EU", "CBDT-2025"],
            ["LegacyReporter", "EU", "CBDT-2023"],
        ],
        "closing": [
            "LegacyReporter still pins CBDT-2023 and is non-compliant after Q3 2025.",
            "Database schema customer.transfers must store lawful_basis and region_code columns.",
        ],
    },
    "policy_cross_border_2023_2025.pdf": {
        "title": "Security Policy Modifications — Cross-Border Data Transfer",
        "created": "D:20250701120000",
        "body": [
            "Q1 2023 policy CBDT-2023 allowed intra-EU replication with standard contractual clauses.",
            "Q2 2024 amendment introduced residency pins for PII at rest in eu-west-1 only.",
            "Q3 2025 policy CBDT-2025 forbids silent fallback to non-EU disaster-recovery regions.",
            "All microservices must declare valid_from and valid_to on policy bindings.",
        ],
        "table": [
            ["Version", "Valid From", "Valid To", "Change"],
            ["CBDT-2023", "2023-01-01", "2024-06-30", "SCC baseline"],
            ["CBDT-2024", "2024-07-01", "2025-06-30", "Residency pins"],
            ["CBDT-2025", "2025-07-01", "2099-01-01", "No non-EU DR fallback"],
        ],
        "closing": [
            "Superseded policies remain searchable for audit but must not authorize runtime decisions.",
            "Diff fixes should update config policy_ref fields and schema constraints together.",
        ],
    },
    "schema_compliance_audit.pdf": {
        "title": "Database Schema Compliance Audit Notes",
        "created": "D:20250701120000",
        "body": [
            "Schema transfers_v1 lacks region_code and fails CBDT-2025 checks.",
            "Schema transfers_v2 adds region_code but omits lawful_basis.",
            "The compliant target is transfers_v3 with both columns and a check constraint.",
            "Microservice LegacyReporter writes through transfers_v1 and must be migrated.",
        ],
        "table": [
            ["Schema", "region_code", "lawful_basis", "Status"],
            ["transfers_v1", "no", "no", "violate"],
            ["transfers_v2", "yes", "no", "violate"],
            ["transfers_v3", "yes", "yes", "ok"],
        ],
        "closing": [
            "Generate a diff that upgrades ORM models and migration scripts to transfers_v3.",
            "Cite page-level evidence when reporting violations to compliance officers.",
        ],
    },
}


def _draw_table(page: fitz.Page, origin: tuple[float, float], rows: list[list[str]]) -> None:
    x0, y0 = origin
    col_w = 130
    row_h = 22
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = fitz.Rect(x0 + c * col_w, y0 + r * row_h, x0 + (c + 1) * col_w, y0 + (r + 1) * row_h)
            page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=0.5)
            page.insert_textbox(rect + (4, 4, -4, -4), cell, fontsize=8, fontname="helv")


def build_sample(path: Path, spec: dict) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), spec["title"], fontsize=16, fontname="helv")
    y = 90
    for para in spec["body"]:
        page.insert_text((50, y), para, fontsize=11, fontname="helv")
        y += 28
    page.insert_text((50, y), "Dependency matrix", fontsize=12, fontname="helv")
    y += 20
    _draw_table(page, (50, y), spec["table"])
    y += 20 + 22 * len(spec["table"]) + 30
    for para in spec["closing"]:
        page.insert_text((50, y), para, fontsize=11, fontname="helv")
        y += 28
    # Simple drawn "diagram" block so the image/figure path has something visual
    diagram = fitz.Rect(50, min(y + 10, 720), 350, min(y + 110, 800))
    page.draw_rect(diagram, color=(0.1, 0.3, 0.6), width=1.5)
    page.draw_line(diagram.tl + (20, 40), diagram.tl + (120, 40), color=(0.1, 0.3, 0.6))
    page.insert_text(diagram.tl + (20, 25), "AuthGateway -> PolicyStore", fontsize=9)
    page.insert_text(diagram.tl + (20, 55), "BillingWorker -> TransferAPI", fontsize=9)
    created = spec.get("created", "D:20250701120000")
    doc.set_metadata(
        {
            "title": spec["title"],
            "creationDate": created,
            "modDate": created,
        }
    )
    doc.save(path)
    doc.close()


def main() -> None:
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in SAMPLES.items():
        target = out_dir / name
        build_sample(target, spec)
        print("wrote", target)


if __name__ == "__main__":
    main()
