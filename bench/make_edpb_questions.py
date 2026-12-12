"""Build a hand-written temporal benchmark over EDPB Recommendations 01/2020 v1.0 (Nov 2020) and v2.0 (Jun 2021).

Every reference_context is copied verbatim from the PDF text, so Ragas scores against the real wording.
Run: python bench/make_edpb_questions.py  ->  reports/edpb_triplets.json
"""
import json, re, sys
from pathlib import Path
import pymupdf

V1 = Path("data/public/edpb_rec_01_2020_v1_2020-11.pdf")
V2 = Path("data/public/edpb_rec_01_2020_v2_2021-06.pdf")

def text(p):
    raw = "\n".join(page.get_text() for page in pymupdf.open(p))
    raw = re.sub(r"\n\s*Adopted[^\n]*\n\s*\d+\s*\n", "\n", raw)  # running headers / page numbers
    return " ".join(raw.split())

T = {"v1": text(V1), "v2": text(V2)}

def span(ver, start, end):
    t = T[ver]
    i = t.find(start)
    if i < 0: sys.exit(f"[{ver}] start not found: {start!r}")
    j = t.find(end, i)
    if j < 0: sys.exit(f"[{ver}] end not found after start: {end!r}")
    return t[i:j + len(end)]

C = {
 "v1_step3": span("v1", "A third step is to assess", "you may take on that basis."),
 "v2_step3": span("v2", "A third step is to assess", "applied in practice so as to cover your transferred data and importer."),
 "v2_step3_acc": span("v2", "You should conduct this assessment with due diligence", "decision you take on that basis."),
 "v2_p47": span("v2", "47. You may also take into consideration documented practical experience", "should be corroborated and not contradicted by relevant, objective, reliable, verifiable and publicly available or otherwise accessible information on the practical application of the relevant law"),
 "v2_history": span("v2", "Version history", "Adoption of the Recommendations for public consulation"),
 "v1_step2": span("v1", "A second step is to verify the transfer tool", "if you meet the conditions."),
 "v2_step2": span("v2", "A second step is to verify the transfer tool", "need to be restricted to specific situations."),
 "v2_step1": span("v2", "As a first step, the EDPB advises you, exporters, to know your transfers.", "in relation to the purposes for which it is processed."),
 "v1_step4": span("v1", "A fourth step is to identify and adopt supplementary measures", "assessment of supplementary measures with due diligence and document it."),
 "v2_step4": span("v2", "A fourth step is to identify and adopt supplementary measures", "examples of supplementary measures with some of the conditions they would require to be effective."),
 "v1_step56": span("v1", "A fifth step is to take any formal procedural steps", "requires continuous vigilance of the level of protection of personal data."),
 "v1_sa": span("v1", "Supervisory authorities will continue exercising their mandate", "an essentially equivalent level of protection cannot be ensured."),
 "v1_schrems_fn": span("v1", "CJEU judgment of 16 July 2020, Data Protection Commissioner v Facebook Ireland Ltd, Maximillian Schrems,", "(hereinafter C-311/18 (Schrems II))"),
 "v1_schrems": span("v1", "(1) The Court of Justice of the European Union (CJEU) concludes in its judgment of 16 July 2020", "Maximillian Schrems, C-311/18"),
}

Q = [
 ("v1", "In the November 2020 consultation draft (version 1.0) of EDPB Recommendations 01/2020, if no legislation governs public authorities' access to personal data, may an exporter rely on subjective factors such as the likelihood of access?",
  "No. Version 1.0 says the exporter should look into other relevant and objective factors and not rely on subjective factors such as the likelihood of public authorities' access to the data in a manner not in line with EU standards.", ["v1_step3"]),
 ("v2", "In the June 2021 final version (2.0) of EDPB Recommendations 01/2020, can an exporter take into account the importer's documented practical experience with prior requests for access from public authorities?",
  "Yes, as an additional source of information, but only if the third country's law does not prohibit the importer from sharing information on such requests. The absence of prior requests can never by itself be a decisive factor that lets the transfer proceed without supplementary measures.", ["v2_p47"]),
 ("change", "How did the third step (assessing the third country) change between version 1.0 of November 2020 and version 2.0 of June 2021?",
  "Version 1.0 focused primarily on third-country legislation and told exporters not to rely on subjective factors such as the likelihood of access. Version 2.0 assesses the law and/or practices in force, lists three situations where practices are especially relevant, and allows proceeding without supplementary measures if the exporter can demonstrate and document that it has no reason to believe problematic legislation will be applied to its transferred data and importer.", ["v1_step3", "v2_step3"]),
 ("v1", "In the November 2020 consultation draft (version 1.0), for which kind of transfers does the second step say Article 46 GDPR transfer tools are needed, and when may Article 49 derogations be relied on?",
  "Version 1.0 says Article 46 transfer tools are needed for transfers that are regular and repetitive, and that Article 49 derogations may be relied on only in some cases of occasional and non-repetitive transfers, if the conditions are met.", ["v1_step2"]),
 ("v1", "According to version 1.0 of November 2020, what must the exporter's assessment of the third country be primarily focused on?",
  "On third country legislation that is relevant to the transfer and to the Article 46 GDPR transfer tool relied on, and that may undermine its level of protection.", ["v1_step3"]),
 ("v1", "In version 1.0 (November 2020), what must the assessment reveal for the fourth step of adopting supplementary measures to be necessary?",
  "That the third country legislation impinges on the effectiveness of the Article 46 GDPR transfer tool relied on or intended to be relied on.", ["v1_step4"]),
 ("v2", "Under version 2.0, what options does an exporter have when its transferred data or importer might fall within the scope of problematic legislation in the third country?",
  "It may suspend the transfer, implement supplementary measures to proceed with it, or proceed without supplementary measures if it can demonstrate and document that it has no reason to believe the relevant and problematic legislation will be interpreted or applied in practice to cover its transferred data and importer.", ["v2_step3"]),
 ("v2", "According to version 2.0, in which situations is examining the practices of the third country's public authorities especially relevant?",
  "Where legislation formally meeting EU standards is manifestly not applied or complied with in practice; where there are practices incompatible with the transfer tool's commitments and relevant legislation is lacking; and where the transferred data or importer fall or might fall within the scope of problematic legislation.", ["v2_step3"]),
 ("v2", "When was version 1.0 of EDPB Recommendations 01/2020 adopted, and when was version 2.0 adopted?",
  "Version 1.0 was adopted on 10 November 2020 for public consultation, and version 2.0 was adopted on 18 June 2021 after the public consultation.", ["v2_history"]),
 ("change", "How does the description of Article 49 GDPR derogations in the second step differ between version 1.0 and version 2.0?",
  "Version 1.0 ties Article 46 tools to regular and repetitive transfers and allows Article 49 derogations only in some cases of occasional and non-repetitive transfers. Version 2.0 drops that wording and says derogations cannot become the rule in practice but must be restricted to specific situations.", ["v1_step2", "v2_step2"]),
 ("both", "What is the first step of the EDPB roadmap for transfers of personal data to third countries?",
  "Know your transfers: map all transfers of personal data to third countries and verify that the data transferred is adequate, relevant and limited to what is necessary for the purposes of processing.", ["v2_step1"]),
 ("change", "According to the two versions, when is the fourth step of adopting supplementary measures necessary, and how did the trigger change?",
  "It is necessary only if the assessment reveals a problem with the effectiveness of the Article 46 transfer tool. Version 1.0 says the trigger is third-country legislation that impinges on it; version 2.0 says third-country legislation and/or practices.", ["v1_step4", "v2_step4"]),
 ("both", "What must an exporter do if no supplementary measure can ensure an essentially equivalent level of protection for its transfer?",
  "It must avoid, suspend or terminate the transfer to avoid compromising the level of protection of the personal data.", ["v1_step4"]),
 ("both", "What are the fifth and sixth steps of the EDPB roadmap?",
  "The fifth step is to take any formal procedural steps that adopting the supplementary measure may require, possibly consulting the supervisory authority. The sixth step is to re-evaluate at appropriate intervals the level of protection of transferred data and monitor developments, because accountability requires continuous vigilance.", ["v1_step56"]),
 ("both", "Which CJEU judgment led to EDPB Recommendations 01/2020, and on what date was it delivered?",
  "The CJEU judgment C-311/18 (Schrems II), Data Protection Commissioner v Facebook Ireland Ltd and Maximillian Schrems, delivered on 16 July 2020.", ["v1_schrems", "v1_schrems_fn"]),
 ("both", "What will supervisory authorities do if they find that an essentially equivalent level of protection cannot be ensured for a data transfer?",
  "They will suspend or prohibit the data transfers, following an investigation or complaint.", ["v1_sa"]),
 ("v2", "In version 2.0, who may request the exporter's documented assessment of the third country and hold the exporter accountable?",
  "The competent supervisory and/or judicial authorities may request it and hold the exporter accountable for any decision taken on that basis.", ["v2_step3_acc"]),
 ("both", "If the European Commission has adopted an adequacy decision for the destination country, what further steps must the exporter take?",
  "No further steps, other than monitoring that the adequacy decision remains valid.", ["v2_step2"]),
 ("v2", "Under version 2.0, does the absence of prior requests for access received by the importer allow a transfer to proceed without supplementary measures?",
  "No. The absence of prior instances of requests can never be considered, by itself, a decisive factor on the effectiveness of the Article 46 transfer tool; it can only be considered together with information from other sources, and it must be corroborated.", ["v2_p47"]),
]

def _check(ver, q, a, ks):
    blob = " ".join(C[k] for k in ks).lower().replace("articles ", "article ")
    for fact in re.findall(r"\b(?:\d{1,2} [A-Z][a-z]+ \d{4}|C-311/18|Schrems II|Article \d+|regular and repetitive|occasional and non-repetitive|corroborated|suspend or prohibit|avoid, suspend or terminate)\b", a):
        if fact.lower() not in blob:
            sys.exit(f"Reference fact not in its contexts: {fact!r} in question: {q[:70]}")

for item in Q:
    _check(*item)

rows = [{"question": q, "reference": a, "reference_contexts": [C[k] for k in ks],
         "expected_version": ver} for ver, q, a, ks in Q]
Path("reports").mkdir(exist_ok=True)
Path("reports/edpb_triplets.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
from collections import Counter
print(dict(Counter(r["expected_version"] for r in rows)))
print(f"wrote {len(rows)} questions to reports/edpb_triplets.json")
for k, v in C.items(): print(f"  {k}: {len(v)} chars")
