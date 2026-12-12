# Skill codebook v2 (draft)

**Status:** Draft for team review. The companion dictionary, `resources/final_skill_dictionary.csv` (550 rows), is read by the extractor and the matrix build.

## Working definition

A skill is a specific, named technology, tool, platform, protocol, technical concept, or technique that a job description explicitly mentions and that distinguishes the technical work or qualification expected for that role. Required, preferred, and familiar mentions all count, provided the mention is technical and job-related. A candidate becomes a dictionary row only if it passes the decision tests below. Keep the supporting wording so reviewers can decide whether a mention is technical and job-related.

## Inclusion rules

- **Atomic:** one identifiable capability per row. Split alternatives such as `Docker/Podman` when each names a separate technology. Keep established names that function as one concept, such as `CI/CD`, `TCP/IP`, or `S/4HANA`.
- **Precise:** use a canonical name for one meaning. Do not merge similar but distinct products, methods, or concepts.
- **Supported:** require evidence in the collected descriptions. Candidate frequency is a prioritization signal, not proof that a term is a skill.
- **Discriminative:** exclude generic words such as “communication,” “platform,” or “dashboard” unless a specific technical meaning can be established from context.
- **Vendor names:** include a vendor/product when the name itself identifies a relevant technical platform or tool (for example, AWS or GitHub Actions). Do not count an employer’s name as a skill just because it appears in the description.
- **Ambiguous names:** use an alias-only match, capitalization rule, cue rule, or exclusion when a term has common nontechnical meanings. A nearby cue must be technically relevant, not merely present somewhere in the document.
- **Compounds and aliases:** preserve original terms and record normalization decisions. Aliases may map spelling variants to one canonical skill; they must not collapse distinct skills.
- **Hierarchy:** `parent` describes a relationship for browsing and analysis. It does not automatically suppress either parent or child during extraction.

## Decision tests

A candidate counts as a skill only if it passes all three tests:

1. **Named:** it names a specific technology, tool, platform, protocol, technical concept, or technical practice. Umbrella terms such as "security," "cloud," or "encryption" do not pass on their own.
2. **Specific:** a practice must name a technique, artifact, or recognized named methodology (for example, "Threat Modeling," "Penetration Testing," "Unit Testing," "Agile," "Scrum," "Kanban"). Generic activity phrases such as "Debugging," "Code Review," "Version Control," "Root Cause Analysis," "Release Management," or "Batch Processing" do not pass. Generic ones are covered by the specific tools that implement them, and activity phrases are not distinct technical skills. These were removed from the dictionary in the 28-row practice pass.
3. **Distinguishing:** the mention must separate the technical work for a role. Ubiquitous or role-level terms do not pass.

Exclude these even when they appear in a description: job titles or roles, certifications and degrees, compliance frameworks and regulations, employer names (unless a product is named), soft skills, and business domain knowledge.

Specifications and standards (for example, OAuth2, OIDC, OpenAPI) are pending a scope decision. Do not add or remove them until that decision is recorded here.

Pending review: five Technical Concepts rows do not yet pass these tests and remain in the dictionary until the team decides: Application Security, Data Architecture, Data Visualization, Statistics, and Wireless Networking.

## Scope and labels

Keep the project’s existing six analysis categories: Programming Languages, Frameworks & Libraries, Platforms & Infrastructure, Software & Tools, Technical Concepts, and Technical Practices. A draft `skill_type` field gives a broad default from those categories (`language`, `framework`, `platform`, `tool`, `concept`, `practice`). These defaults are coarse; review protocol, domain, and other special cases individually before treating `skill_type` as final.

Certificates and Standards & Compliance remain outside the current matrix scope. `noise`, `uncertain`, and `needs review` are decision statuses, not skill types.

## Support and validation

Use observed description-group support to prioritize review. Do not automatically delete a candidate because it is below a proposed percentage threshold. The matrix’s existing minimum of 15 postings is a separate feature-selection rule; test other thresholds before changing it.

For ambiguous, frequent terms, inspect a random sample of real contexts and record precision. A 30-context sample is a triage estimate, not a precise guarantee. Keep representative false-positive and true-positive examples as regression cases. Revalidate after changes to aliases, rules, or the dictionary. Do not treat the old validation score as a score for this draft.

## Draft dictionary fields

Current columns in `resources/final_skill_dictionary.csv`: `canonical_skill`, `aliases`, `category`, `decision_basis`, `source_versions`, `max_reported_frequency`, `evidence_excerpt`, `match_mode`, `cues`, and `negative_cues`. The draft fields `skill_type`, `parent`, `dictionary_version`, `review_status`, and `decision_reason` are not yet in the file.

The extractor and matrix build read `resources/final_skill_dictionary.csv`. Some pilot scripts (RQ3 clustering, RQ4 title-family, cutoff sensitivity, and sample mining) still read the older `outputs/09_job_skill_matrix/skill_shortlist_final.csv`, so their results do not reflect this dictionary.
