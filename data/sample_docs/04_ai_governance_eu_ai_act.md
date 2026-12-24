# AI Governance and EU AI Act Policy — RheinMain Tech GmbH

## Risk Classification and Prohibited Practices

All internal and customer-facing AI systems are classified under the EU AI Act risk framework prior to production deployment. Prohibited AI practices such as manipulative scoring or untargeted biometric categorization are strictly forbidden. High-risk AI systems require documented risk assessments, dataset lineage tracking, and continuous accuracy evaluation.

## Data Privacy and External LLM Egress

Processing HR, finance, or personal customer data must default to 100% local inference via Ollama inside our private infrastructure. Whenever an approved external OpenAI-compatible LLM API is used, mandatory Microsoft Presidio PII redaction must remove names, email addresses, German IBANs, phone numbers, and tax IDs before any prompt leaves the boundary.

## Human Oversight and Audit Logging

Automated decisions affecting employees or customers require mandatory human-in-the-loop review before execution. Every AI interaction generates GDPR-compliant audit metadata recording request ID, entity types, redaction counts, token usage, latency, and estimated cost. Zero raw PII text is persisted in audit log tables.

## Governance Contact

Policy exceptions and EU AI Act classification reviews are handled by our AI Governance Lead. Contact: Dr. Sarah Weber, Email ai-governance@rheinmain-tech.example, Phone +49 6151 904880.
