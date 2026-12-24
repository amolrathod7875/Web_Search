
import re


# STEP 1: Extract citation IDs

def extract_citations(answer):

    matches = re.findall(
        r"\[(\d+)\]",
        answer
    )

    return list(dict.fromkeys(
        int(match) for match in matches
    ))


# STEP 2: Validate citations

def validate_citations(answer, sources):

    valid_ids = {
        source["id"] for source in sources
    }

    cited_ids = extract_citations(answer)

    issues = []

    invalid_ids = [
        source_id
        for source_id in cited_ids
        if source_id not in valid_ids
    ]

    if invalid_ids:
        issues.append(
            f"Invalid source IDs: {invalid_ids}"
        )

    # Detect fabricated line-level citations
    if re.search(r"【[^】]*\d[^】]*】", answer):

        issues.append(
            "Unsupported citation format detected."
        )

    # Require the format [1][2], not [1, 2]
    numeric_brackets = re.findall(
        r"\[\s*\d[^\]\n]*\]",
        answer
    )

    for citation in numeric_brackets:

        if not re.fullmatch(
            r"\[\d+\]", citation
        ):
            issues.append(
                f"Invalid citation format: {citation}"
            )

    if not cited_ids:
        issues.append(
            "No source citations found."
        )

    return {
        "valid": not issues,
        "cited_ids": cited_ids,
        "invalid_ids": invalid_ids,
        "issues": issues
    }


# STEP 3: Return only cited sources

def get_cited_sources(answer, sources):

    source_map = {
        source["id"]: source
        for source in sources
    }

    return [
        source_map[source_id]

        for source_id in extract_citations(answer)

        if source_id in source_map
    ]
