
import re
import math

from collections import Counter, defaultdict


STOP_WORDS = set("""
a an the is are was were be been being
of in on at to for from by with and or
as it its this that these those
what which who how why when where
can could should would do does did
me my you your explain tell please bro about
""".split())


# STEP 1: Tokenization

def tokenize(text):

    words = re.findall(
        r"\b[^\W_]+\b",
        text.casefold()
    )

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


# STEP 2: Split website content into passages

def split_passages(text, max_words=180, overlap=30):

    passages = []
    current = []
    size = 0

    blocks = re.split(r"\n\s*\n", text.strip())

    for block in blocks:

        words = block.split()

        if not words:
            continue

        # Split very long paragraphs
        if len(words) > max_words:

            if current:
                passages.append("\n\n".join(current))
                current, size = [], 0

            step = max_words - overlap

            for start in range(0, len(words), step):

                passages.append(
                    " ".join(words[start:start + max_words])
                )

                if start + max_words >= len(words):
                    break

            continue

        # Start a new passage when limit is reached
        if size + len(words) > max_words:

            passages.append("\n\n".join(current))

            current, size = [], 0

        current.append(block)
        size += len(words)

    if current:
        passages.append("\n\n".join(current))

    return passages


# STEP 3: Evidence selection

def select_evidence(
    query,
    optimized_query,
    sources,
    top_k=10,
    max_per_source=3
):

    candidates = []

    # Create passages from every website
    for source in sources:

        passages = split_passages(source["content"])

        for index, text in enumerate(passages):

            tokens = tokenize(text)

            if not tokens:
                continue

            candidates.append({
                "source": source,
                "index": index,
                "text": text,
                "tokens": tokens
            })

    # Consider both original and rewritten query
    terms = set(
        tokenize(query) +
        tokenize(optimized_query)
    )

    if not candidates or not terms:
        return []

    # STEP 4: BM25 scoring

    n = len(candidates)

    avgdl = sum(
        len(p["tokens"]) for p in candidates
    ) / n

    df = Counter()

    for passage in candidates:
        df.update(set(passage["tokens"]))

    k1 = 1.5
    b = 0.75

    for passage in candidates:

        tf = Counter(passage["tokens"])
        dl = len(passage["tokens"])

        score = 0

        for term in terms:

            if tf[term] == 0:
                continue

            idf = math.log(
                1 + (n - df[term] + 0.5)
                / (df[term] + 0.5)
            )

            numerator = tf[term] * (k1 + 1)

            denominator = (
                tf[term] +
                k1 * (1 - b + b * dl / avgdl)
            )

            score += idf * numerator / denominator

        passage["score"] = score

    # Rank all passages
    candidates.sort(
        key=lambda p: p["score"],
        reverse=True
    )

    # STEP 5: Remove duplicates and select evidence

    grouped = defaultdict(list)
    seen = set()

    count = 0

    for passage in candidates:

        source_id = passage["source"]["id"]

        key = " ".join(
            passage["text"].casefold().split()
        )

        if passage["score"] <= 0:
            continue

        if key in seen:
            continue

        if len(grouped.get(source_id, [])) >= max_per_source:
            continue

        seen.add(key)

        grouped[source_id].append(passage)

        count += 1

        if count >= top_k:
            break

    # STEP 6: Rebuild sources for the LLM

    evidence = []

    for source_id, passages in grouped.items():

        passages.sort(key=lambda p: p["index"])

        evidence.append({

            **passages[0]["source"],

            "content": "\n\n---\n\n".join(
                p["text"] for p in passages
            ),

            "passage_count": len(passages)
        })

    print("\nEVIDENCE ANALYSIS")
    print("-" * 50)
    print("Passages ranked:", n)
    print("Passages selected:", count)
    print("Sources retained:", len(evidence))

    return evidence
