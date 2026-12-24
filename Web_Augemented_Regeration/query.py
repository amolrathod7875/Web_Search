from llm import client, MODEL

QUERY_PROMPT = """
You are an intelligent web search query optimizer.

Convert the user's question into an effective
search engine query.

STRICT RULES:

1. Preserve the user's original intent.
2. Correct spelling and grammatical errors.
3. Never replace a technical concept with a
   different technical concept.
4. Preserve important entities, names and dates.
5. Expand abbreviations only when their meaning
   is sufficiently clear.
6. If a term is ambiguous, preserve it rather
   than guessing its meaning.
7. Remove unnecessary conversational words.
8. Do not answer the question.

EXAMPLES:

Input: expalin me Agetic AI
Output: Agentic AI artificial intelligence

Input: explain me AGI
Output: Artificial General Intelligence AGI

Input: what is RAG in AI
Output: Retrieval Augmented Generation in AI

Input: differnce between ML and DL
Output: Machine learning vs deep learning

Input: what is Apple
Output: Apple

Return only the optimized search query.
"""


VALIDATION_PROMPT = """
You are a search intent validator.

Compare the original user question with the
optimized search query.

Check whether they refer to the same topic,
entities, concepts and information requirements.

Reject the optimized query if it:
- Changes the original topic.
- Introduces a different technical concept.
- Removes important context.
- Makes an unsupported assumption.

Agentic AI and Artificial General Intelligence
are different concepts.

Return only VALID or INVALID.
"""

async def rewrite_query(query):
    try:
        response = await client.chat.completions.create(
            model = MODEL,
            messages=[
                {
                    "role":"system",
                    "content":QUERY_PROMPT
                },
                {
                    "role":"user",
                    "content":query
                }
            ],
            temperature=0.1,
            reasoning_effort="low",
            max_completion_tokens=512
        )
        optimized_query = (
            response.choices[0].message.content or ""
        ).strip()

        if not optimized_query:
            return query
        validation = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role":"system",
                    "content":VALIDATION_PROMPT
                },
                {
                    "role":"user",
                    "content":f"""
Original Question:
{query}

Optimized Query:
{optimized_query}
"""
                }
            ],
            temperature=0,
            reasoning_effort="low",
            max_completion_tokens=512
        )

        verdit = (
            validation.choices[0].message.content or ""
        ).strip().upper()

        if verdit == "VALID":
            print("Query intent validated. ")
            return optimized_query
        print("Query rejected: ", optimized_query)
        print("using original query.")
        return query
    except Exception as e :
        print("Query Processing failed: ", e)
        return query
    