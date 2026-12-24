
from llm import client, MODEL


QUERY_PROMPT = """
You are an intelligent web search query optimizer.

Your task is to convert the user's question into
an effective search engine query.

Rules:
1. Correct spelling and grammatical mistakes.
2. Remove unnecessary conversational words.
3. Preserve the original meaning.
4. Expand abbreviations when their meaning is clear.
5. Preserve important names, dates and numbers.
6. Do not invent information.
7. Do not answer the question.

Return only the optimized search query.
Do not provide explanations, headings or quotes.
"""


async def rewrite_query(query):

    try:

        response = await client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "system",
                    "content": QUERY_PROMPT
                },
                {
                    "role": "user",
                    "content": query
                }
            ],

            temperature=0.1,
            reasoning_effort="low",
            max_completion_tokens=512
        )

        optimized_query = (
            response.choices[0].message.content or ""
        ).strip()

        return optimized_query or query

    except Exception as e:

        print("Query rewriting failed:", e)

        return query
