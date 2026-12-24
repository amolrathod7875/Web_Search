
import asyncio
import time

from query import rewrite_query
from search import multi_query_search
from ranking import rank_websites
from crawl import crawl_web
from evidence import select_evidence
from llm import generate_answer

from verification import verify_and_repair
from citations import get_cited_sources


async def main():

    print("-" * 60)
    print("AI WEB SEARCH ENGINE V5")
    print("-" * 60)

    while True:

        query = input("\nYou: ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        if not query:
            continue

        total_start = time.perf_counter()

        try:

            # STEP 1: Query rewriting

            start = time.perf_counter()

            print("\nUnderstanding your question...")

            optimized_query = await rewrite_query(query)

            query_time = time.perf_counter() - start

            print("Original Query:", query)
            print("Optimized Query:", optimized_query)


            # STEP 2: Multi-query search

            start = time.perf_counter()

            print("\nSearching the internet...")

            results = await multi_query_search(
                queries=[query, optimized_query],
                max_results=5
            )

            search_time = time.perf_counter() - start

            if not results:
                print("No websites found.")
                continue


            # STEP 3: Website ranking

            start = time.perf_counter()

            print("\nRanking websites...")

            ranked_results = await rank_websites(
                query=query,
                results=results,
                top_k=5
            )

            ranking_time = time.perf_counter() - start

            if not ranked_results:
                print("No relevant websites.")
                continue


            # STEP 4: Parallel crawling

            start = time.perf_counter()

            print("\nExtracting website content...")

            sources = await crawl_web(
                optimized_query,
                ranked_results
            )

            crawl_time = time.perf_counter() - start

            if not sources:
                print("No content extracted.")
                continue


            # STEP 5: Evidence selection

            start = time.perf_counter()

            print("\nSelecting relevant evidence...")

            evidence = select_evidence(
                query=query,
                optimized_query=optimized_query,
                sources=sources,
                top_k=10,
                max_per_source=3
            )

            evidence_time = time.perf_counter() - start

            if not evidence:
                print("Insufficient relevant evidence.")
                continue


            # STEP 6: Generate draft answer

            start = time.perf_counter()

            print("\nGenerating preliminary answer...")

            answer = await generate_answer(
                query,
                evidence
            )

            llm_time = time.perf_counter() - start


            # STEP 7: Verify and correct answer

            start = time.perf_counter()

            print("\nVerifying factual accuracy...")

            verified_result = await verify_and_repair(
                query=query,
                answer=answer,
                sources=evidence,
                max_revisions=1
            )

            verification_time = (
                time.perf_counter() - start
            )

            final_answer = verified_result["answer"]


            # STEP 8: Display final answer

            print("\nAI:\n")
            print(final_answer)


            # STEP 9: Display only cited sources

            cited_sources = []

            if verified_result["verified"]:

                cited_sources = get_cited_sources(
                    final_answer,
                    evidence
                )

                print("\nCited Sources:")

                for source in cited_sources:

                    print(
                        f"[{source['id']}] "
                        f"{source['title']}"
                    )

                    print(source["url"])


            # STEP 10: Performance monitoring

            total_time = (
                time.perf_counter() - total_start
            )

            print("\n" + "=" * 50)
            print("PERFORMANCE ANALYSIS")
            print("=" * 50)

            print(f"Query rewriting : {query_time:.2f}s")
            print(f"DDGS search     : {search_time:.2f}s")
            print(f"Website ranking : {ranking_time:.2f}s")
            print(f"Crawling        : {crawl_time:.2f}s")
            print(f"Evidence ranking: {evidence_time:.2f}s")
            print(f"LLM generation  : {llm_time:.2f}s")
            print(f"Verification    : {verification_time:.2f}s")

            print("-" * 50)

            print(f"Total time      : {total_time:.2f}s")
            print(f"Websites found  : {len(results)}")
            print(f"Websites selected: {len(ranked_results)}")
            print(f"Websites crawled: {len(sources)}")
            print(f"Evidence sources: {len(evidence)}")
            print(f"Cited sources   : {len(cited_sources)}")
            print(f"Verification    : {verified_result['verdict']}")
            print(f"Revisions       : {verified_result['revisions']}")

            print("=" * 50)

        except Exception as e:

            print("Error:", e)


if __name__ == "__main__":

    asyncio.run(main())
