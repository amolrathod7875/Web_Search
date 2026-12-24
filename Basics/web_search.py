import asyncio
from ddgs import DDGS
from crawl4ai import AsyncWebCrawler
from crawl4ai import CrawlerRunConfig
from crawl4ai.content_filter_strategy import BM25ContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator


async def main():
    query = input("Enter your Question :")

    results = None
    for _ in range(5):
        try:
            results = DDGS(timeout=30).text(query, max_results=5)
            if results:
                break
        except Exception:
            results = None
    if not results:
        raise RuntimeError("No search results found")


    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['title']}")
        print(result["href"])
        print(result['body'])
    bm25_filter = BM25ContentFilter(
        user_query=query,
        bm25_threshold=1.0
    )

    config = CrawlerRunConfig(
        excluded_tags=["nav", "footer", "header"],
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=bm25_filter
        )
    )

    async with AsyncWebCrawler() as crawler:
        for item in results:
            print("\nReading : ", item["href"])
            result = await crawler.arun(
                url=("https://duckduckgo.com" + item["href"] if item["href"].startswith("/") else item["href"]), 
                config=config
            )

            if result.success and result.markdown:
                content = result.markdown.fit_markdown
                if content:
                    print(content[:3000])
                else:
                    print("No relevant Content Found")
            else:
                print("Execution failed :", 
                      result.error_message)
            print("-" * 60)
asyncio.run(main())