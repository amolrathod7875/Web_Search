
from crawl4ai import (
    AsyncWebCrawler,
    CrawlerRunConfig
)

from crawl4ai.async_dispatcher import (
    MemoryAdaptiveDispatcher,
    RateLimiter
)

from crawl4ai.content_filter_strategy import (
    BM25ContentFilter
)

from crawl4ai.markdown_generation_strategy import (
    DefaultMarkdownGenerator
)


async def crawl_web(query, search_results):

    urls = list(dict.fromkeys(
        item["url"] for item in search_results
    ))

    if not urls:
        return []

    url_map = {
        item["url"]: item
        for item in search_results
    }

    bm25_filter = BM25ContentFilter(
        user_query=query,
        bm25_threshold=1.0
    )

    config = CrawlerRunConfig(

        excluded_tags=[
            "nav",
            "footer",
            "header"
        ],

        markdown_generator=DefaultMarkdownGenerator(
            content_filter=bm25_filter
        ),

        stream=False
    )

    dispatcher = MemoryAdaptiveDispatcher(

        memory_threshold_percent=80.0,

        max_session_permit=5,

        rate_limiter=RateLimiter(
            base_delay=(1.0, 2.0),
            max_retries=2
        )
    )

    print(f"Crawling {len(urls)} websites concurrently...")

    async with AsyncWebCrawler() as crawler:

        results = await crawler.arun_many(

            urls=urls,
            config=config,
            dispatcher=dispatcher
        )

    sources = []

    for result in results:

        if not result.success:

            print("Failed:", result.url)
            continue

        if not result.markdown:
            continue

        content = result.markdown.fit_markdown

        if not content or not content.strip():

            print("No relevant content:", result.url)
            continue

        original = url_map.get(result.url, {})

        sources.append({

            "id": len(sources) + 1,

            "title": original.get(
                "title", result.url
            ),

            "url": (
                getattr(result, "redirected_url", None)
                or result.url
            ),

            "content": content[:5000]
        })

        print("Extracted:", result.url)
        print("Content length:", len(content))

    return sources