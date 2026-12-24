from crawl4ai import AsyncWebCrawler
from crawl4ai import CrawlerRunConfig
from crawl4ai.content_filter_strategy import BM25ContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

async def crawl_web(query, search_results):
    bm25_filter = BM25ContentFilter(
        user_query=query, 
        bm25_threshold=1.0
    )
    config = CrawlerRunConfig(
        excluded_tags=["nav", "footer", "header"],
        markdown_generator= DefaultMarkdownGenerator(
            content_filter = bm25_filter
        )
    )

    sources = [] 

    async with AsyncWebCrawler() as crawler:
        for item in search_results:
            print("Reading:", item['url'])
            try:
                result = await crawler.arun(
                    url = item['url'],
                    config=config
                )
                if result.success and result.markdown:
                    content = result.markdown.fit_markdown
                    if content and content.strip():
                        sources.append({
                            "id":len(sources) + 1 ,
                            "title" : item['title'],
                            "url":result.url,
                            "content":content[:5000]
                        })
                else:
                    print("Crawl Failed :", result.error_message)
            except Exception as e :
                print(f"Error : {e}")
    return sources 