import asyncio
from ddgs import DDGS
from crawl4ai import AsyncWebCrawler


async def main():
    query = input("Enter your Question :")

    results = DDGS().text(query, max_results=5)

    urls = [result["href"] for result in results]

    async with AsyncWebCrawler() as crawler:

        for url in urls:
            print(f"\nReading: {url}")
            result = await crawler.arun(url=url)

            if result.success :
                print(result.markdown.raw_markdown[:2000])
            else:
                print("Extraction Failed : ",  result.error_message)
            print("-" * 60 )
asyncio.run(main())