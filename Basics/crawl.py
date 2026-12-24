import asyncio

from crawl4ai import AsyncWebCrawler

async def main ():
    url = input("Enter Website Url : ")
    async with AsyncWebCrawler() as crawler:
        result =  await crawler.arun(url=url)

        if result.success:
            print(result.markdown.raw_markdown)
        else:
            print(result.error_message)
asyncio.run(main())