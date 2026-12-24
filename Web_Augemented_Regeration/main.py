import asyncio
import time

from seach import search_web
from crawl import crawl_web
from llm import generate_answer

async def main() :
    print("-"* 60)
    while True:
        query = input("\nYou : ").strip()
        if query.lower() in ["exit", "quit"]:
            print("GoodBye")
            break
        if not query :
            continue
        start_time = time.perf_counter()
        try:
            print("\nSearching the Internet . . . .")
            results = await search_web(query)

            if not results:
                print("No search results found ")
                continue

            print(f"Found {len(results)} websites")

            print("\n Extracting website content . . . .")
            sources = await crawl_web(query, results)

            if not sources :
                print("No relevant content found. ")
                continue

            print("\nGenerating Answer . . . .")
            answer = await generate_answer(query, sources)

            print("\nAI:")
            print(answer)

            print("\nSources:")
            for source in sources:
                print(f"[{source['id']}]{source['title']}")
                print(source['url'])
            elpased = time.perf_counter() - start_time 
            print(f"\nResponse time : {elpased:.2f} seconds")
        except Exception as e :
            print("Error : ", e)
        print("-" * 60)
if __name__ == "__main__":
    asyncio.run(main())