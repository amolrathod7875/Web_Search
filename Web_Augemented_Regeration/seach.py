import asyncio
from ddgs import DDGS
from urllib.parse import urljoin, urlparse, parse_qs

def clean_url(url):
    url = urljoin("https://duckduckgo.com/", url)
    parsed = urlparse(url)
    if parsed.hostname in (
        "duckduckgo.com",
        "html.duckduckgo.com"
    ):
        params = parse_qs(parsed.query)
        if "uddg" in params:
            url = params['uddg'][0]
    return url

async def search_web(query, max_results=5):
    for attempt in range(5):
        try:
            results = await asyncio.to_thread(
                DDGS(timeout=30).text,
                query,
                max_results=max_results,
                backend="duckduckgo"
            )

            sources = [] 
            visited = set()

            for item in results:
                url = clean_url(item["href"])
                parsed = urlparse(url)

                if parsed.scheme not in ("http", "https"):
                    continue
                if not parsed.hostname or url in visited:
                    continue
                visited.add(url)
                sources.append({
                    "title":item['title'],
                    "url":url,
                    "snippet":item.get("body", "")
                })
            if sources:
                return sources
        except Exception as e :
            print(f"Search Attemmp {attempt + 1 } failed : {e}")

        if attempt < 4 :
            await asyncio.sleep(2 ** attempt)
    return [] 