"""Crawl once; retain broad cleaned Markdown for global passage ranking."""
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from freshness import source_metadata, temporal_window
from source_quality import source_hint
from web_urls import is_search_wrapper, usable_page
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher, RateLimiter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator


def extract_content(markdown):
    if isinstance(markdown, str):
        return markdown.strip()
    if markdown is None:
        return ''
    for field in ('raw_markdown', 'fit_markdown'):
        value = getattr(markdown, field, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ''


async def crawl_web(query, search_results):
    urls = list(dict.fromkeys(item['url'] for item in search_results if not is_search_wrapper(item['url'])))
    if not urls:
        return []
    url_map = {item['url']:item for item in search_results}
    cache = {}
    if temporal_window(query):
        from crawl4ai import CacheMode
        cache['cache_mode'] = CacheMode.BYPASS
    config = CrawlerRunConfig(**cache, excluded_tags=['nav','footer','header'],
                              markdown_generator=DefaultMarkdownGenerator(), stream=False)
    dispatcher = MemoryAdaptiveDispatcher(memory_threshold_percent=80.0,
        max_session_permit=5, rate_limiter=RateLimiter(base_delay=(1.0,2.0), max_retries=2))
    print(f'Crawling {len(urls)} websites concurrently...')
    async with AsyncWebCrawler() as crawler:
        results = await crawler.arun_many(urls=urls, config=config, dispatcher=dispatcher)
    sources = []
    for result in results:
        if not result.success:
            print('Failed:', result.url)
            continue
        content = extract_content(result.markdown)
        if not content:
            continue
        original = url_map.get(result.url, {})
        url = getattr(result,'redirected_url',None) or result.url
        if not usable_page(url, content):
            print('Skipped unusable page (redirect, challenge or very short content):', len(content), 'characters')
            continue
        metadata = source_metadata(result,url)
        page_meta = getattr(result,'metadata',None)
        title = page_meta.get('title') if isinstance(page_meta,dict) else None
        sources.append({'id':len(sources)+1, 'title':title or original.get('title',result.url),
                        'url':url, 'content':content, **metadata,
                        'source_hint':source_hint(url)})
        print('Extracted:', result.url, '| characters:', len(content))
    return sources
