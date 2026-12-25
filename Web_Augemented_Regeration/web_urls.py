"""Reject known unresolved search wrappers without inventing destination URLs."""
from urllib.parse import urljoin, urlsplit, parse_qs
from fusion import url_key


def is_duck_host(host):
    return host == 'duckduckgo.com' or host.endswith('.duckduckgo.com')


def is_search_wrapper(url):
    p = urlsplit(url)
    host = p.hostname or ''
    path = p.path.casefold()
    return is_duck_host(host) and (path.startswith('/go/') or path.rstrip('/') in ('/l', '/redirect'))


def clean_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError('Missing URL')
    url = urljoin('https://duckduckgo.com/', url.strip())
    # Unwrap only explicit DuckDuckGo destination parameters. Opaque go/v1
    # tokens cannot safely be decoded into an article URL.
    for _ in range(3):
        p = urlsplit(url)
        if not is_duck_host(p.hostname or '') or not is_search_wrapper(url):
            break
        target = parse_qs(p.query).get('uddg')
        if not target:
            break
        url = target[0]
    url_key(url)
    if is_search_wrapper(url):
        raise ValueError('Unresolved DuckDuckGo redirect')
    return url


def usable_page(url, content):
    try:
        url_key(url)
        if is_search_wrapper(url):
            return False
    except (ValueError, TypeError):
        return False
    # Weak quality floor; a successful fetch is not necessarily an article.
    text = ' '.join(content.split())
    if len(text) < 60 or len(text.split()) < 8:
        return False
    if len(text) < 400 and any(x in text.casefold() for x in (
        'enable javascript to continue', 'verify you are human', 'checking your browser',
        'access denied', 'just a moment', 'redirecting to')):
        return False
    return True
