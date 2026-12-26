"""Conservative search URL normalization. Never guess opaque destinations."""
import base64
import binascii
import ipaddress
from urllib.parse import urljoin, urlsplit, parse_qs
from fusion import url_key


def is_duck_host(host):
    return host == 'duckduckgo.com' or host.endswith('.duckduckgo.com')


def _family(url):
    p = urlsplit(url)
    host = (p.hostname or '').lower().rstrip('.')
    path = p.path.casefold().rstrip('/')
    if is_duck_host(host) and (path.startswith('/go/') or path in ('/l', '/redirect', '/y.js', '/html', '/lite', '')):
        return 'duckduckgo'
    if host in ('google.com','www.google.com','google.co.in','www.google.co.in','google.co.uk','www.google.co.uk') and path in ('/url','/search','/aclk',''):
        return 'google'
    if host in ('bing.com','www.bing.com','cn.bing.com') and path in ('/ck/a','/aclick','/search',''):
        return 'bing'
    return None


def is_search_wrapper(url):
    return _family(url) is not None


def _validate(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError('missing URL')
    url = url.strip()
    if any(c.isspace() or ord(c) < 32 for c in url) or '\\' in url:
        raise ValueError('malformed URL')
    try:
        url_key(url)
        host = (urlsplit(url).hostname or '').lower().rstrip('.')
    except (TypeError, ValueError):
        raise ValueError('invalid HTTP URL') from None
    if host in ('localhost','localhost.localdomain') or host.endswith(('.local','.localhost','.internal')) or '.' not in host and ':' not in host:
        raise ValueError('nonpublic hostname')
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not ip.is_global:
            raise ValueError('nonpublic IP address')
    return url


def clean_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError('missing URL')
    url = url.strip()
    if url.startswith('//'):
        url = 'https:' + url
    elif url.startswith(('/l?', '/l/?', '/go/', '/redirect?')):
        url = urljoin('https://duckduckgo.com/',url)
    for _ in range(4):
        url = _validate(url)
        family = _family(url)
        if not family:
            return url
        p = urlsplit(url)
        params = parse_qs(p.query)
        target = None
        if family == 'duckduckgo' and p.path.rstrip('/') in ('/l','/redirect'):
            target = (params.get('uddg') or [None])[0]
        elif family == 'google' and p.path.rstrip('/') == '/url':
            target = (params.get('url') or params.get('q') or [None])[0]
        elif family == 'bing' and p.path.rstrip('/') == '/ck/a':
            target = (params.get('u') or [None])[0]
            if target and target.startswith('a1'):
                encoded = target[2:]
                try:
                    target = base64.b64decode(encoded + '=' * (-len(encoded) % 4), altchars=b'-_',validate=True).decode('utf-8')
                except (ValueError, UnicodeError, binascii.Error):
                    target = None
        if not target:
            raise ValueError(f'unresolved {family} search/redirect URL')
        # Explicit absolute destination only. Never decode opaque go/v1 tokens.
        url = target
    raise ValueError('nested redirect limit')


def result_url(row):
    """Try explicit URL fields only; never invent a URL from title or snippet."""
    if not isinstance(row, dict):
        raise ValueError('invalid result record')
    errors = []
    for field in ('href','url','link'):
        if row.get(field):
            try:
                return clean_url(row[field])
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))
    raise ValueError(errors[0] if errors else 'missing URL fields')


def usable_page(url, content):
    try:
        _validate(url)
        if is_search_wrapper(url):
            return False
    except (ValueError, TypeError):
        return False
    text = ' '.join(content.split())
    if len(text) < 60 or len(text.split()) < 8:
        return False
    if len(text) < 400 and any(x in text.casefold() for x in (
        'enable javascript to continue', 'verify you are human', 'checking your browser',
        'access denied', 'just a moment', 'redirecting to')):
        return False
    return True
