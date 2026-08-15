import httpx

response = httpx.get(
    "https://api.myscheme.gov.in/search/v6/schemes",
    params={
    "lang": "en",       # from  lang=en
    "q": "[]",          # from  q=%5B%5D  → decoded
    "keyword": "",    # from  keyword=scholarship
    "sort": "",       # from  sort=      ← note: nothing after the = sign
    "from": 0,       # from  from=0
    "size": 10,       # from  size=10
     },
    headers={"x-api-key": "tYTy5eEhlu9rFjyxuCr7ra7ACp4dv1RH8gWuHTDc", "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36", "Origin": "https://www.myscheme.gov.in",
    "Referer": "https://www.myscheme.gov.in/", "accept": "application/json"},
    timeout=30,
)
print(response.status_code)
print(response.json())
print(response.json().keys())