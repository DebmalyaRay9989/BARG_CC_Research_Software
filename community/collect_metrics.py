# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Read public metrics without credentials or downloading release assets."""
import datetime
import json
import urllib.request

REPO = 'https://api.github.com/repos/DebmalyaRay9989/BARG_CC_Research_Software'
URLS = {'github': REPO, 'contributors': REPO+'/contributors?per_page=100',
        'pypi': 'https://pypistats.org/api/packages/bargcc/recent',
        'release': REPO+'/releases/tags/mloss-v4.1-evidence'}


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'BARGCC-Community-Audit', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def main():
    output = {'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'sources': URLS, 'data': {}, 'errors': {}}
    for key, url in URLS.items():
        try:
            data = fetch(url)
            if key == 'github':
                data = {k: data.get(k) for k in ('stargazers_count','forks_count','subscribers_count','open_issues_count')}
            elif key == 'contributors':
                data = {'first_page_only': True, 'entries': [{'login': x['login'], 'contributions': x['contributions']} for x in data]}
            elif key == 'pypi':
                data = data['data']
            else:
                data = [{k: a.get(k) for k in ('name','size','download_count')} for a in data['assets']]
            output['data'][key] = data
        except Exception as exc:
            output['data'][key] = None
            output['errors'][key] = str(exc)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
