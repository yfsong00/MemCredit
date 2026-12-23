"""Batched Wikipedia requests using the MemSearcher retriever API."""
import json
import os
from collections import defaultdict

import requests


def batch_search(tool_calls):
    results = [''] * len(tool_calls)
    groups = defaultdict(list)
    for i, call in enumerate(tool_calls):
        try:
            args = json.loads(call)['arguments']
            query = args.get('query', '')
            top_n = int(args.get('top_n') if args.get('top_n') is not None else 10)
        except (ValueError, KeyError, TypeError, AttributeError):
            results[i] = 'Parse tool call failed'
            continue
        if not query:
            results[i] = 'invalid query'
            continue
        groups[top_n].append((i, query))
    base = os.environ.get('SEARCH_URL', 'http://127.0.0.1:8000').rstrip('/')
    if base.endswith('/search'):
        base = base[:-len('/search')]
    for top_n, queries in groups.items():
        for start in range(0, len(queries), 32):
            chunk = queries[start:start + 32]
            response = requests.post(
                base + '/batch_search',
                json={'query': [q for _, q in chunk], 'top_n': top_n, 'return_score': False},
                timeout=120,
            )
            response.raise_for_status()
            documents = response.json()
            if len(documents) != len(chunk):
                raise ValueError('Retriever returned a different number of query results')
            for (i, _), docs in zip(chunk, documents):
                results[i] = '\\n\\n'.join(str(doc['contents']) for doc in docs).strip()
    return results
