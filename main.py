import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
STOP = ENGLISH_STOP_WORDS.union('edu com org net article writes wrote don'.split())
K = 5


def tokens(text):
    return [w for w in re.findall(r'[a-z]{3,}', text.lower()) if w not in STOP]


def prepare(text):
    header, _, body = text.replace('\r', '').partition('\n\n')
    match = re.search(r'^Subject:[ \t]*(.*)$', header, re.M | re.I)
    title = match[1] if match else ''
    # Отбрасываем подпись, цитаты, адреса и вводные строки ответов.
    lines = []
    for line in body.splitlines():
        if line.strip() == '--':
            break
        if not re.search(r'^\s*([>|:]|In article\b)|writes:\s*$', line, re.I):
            lines.append(line)
    clean = re.sub(r'\S*@\S*|https?://\S+', ' ', ' '.join(lines))
    return title, tokens(clean)


def textrank(words):
    graph = nx.Graph()
    graph.add_nodes_from(words)
    # Окно из четырёх слов. Повторная встреча усиливает связь.
    for i, a in enumerate(words):
        for b in words[i + 1:i + 4]:
            if a != b:
                old = graph.get_edge_data(a, b, default={}).get('weight', 0)
                graph.add_edge(a, b, weight=old + 1)
    return nx.pagerank(graph, alpha=0.85, weight='weight', max_iter=500)


def top(scores):
    return sorted(scores, key=lambda w: (-scores[w], w))[:K]


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / 'corpus.csv').open(encoding='utf-8-sig', newline='') as f:
        docs = [prepare(row['text']) for row in csv.DictReader(f)]

    # Векторизатор получает только очищенные тела сообщений.
    model = TfidfVectorizer(analyzer=str.split)
    matrix = model.fit_transform(' '.join(ws) for _, ws in docs).tocsr()
    names = model.get_feature_names_out()
    hits = {'TextRank': 0, 'TF-IDF': 0}
    eligible = 0
    rows = []
    for i, (title, words) in enumerate(docs):
        start, end = matrix.indptr[i:i + 2]
        weights = dict(zip(names[matrix.indices[start:end]], matrix.data[start:end]))
        keys = {'TextRank': top(textrank(words)), 'TF-IDF': top(weights)}
        # Проверяем только случаи, где совпадение в принципе возможно.
        target = set(tokens(title)).intersection(words)
        eligible += bool(target)
        row = [i, title, len(words), ', '.join(sorted(target))]
        for method, result in keys.items():
            overlap = target.intersection(result)
            hits[method] += bool(overlap)
            row.extend([', '.join(result), ', '.join(sorted(overlap))])
        rows.append(row)

    with (OUT / 'keywords.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'subject', 'tokens', 'target', 'TextRank',
                         'TR_match', 'TF-IDF', 'TF_match'])
        writer.writerows(rows)

    lines = [f'Документов: {len(docs)}', f'Словарь: {len(names)}',
             f'Непустых текстов: {sum(bool(r[2]) for r in rows)}',
             f'Для проверки по заголовку: {eligible}']
    fig, ax = plt.subplots(figsize=(7, 2.4))
    bars = ax.barh(list(hits), list(hits.values()), color=['#215677', '#238477'])
    labels = []
    for method, count in hits.items():
        rate = f'{count / eligible:.1%}' if eligible else 'нет данных'
        labels.append(f'{count} ({rate})')
        lines.append(f'{method}: {count} из {eligible} ({rate})')
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(xlim=(0, max(eligible, 1) * 1.25), xlabel='Число сообщений',
           title=f'Хотя бы одно совпадение с заголовком в топ-{K}')
    fig.tight_layout()
    fig.savefig(OUT / 'comparison.png', dpi=180)
    plt.close(fig)
    summary = '\n'.join(lines)
    print(summary)
    (ROOT / 'results.txt').write_text(summary + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
