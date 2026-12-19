"""把 blog/probability/meta.json 中的文章渲染成页面，并同步主页的「高维概率」专题。

用法（在项目根目录 personal-homepage/ 下）：
    python build_probability.py

输入：
    blog/probability/meta.json    专题元信息 + 文章顺序、标题、简介、渲染开关
    blog/<slug>.md                每篇文章的 Markdown 源文件

输出：
    dist/blog/<slug>.html         文章阅读页（公式由 MathJax 运行时渲染）
    dist/blog/probability/index.html   「高维概率」专题首页
    dist/content.js               末尾新增一个「高维概率」专题数据块

渲染逻辑直接复用 build_blog.py，保证与「优化」专题的页面风格一致。
content.js 中三个专题各管各的标记块：John Lee（build_notes.py）、
优化（build_blog.py）、高维概率（本脚本），互不覆盖，运行顺序不限。
"""

from html import escape
from pathlib import Path
import json

import build_blog as bb

root = Path(__file__).resolve().parent
META = json.loads((root / 'blog' / 'probability' / 'meta.json').read_text(encoding='utf-8'))
TOPIC = META['topic']
ARTICLES = META['articles']

TOPIC_BEGIN = '\n// --- BEGIN 高维概率专题：由 build_probability.py 生成，请勿手工改动 ---\n'
TOPIC_END = '// --- END 高维概率专题 ---\n'


def render_topic_index():
    toc = ''.join(
        '<li><a href="../%s.html">%s</a></li>' % (
            a['slug'], escape(a['title'], quote=True))
        for a in ARTICLES)
    series = ''.join(
        '<li><a href="../{slug}.html"><span class="series-no">{no:02d}</span>'
        '<span class="series-main"><strong>{title}</strong><small>{desc}</small></span>'
        '<span class="series-arrow">阅读 →</span></a></li>'.format(
            slug=a['slug'], no=i, title=escape(a['title']),
            desc=escape(a['description']))
        for i, a in enumerate(ARTICLES, start=1))
    html = bb.TOPIC_PAGE.format(
        title=escape(TOPIC['title']),
        kicker=escape(TOPIC['kicker']),
        description=escape(TOPIC['description'], quote=True),
        count=len(ARTICLES), toc=toc, series=series)
    out = root / 'dist' / 'blog' / 'probability' / 'index.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print('Generated probability/index.html: %d 篇文章' % len(ARTICLES))


def sync_content_js():
    """把「高维概率」专题插到 topics 数组中「优化」之后，幂等且不碰其他标记块。"""
    path = root / 'dist' / 'content.js'
    source = path.read_text(encoding='utf-8')

    topic = {
        'title': TOPIC['title'],
        'english': TOPIC['english'],
        'description': TOPIC['description'],
        'url': TOPIC['url'],
        'notes': [
            {'title': a['title'], 'description': a['description'],
             'url': 'blog/%s.html' % a['slug']}
            for a in ARTICLES
        ],
    }
    payload = json.dumps(topic, ensure_ascii=False, indent=2).replace('\n', '\n  ')
    title_lit = json.dumps(TOPIC['title'], ensure_ascii=False)
    opt_lit = json.dumps('优化', ensure_ascii=False)
    block = (
        TOPIC_BEGIN
        + '// 幂等插入：先移除同名项，再放到「优化」专题之后\n'
        + 'window.HOMEPAGE.topics = (function () {\n'
        + '  var topics = (window.HOMEPAGE.topics || []).filter(t => t.title !== ' + title_lit + ');\n'
        + '  var topic = ' + payload + ';\n'
        + '  var i = topics.findIndex(t => t.title === ' + opt_lit + ');\n'
        + '  topics.splice(i >= 0 ? i + 1 : topics.length, 0, topic);\n'
        + '  return topics;\n'
        + '})();\n'
        + TOPIC_END
    )

    if TOPIC_BEGIN in source and TOPIC_END in source:
        start = source.index(TOPIC_BEGIN)
        stop = source.index(TOPIC_END) + len(TOPIC_END)
        source = source[:start] + block + source[stop:]
    else:
        source = source.rstrip('\n') + '\n' + block
    path.write_text(source, encoding='utf-8')
    print('Synced content.js: 高维概率专题（%d 篇文章）' % len(ARTICLES))


def main():
    for article in ARTICLES:
        bb.render_article(article)
    render_topic_index()
    sync_content_js()


if __name__ == '__main__':
    main()
