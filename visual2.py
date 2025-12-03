import pandas as pd
from gensim.models import Word2Vec
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from wordcloud import WordCloud
import numpy as np

# 加载模型
print("加载Word2Vec模型...")
model = Word2Vec.load("amazon_word2vec.model")
print(f"词汇表大小: {len(model.wv.key_to_index)}")

# 1. 词向量t-SNE可视化
print("生成词向量可视化...")
words = list(model.wv.key_to_index.keys())[:80]  # 取80个词
word_vectors = np.array([model.wv[word] for word in words])  # 转换为numpy数组

# 检查数据
print(f"词向量形状: {word_vectors.shape}")

tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(words)-1))
vectors_2d = tsne.fit_transform(word_vectors)

plt.figure(figsize=(14, 10))
plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.6, s=50)

# 只标注部分词避免过于拥挤
for i, word in enumerate(words):
    if i % 5 == 0:  # 每5个词标注一个
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]),
                    fontsize=9, alpha=0.8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.3))

plt.title('Word2Vec 词向量分布 (t-SNE)', fontsize=16)
plt.xlabel('t-SNE 维度 1')
plt.ylabel('t-SNE 维度 2')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('word2vec_tsne.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. 词云
print("生成词云...")
all_text = ' '.join(list(model.wv.key_to_index.keys())[:200])  # 取前200个词

wordcloud = WordCloud(
    width=1200, height=800,
    background_color='white',
    max_words=150,
    colormap='plasma',
    contour_width=1,
    contour_color='steelblue'
).generate(all_text)

plt.figure(figsize=(15, 10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Amazon评论高频词汇云', fontsize=18, pad=20)
plt.tight_layout()
plt.savefig('amazon_wordcloud.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 高频词条形图
print("生成高频词统计图...")
# 获取词频信息
word_freq = []
for word in model.wv.key_to_index.keys():
    count = model.wv.get_vecattr(word, "count")
    word_freq.append((word, count))

word_freq.sort(key=lambda x: x[1], reverse=True)

top_words = word_freq[:20]
words, freqs = zip(*top_words)

plt.figure(figsize=(12, 8))
plt.barh(range(len(words)), freqs, color='skyblue')
plt.ylabel('词汇')
plt.xlabel('词频')
plt.title('Top 20 高频词')
plt.yticks(range(len(words)), words)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('word_frequency.png', dpi=300, bbox_inches='tight')
plt.show()

print("所有可视化完成！")