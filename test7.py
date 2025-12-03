import pandas as pd
from gensim.models import Word2Vec
import os
import warnings
import logging

# 彻底关闭所有警告
warnings.filterwarnings('ignore')
logging.getLogger('gensim').setLevel(logging.ERROR)

# 加载数据
data_folder = 'amazon-reviews'
train_file = os.path.join(data_folder, 'train_part_2.csv')
df = pd.read_csv(train_file)

print(f"数据形状: {df.shape}")

# 使用第三列作为评论文本
text_column = 'This is one of my favorite Edgar Allen Poe poem. I would recommend this to anyone who enjoys his work'

# 准备训练数据 - 只取前10000条
text_data = df[text_column].dropna().head(10000).tolist()  # 只取1万条
sentences = [str(text).lower().split() for text in text_data]

print(f"使用数据量: {len(sentences)} 个句子 (大幅减少数据量)")

# 训练Word2Vec模型（使用更简单的参数）
print("开始训练词向量...")
model = Word2Vec(
    sentences=sentences,
    vector_size=50,    # 减少向量维度
    window=3,          # 减小窗口
    min_count=2,       # 降低词频要求
    workers=1,         # 单线程
    sg=1,
    epochs=5           # 减少训练轮数
)

# 保存模型
model.save("amazon_word2vec.model")
print("词向量构建完成！")
print(f"词汇表大小: {len(model.wv.key_to_index)}")

# 测试模型
print("\n模型测试 - 查找相似词:")
test_words = ['good', 'great', 'bad', 'love', 'product', 'amazon']
for word in test_words:
    if word in model.wv.key_to_index:
        similar = model.wv.most_similar(word, topn=3)
        print(f"与 '{word}' 相似的词: {similar}")
    else:
        print(f"'{word}' 不在词汇表中")