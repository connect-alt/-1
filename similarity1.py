from gensim.models import Word2Vec
from gensim.models import KeyedVectors
import warnings

warnings.filterwarnings('ignore')

print("=== 向量相似度计算实验 ===\n")

# 1. 加载Word2Vec模型并计算相似度
print("1. Word2Vec词向量相似度计算")
try:
    word_model = Word2Vec.load("amazon_word2vec.model")

    # 测试词列表
    test_words = ['good', 'great', 'bad', 'excellent', 'product', 'quality', 'price', 'service']
    available_words = [word for word in test_words if word in word_model.wv.key_to_index]

    print(f"可用测试词: {available_words}")
    print(f"词汇表大小: {len(word_model.wv.key_to_index)}")

    # 计算词对相似度
    print("\n词对相似度:")
    for i in range(len(available_words)):
        for j in range(i + 1, len(available_words)):
            word1, word2 = available_words[i], available_words[j]
            similarity = word_model.wv.similarity(word1, word2)
            print(f"  '{word1}' - '{word2}': {similarity:.4f}")

    # 查找相似词
    print("\n相似词查找:")
    for word in available_words[:4]:
        similar_words = word_model.wv.most_similar(word, topn=3)
        print(f"  与 '{word}' 最相似的词:")
        for similar, score in similar_words:
            print(f"    {similar}: {score:.4f}")

except FileNotFoundError:
    print("错误: 找不到amazon_word2vec.model文件，请先完成实验一")

# 2. 加载Node2Vec模型并计算相似度
print("\n2. Node2Vec节点向量相似度计算")
try:
    node_model = KeyedVectors.load_word2vec_format("linkedin_node2vec.model")

    # 获取节点进行测试
    nodes = list(node_model.key_to_index.keys())[:10]
    print(f"节点数量: {len(node_model.key_to_index)}")
    print(f"测试节点: {nodes[:5]}...")

    # 计算节点对相似度
    print("\n节点对相似度:")
    for i in range(min(5, len(nodes))):
        for j in range(i + 1, min(5, len(nodes))):
            node1, node2 = nodes[i], nodes[j]
            similarity = node_model.similarity(node1, node2)
            print(f"  '{node1}' - '{node2}': {similarity:.4f}")

    # 查找相似节点
    print("\n相似节点查找:")
    for node in nodes[:3]:
        similar_nodes = node_model.most_similar(node, topn=3)
        print(f"  与 '{node}' 最相似的节点:")
        for similar, score in similar_nodes:
            print(f"    {similar}: {score:.4f}")

except FileNotFoundError:
    print("错误: 找不到linkedin_node2vec.model文件，请先完成实验二")

print("\n=== 相似度计算完成 ===")