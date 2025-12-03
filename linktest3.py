import pandas as pd

# 方法1：使用正确的参数
try:
    df = pd.read_csv('linkedin-job-postings/postings.csv',
                     on_bad_lines='skip',
                     encoding='latin-1')  # 使用latin-1编码
    print(f"方法1成功，数据形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
except Exception as e:
    print(f"方法1失败: {e}")

# 如果方法1失败，使用方法2
if 'df' not in locals():
    try:
        # 只读取前10000行来测试
        df = pd.read_csv('linkedin-job-postings/postings.csv',
                         nrows=10000,
                         encoding='latin-1')
        print(f"方法2成功，数据形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
    except Exception as e:
        print(f"方法2失败: {e}")

# 显示数据信息
if 'df' in locals():
    print("\n数据预览:")
    print(df.head(2))
    print("\n数据类型:")
    print(df.dtypes)
    print("\n各列非空值数量:")
    print(df.count())