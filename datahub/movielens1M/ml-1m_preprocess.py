import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from nltk.tokenize import RegexpTokenizer

# %%
# 一、加载文件，并join
df_ratings = pd.read_csv('./ratings.dat', sep='::', engine='python', names=['user_id', 'item_id', 'rating', 'time_stamp'])
df_user = pd.read_csv('./users.dat', sep='::', engine='python', names=['user_id', 'gender', 'age', 'occupation', 'zip-code'])
df_item = pd.read_csv('./movies.dat', sep='::', engine='python', names=['item_id', 'title', 'genres'])
df_ratings = df_ratings.join(df_user.set_index('user_id'), on='user_id')
df_ratings = df_ratings.join(df_item.set_index('item_id'), on='item_id')

# %%
# 二、特征预处理
# 1.把rating和gender都搞成0/1格式
df_ratings['rating'] = df_ratings['rating'].map(lambda x: 0 if x < 4 else 1) # 大于等于4分的，算正样本，否则算负样本
df_ratings['gender'] = df_ratings['gender'].map(lambda x: 0 if x == 'F' else 1)
# zip-code的重新编码
zip_codes = list(set(df_ratings['zip-code'])) # 去重，搞成一个list
zip_code2idx = {}
for idx, value in enumerate(zip_codes): # 重新编码为0~n
    zip_code2idx[value] = idx
df_ratings['zip-code'] = df_ratings['zip-code'].map(lambda x: zip_code2idx[x])
# 2.year，排序后重新编码为0~n
titles = df_ratings['title']
years = [title[-5:-1] for title in titles] # 把title里的year取出来
year_set = list(set(years))
year_set.sort() # 先排序
year2idx = {y: idx for idx, y in enumerate(year_set)} # 再重新编码为0到n
years = [year2idx[y] for y in years]
df_ratings['year'] = years
# genre，电影类型。转化为一个list特征（一个电影可能有不同的类型，先算拥有最多类型的电影的类型数，然后给每个类型分配一个id，这样就能得到一个类型list）
genres = df_ratings['genres']
genre2idx = {}
cnt = 1
res_genre = []
max_genre_len = 0
for genre in list(genres):
    l = genre.split('|')
    max_genre_len = max_genre_len if max_genre_len > len(l) else len(l)
    for e in l:
        if e not in genre2idx:
            genre2idx[e] = cnt
            cnt += 1
    res_genre.append([genre2idx[e] for e in l])
for genre in res_genre:
    genre.extend([0 for i in range(max_genre_len - len(genre))])
df_ratings['genres'] = res_genre

# %%
# 4.title特征，先分词，再建立词库，给每个词编号，再建立为list特征
# 先分词
tokenizer = RegexpTokenizer(r'\w+')
titles = df_ratings['title']
tokenized_titles = []
titles = [tokenizer.tokenize(str(title[:-6])) for title in list(titles)] # 做好分词
# 建立词库，给每个词编号
vocab = []
max_title_len = 0
for title in titles:
    vocab += title
    max_title_len = max_title_len if max_title_len > len(title) else len(title)
vocab = set(vocab) # 建立一个词库
word2idx = {word: idx for idx, word in enumerate(vocab)} # 给每个词编号
# 搞成list特征
res_title = []
for title in titles: # 处理每一行
    padding_title = [word2idx[word] for word in title] # 取出每个词的编号
    padding_title.extend([0 for i in range(max_title_len - len(title))]) # 题目长度不一样，先以最长的题目为准，不足的补0
    res_title.append(padding_title)
df_ratings['title'] = res_title

# %%
# 给所有特征列，reorder
orders = ['user_id', 'gender', 'age', 'occupation', 'zip-code', 'item_id', 'year', 'title', 'genres', 'time_stamp', 'rating']
df_ratings = df_ratings[orders]
description = [
    ('user_id', 1 + np.max(df_ratings['user_id']), 'spr'),
    ('gender', 1 + np.max(df_ratings['gender']), 'spr'),
    ('age', 1 + np.max(df_ratings['age']), 'spr'),
    ('occupation', 1 + np.max(df_ratings['occupation']), 'spr'),
    ('zip-code', 1 + np.max(df_ratings['zip-code']), 'spr'),
    ('item_id', 1 + np.max(df_ratings['item_id']), 'spr'),
    ('year', 1 + np.max(df_ratings['year']), 'spr'),
    ('title', 1 + np.max(list(df_ratings['title'])), 'seq'),
    ('genres', 1 + np.max(list(df_ratings['genres'])), 'seq'),
    ('time_stamp', -1, 'ctn'),
    ('rating', 2, 'label'),
    ('count', -1, 'ctn')
]

# %%
# 处理timestamp
# df_ratings['time_stamp']=pd.to_datetime(df_ratings['time_stamp'], unit='s', origin=pd.Timestamp('1972-07-01'))
# time_stamp = df_ratings['time_stamp']
# time_stamp_set = list(set(time_stamp))
# time_stamp_set.sort() # 先排序
# time_stamp2idx = {y: idx for idx, y in enumerate(time_stamp_set)} # 再重新编码为0到n
# time_stamp = [time_stamp2idx[y] for y in time_stamp]
# df_ratings['time_stamp'] = time_stamp

min_time_stamp = np.min(df_ratings['time_stamp'])
max_time_stamp = np.max(df_ratings['time_stamp'])

df_ratings['time_stamp'] = df_ratings['time_stamp'].map(lambda x: (x - min_time_stamp)/(max_time_stamp - min_time_stamp))
df_ratings = df_ratings.sort_values(by='time_stamp')

# %%
# 统计每个item的出现次数，并按照出现次数排序。用于分析是否长尾
user2count = df_ratings.groupby(['item_id']).size().reset_index(name='count').sort_values(by='count') # 计算每个item_id出现了几次，按照出现次数排序
item_ids = list(user2count['item_id'])
counts = np.array(user2count['count'])
plt.plot(np.arange(len(counts)), counts) # 第一个参数是横坐标（np.arange()：给出给定区间，均匀分布的值，这里给出0~3075的数字，代表3076个item_id），第二个是纵坐标，改item_id出现次数
np.arange(len(counts))

# %%
# 将每个item_id的出现次数作为特征
df_ratings = df_ratings.join(user2count.set_index('item_id'), on='item_id')
min_count = np.min(df_ratings['count'])
max_count = np.max(df_ratings['count'])
df_ratings['count'] = df_ratings['count'].map(lambda x: (x - min_count)/(max_count - min_count)) # 对出现次数做归一化

tmp = df_ratings[['user_id', 'time_stamp', 'item_id', 'rating']]
tmp = tmp[tmp['rating'] == 1]
tmp.to_csv('./all_data.csv', index=0)

# %%
def split_2(df_ratings, description, N = 200, K = 20):
    # 把item_id和它的出现次数对应起来，按照出现次数排序
    user2count = df_ratings.groupby(['item_id']).size().reset_index(name='count').sort_values(by='count')
    item_ids = list(user2count['item_id'])
    counts = np.array(user2count['count'])
    item_ids, counts = np.asarray(item_ids), np.asarray(counts)
    # count>N的，为hot_item
    hot_item_ids = item_ids[counts > N]
    # 3K<count<N的，为cold_item
    cold_item_ids = item_ids[np.logical_and(counts <= N, counts >= 3 * K)]
    item_group = df_ratings.groupby('item_id')
    train_base = pd.DataFrame()
    # train_base全是hot_items
    for item_id in hot_item_ids:
        df_hot = item_group.get_group(item_id).sort_values(by='time_stamp')
        train_base = train_base.append(df_hot, ignore_index=True)
    train_warm_a, train_warm_b, train_warm_c, test = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    # train_warm_a/b/c：cold_item的3K数据量分为3份，test：除了3K以外剩下的，作为测试集
    for item_id in cold_item_ids:
        df_cold = item_group.get_group(item_id).sort_values(by='time_stamp')
        train_warm_a = train_warm_a.append(df_cold[: K], ignore_index=True)
        train_warm_b = train_warm_b.append(df_cold[K: 2*K], ignore_index=True)
        train_warm_c = train_warm_c.append(df_cold[2*K: 3*K], ignore_index=True)
        test = test.append(df_cold[3*K:], ignore_index=True) # 每个冷启item有3份小的数据集用于warm up，剩下的用于预测
    save_dic = { # 将训练数据和description，保存为dict模式，下面再存为pkl文件
        'train_base': train_base.sort_values('time_stamp'),
        'train_warm_a': train_warm_a.sort_values('time_stamp'),
        'train_warm_b': train_warm_b.sort_values('time_stamp'),
        'train_warm_c': train_warm_c.sort_values('time_stamp'),
        'test': test.sort_values('time_stamp'),
        'description': description
    }
    for name, df in save_dic.items():
        print("{} size: {}".format(name, len(df)))
    with open('./cold_start/emb_warm_split_preprocess_ml-1M.pkl', 'bw+') as f:
        pickle.dump(save_dic, f)

# split_2(df_ratings, description)
#
# # %%
# # Get training data for Meta-Embedding method
# with open('./cold_start/emb_warm_split_preprocess_ml-1M.pkl', 'rb+') as f:
#     data = pickle.load(f)
# df_base = data['train_base'] # 取出训练数据，分成四份
# item2group = df_base.groupby('item_id')
# train_a, train_b, train_c, train_d = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
# for item_id, df_group in item2group:
#     l, e = df_group.shape[0], df_group.shape[0] // 4
#     train_a = train_a.append(df_group.iloc[0: e,], ignore_index=True)
#     train_b = train_b.append(df_group.iloc[e: 2 * e, ], ignore_index=True)
#     train_c = train_c.append(df_group.iloc[2 * e: 3 * e, ], ignore_index=True)
#     train_d = train_d.append(df_group.iloc[3 * e: 4 * e, ], ignore_index=True)
# shuffle_idx = np.random.permutation(train_a.shape[0])
# train_a = train_a.iloc[shuffle_idx]
# train_b = train_b.iloc[shuffle_idx]
# train_c = train_c.iloc[shuffle_idx]
# train_d = train_d.iloc[shuffle_idx]
# data["metaE_a"] = train_a
# data["metaE_b"] = train_b
# data["metaE_c"] = train_c
# data["metaE_d"] = train_d
# with open('./ml-1M.pkl', 'wb+') as f:
#     pickle.dump(data, f)
