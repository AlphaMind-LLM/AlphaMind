import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_sum, ts_decay_linear, ts_rank, ts_arg_min, adv

def factor_0097(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(vwap, ts_sum(adv5, 26.4719), 4.58418), 7.18088)) - rank(ts_decay_linear(ts_rank(ts_arg_min(ts_corr(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)))
    中文描述: 该因子计算的是两个排序值的差值，第一个排序值是：成交额加权平均价(vwap)与过去26.47天成交额均值(adv5)的相关系数，在过去4.58天内的相关性进行线性衰减后的排序，再对这个衰减值在过去7.18天进行排序。第二个排序值是：开盘价(open)与过去15天成交额均值(adv15)的相关系数，在过去20.82天内的相关性最小值的位置索引，在过去8.63天内的最小值位置索引进行排序，再对这个排序值在过去6.96天进行线性衰减后的排序，再对这个衰减值在过去8.07天进行排序。该因子试图捕捉量价关系的变化，并结合成交额的长期趋势，可能反映了市场情绪和资金流动的变化。
    应用场景：
    1. 可以用于构建量化选股模型，选择因子值较高的股票，预期这些股票可能具有较强的上涨潜力。
    2. 可以用于高频交易策略，通过分析因子值的变化，预测短期内的价格波动。
    3. 可以用于风险管理，通过监控因子值的异常波动，及时调整仓位，降低投资风险。
    """

    # 计算第一个排序值
    # 1. 计算 adv5
    data['adv5'] = adv(data['vol'], d = 5)
    # 2. 计算 ts_sum(adv5, 26.4719)
    data_ts_sum = ts_sum(data['adv5'], d = 26)
    # 3. 计算 ts_corr(vwap, ts_sum(adv5, 26.4719), 4.58418)
    data_ts_corr1 = ts_corr(data['vwap'], data_ts_sum, d = 4)
    # 4. 计算 ts_decay_linear(ts_corr(vwap, ts_sum(adv5, 26.4719), 4.58418), 7.18088)
    data_ts_decay_linear1 = ts_decay_linear(data_ts_corr1, d = 7)
    # 5. 计算 rank(ts_decay_linear(ts_corr(vwap, ts_sum(adv5, 26.4719), 4.58418), 7.18088))
    rank1 = rank(data_ts_decay_linear1, rate = 2)

    # 计算第二个排序值
    # 1. 计算 adv15
    data['adv15'] = adv(data['vol'], d = 15)
    # 2. 计算 rank(open)
    rank_open = rank(data['open'], rate = 2)
    # 3. 计算 rank(adv15)
    rank_adv15 = rank(data['adv15'], rate = 2)
    # 4. 计算 ts_corr(rank(open), rank(adv15), 20.8187)
    data_ts_corr2 = ts_corr(rank_open, rank_adv15, d = 20)
    # 5. 计算 ts_arg_min(ts_corr(rank(open), rank(adv15), 20.8187), 8.62571)
    data_ts_arg_min = ts_arg_min(data_ts_corr2, d = 8)
    # 6. 计算 ts_rank(ts_arg_min(ts_corr(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668)
    data_ts_rank = ts_rank(data_ts_arg_min, d = 6)
    # 7. 计算 ts_decay_linear(ts_rank(ts_arg_min(ts_corr(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206)
    data_ts_decay_linear2 = ts_decay_linear(data_ts_rank, d = 8)
    # 8. 计算 rank(ts_decay_linear(ts_rank(ts_arg_min(ts_corr(rank(open), rank(adv15), 20.8187), 8.62571), 6.95668), 8.07206))
    rank2 = rank(data_ts_decay_linear2, rate = 2)

    # 计算最终因子值
    factor = rank1 - rank2

    # 删除中间变量
    del data['adv5']
    del data['adv15']
    del data_ts_sum
    del data_ts_corr1
    del data_ts_decay_linear1
    del rank_open
    del rank_adv15
    del data_ts_corr2
    del data_ts_arg_min
    del data_ts_rank
    del data_ts_decay_linear2

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()