import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_corr, ts_max, multiply

def factor_0025(data, **kwargs):
    """
    数学表达式: (-1 * ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3))
    中文描述: 该因子首先计算过去5天成交量排名的序列和最高价排名的序列之间的相关性，然后在过去3天内找到这个相关性的最大值，最后将这个最大值取负。这个因子反映了成交量和价格之间的同步程度，负值表示反向关系，可以捕捉成交量和价格走势背离时的潜在反转机会；应用场景包括：1. 短期反转策略：当因子值较高时，可能预示着超买，预期价格下跌；当因子值较低时，可能预示着超卖，预期价格上涨。2. 量价关系验证：验证特定股票或股票池的量价关系，判断市场是否健康。3. 异常检测：监控因子值的异常波动，识别可能存在操纵或其他异常行为的股票。
    """
    # 1. 计算 ts_rank(volume, 5)
    data_ts_rank_volume = ts_rank(data['vol'], 5)
    # 2. 计算 ts_rank(high, 5)
    data_ts_rank_high = ts_rank(data['high'], 5)
    # 3. 计算 ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5)
    data_ts_corr = ts_corr(data_ts_rank_volume, data_ts_rank_high, 5)
    # 4. 计算 ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)
    data_ts_max = ts_max(data_ts_corr, 3)
    # 5. 计算 -1 * ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)
    factor = multiply(-1, data_ts_max)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()