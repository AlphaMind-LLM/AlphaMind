import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, ts_rank, subtract, multiply, add, divide, ts_corr, ts_std_dev, ts_min

def factor_0186(data, **kwargs):
    """
    数学表达式: -1 * (rank(ts_decay_linear(ts_delta(vwap, 3.51013), 7.23052)) + ts_rank(ts_decay_linear((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2)), 11.4157), 6.72611)) + rank(divide(rank(ts_corr(rank(vol), rank(total_mv), 10)), ts_min(ts_std_dev(close, 20), 5)))

    中文描述: VolPriceMomentumConvergence（成交量价格动量收敛因子）旨在捕捉市场价格动量与成交量资金流向及波动性之间的复杂关系。 该因子结合了factor_0065中对VWAP短期变化和复杂价格偏离的线性衰减排名（取负值，旨在寻找超卖或潜在反转机会）以及factor_0166和factor_0076中关于成交量与市值相关性、波动率的元素。创新点在于，它不仅关注价格动量，更引入了成交量排名与总市值排名负相关性的排名，并通过短期收益率波动率和长期价格波动率的组合来衡量市场波动性健康度。具体来说，因子由两部分组成：第一部分是 factor_0065的取反版本，旨在识别潜在的价格超跌或动量聚集；第二部分则是一个新的复合指标，它将过去10天成交量排名与总市值排名负相关性的排名，除以过去5天收盘价标准差的最小值。这个复合指标试图捕捉“聪明钱”在小市值股票上的布局，同时结合了价格波动性的下限，以过滤掉极端波动造成的噪音。因子值越低，可能意味着股票具备更强的反转潜力或资金流入动能。

    应用场景：
    1. 捕捉反转机会：当因子值较低，指示价格可能超跌且伴随资金流入小市值等积极信号时，可视为潜在的短期反转机会。
    2. 识别资金流向与市场情绪：因子通过量价关系的动态变化，有助于判断市场中“聪明钱”的流向，辅助市场情绪的判断。
    3. 结合波动性考量：引入价格波动性的下限，降低了因子的噪音，使其在不同市场波动环境下具有更强的稳健性。
    """
    # 第一部分：参考 factor_0065 的核心逻辑，但取反寻找超卖/反转
    # 1. 计算 ts_delta(vwap, 3.51013)
    data_ts_delta_vwap = ts_delta(data['vwap'], 3.51013)
    # 2. 计算 ts_decay_linear(ts_delta(vwap, 3.51013), 7.23052)
    data_ts_decay_linear_delta = ts_decay_linear(data_ts_delta_vwap, 7.23052)
    # 3. 计算 rank(ts_decay_linear(ts_delta(vwap, 3.51013), 7.23052))
    data_rank_decay_linear_delta = rank(data_ts_decay_linear_delta)

    # 4. 计算 low price combined
    data_add_low = add(multiply(data['low'], 0.96633), multiply(data['low'], (1 - 0.96633)))
    # 5. Calculate price deviation component
    data_price_deviation = divide(subtract(data_add_low, data['vwap']), subtract(data['open'], divide(add(data['high'], data['low']), 2)))
    # 6. 计算 ts_decay_linear(price_deviation, 11.4157)
    data_ts_decay_linear_deviation = ts_decay_linear(data_price_deviation, 11.4157)
    # 7. 计算 ts_rank(...)
    data_ts_rank_decay_linear = ts_rank(data_ts_decay_linear_deviation, 6.72611)

    # 8. Sum these two ranks and multiply by -1 for reversal signal
    part1 = multiply(add(data_rank_decay_linear_delta, data_ts_rank_decay_linear), -1)

    # 第二部分：结合 factor_0166 的资金流向和 factor_0076 的波动率元素
    # 1. Calculate rank(vol) and rank(total_mv)
    rank_vol = rank(data['vol'])
    rank_total_mv = rank(data['total_mv'])
    # 2. Calculate ts_corr(rank(vol), rank(total_mv), 10)
    corr_vol_total_mv = ts_corr(rank_vol, rank_total_mv, 10)
    # 3. Rank the correlation
    rank_corr_vol_total_mv = rank(corr_vol_total_mv)
    
    # 4. Calculate ts_std_dev(close, 20)
    std_dev_close_20d = ts_std_dev(data['close'], 20)
    # 5. Calculate ts_min(ts_std_dev(close, 20), 5) to ensure a lower bound for volatility
    min_std_dev_close = ts_min(std_dev_close_20d, 5)

    # 6. Calculate the ratio: rank(correlation) / min(std_dev)
    # Handle potential division by zero or very small numbers by adding a small epsilon
    epsilon = 1e-6 # small constant to avoid division by zero
    part2 = rank(divide(rank_corr_vol_total_mv, add(min_std_dev_close, epsilon)))

    # Combine both parts for the final factor
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
