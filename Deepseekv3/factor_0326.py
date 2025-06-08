import inspect
from Deepseekv3.operators import ts_scale, ts_corr, rank, ts_std_dev, ts_decay_linear, ts_delta, multiply

def factor_0326(data, **kwargs):
    """
    数学表达式: ts_scale(multiply(ts_corr(rank(ts_std_dev(close, 5)), rank(ts_decay_linear(vol, 10)), 10), ts_delta(ts_corr(high, low, 20), 5)))
    中文描述: 该因子旨在捕捉价格波动率与成交量趋势的协同效应，并通过高低价相关性的短期变化来衡量市场方向的稳定性。它首先计算过去5天收盘价标准差的排名与过去10天成交量线性衰减后的排名在过去10天的相关性，该部分借鉴了factor_0325中对波动率排名的使用和factor_0071中对线性衰减的运用，以衡量价格波动与成交量趋势的配合程度。其次，计算过去20天高低价相关性的5日差分，这部分创新性地引入了价格区间内部变化趋势的考量，而非仅仅关注绝对或相对价格点。最后，将这两部分相乘，并通过ts_scale函数将结果标准化到0到1之间，强调因子值的相对强度。该因子较高值可能表明价格波动与成交量趋势高度协同，且高低价差之间的关系呈现稳定或加速变化，预示着市场趋势的健康性和持续性；较低值则可能反映市场动能减弱或趋势不稳定。
    应用场景：
    1. 趋势强化信号：高因子值可能预示当前趋势的进一步强化，可作为趋势跟踪策略的筛选条件。
    2. 市场力量评估：评估价格波动和成交量行为的强度和协同性，辅助判断市场主导力量。
    3. 异常波动识别：因子值出现极端变化可能提示市场潜在的失衡或情绪剧烈波动。
    """

    # 1. 计算过去5天收盘价的标准差 and rank it
    std_dev_close_5 = ts_std_dev(data['close'], d=5)
    rank_std_dev_close_5 = rank(std_dev_close_5, rate=2)

    # 2. 计算过去10天成交量的线性衰减值 and rank it
    decayed_vol_10 = ts_decay_linear(data['vol'], d=10)
    rank_decayed_vol_10 = rank(decayed_vol_10, rate=2)

    # 3. 计算过去10天 rank_std_dev_close_5 和 rank_decayed_vol_10 的相关性
    corr_volatility_volume = ts_corr(rank_std_dev_close_5, rank_decayed_vol_10, d=10)

    # 4. 计算过去20天 high 和 low 的相关性
    corr_high_low_20 = ts_corr(data['high'], data['low'], d=20)

    # 5. 计算 (corr_high_low_20) 的5日差分
    delta_corr_high_low_5 = ts_delta(corr_high_low_20, d=5)

    # 6. 将两部分相乘
    product_term = multiply(corr_volatility_volume, delta_corr_high_low_5)

    # 7. 标准化结果
    factor = ts_scale(product_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()