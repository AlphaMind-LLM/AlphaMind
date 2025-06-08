import inspect
from Deepseekv3.operators import ts_scale, ts_corr, ts_rank, ts_delta, ts_decay_linear, adv, subtract, log, ts_product

def factor_0225(data, **kwargs):
    """
    数学表达式: ts_scale(ts_corr(ts_rank(ts_decay_linear(high - low, 10), 5), ts_rank(adv(vol, 20), 10), 10) - ts_delta(ts_product(log(close), 5), 5))
    中文描述: 该因子旨在捕捉价格波动性、成交量趋势以及价格对数乘积的时序稳定性之间的复杂关系。因子核心思想是，结合波动率排名、平均成交额排名之间的相关性，以及考虑过去五天收盘价对数的乘积变化，来评估市场情绪和趋势的稳定性。具体而言，它首先计算过去10天内高低价差的线性衰减排名和过去20天平均成交量在过去10天内的排名，并求这两者在过去10天的相关性，以衡量短期内价格波动幅度与成交量变动的协同性。然后，计算过去5天收盘价对数乘积的5天变化量，这部分旨在捕捉价格中长期趋势的累积效应及其短期变化。最后，将第一部分的相关性减去第二部分的乘积变化，并进行标准化处理。正值可能表示价格波动与成交量匹配度较高，且价格趋势稳定向上；负值则可能意味着波动与成交量行为出现背离，或价格趋势开始不稳定。该因子可用于识别潜在的市场情绪转向、趋势延续或反转信号，对于风险管理和寻找多空机会具有参考意义。
    因子应用场景：
    1. 趋势判断：正值可能预示趋势健康，负值可能预示趋势不稳定或反转。
    2. 风险预警：因子值快速下降可能提示风险。
    3. 结合其他因子：作为多因子模型中的一个维度，提升策略效果。
    """

    # 参考 factor_0174 捕获价格波动幅度，并增加线性衰减处理，关注近期波动情况
    price_range = subtract(data['high'], data['low'])
    decayed_price_range = ts_decay_linear(price_range, d=10)
    rank_decayed_price_range = ts_rank(decayed_price_range, d=5)

    # 参考 factor_0042 和 factor_0174 计算平均成交量并进行排名
    adv20 = adv(data['vol'], d=20)
    rank_adv20 = ts_rank(adv20, d=10)

    # 结合波动率排名与成交量排名，计算其相关性，衡量量价配合度，参考 factor_0174
    corr_term = ts_corr(rank_decayed_price_range, rank_adv20, d=10)

    # 引入创新性的价格对数乘积，反映价格累积效应，并追踪其变化
    # 使用log(close)降低价格的绝对大小影响，关注相对变化
    # 使用ts_product捕捉过去一段时间内的价格累积乘积效应
    # ts_delta来观察这种累积效应的短期变化，发现趋势的稳定性或失稳
    log_close = log(data['close'])
    product_log_close = ts_product(log_close, d=5)
    delta_product_log_close = ts_delta(product_log_close, d=5)

    # 将两部分结合，并进行标准化处理
    combined_term = subtract(corr_term, delta_product_log_close)
    factor = ts_scale(combined_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()