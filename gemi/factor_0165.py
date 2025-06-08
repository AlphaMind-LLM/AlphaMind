import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, abs, multiply, add, sign

def factor_0165(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_corr(rank(vol), ts_delta(close, 1), 7), 5) + ts_rank(ts_decay_linear(ts_corr(rank(high), ts_delta(vwap, 2), 5), 15), 3)) + (ts_rank(abs(ts_corr(ts_delta(vol, 1), ts_delta(close, 1), 3)), 8) * ts_decay_linear(sign(ts_delta(close, 3)), 10))
    中文描述: 该因子旨在捕捉市场动量、量价关系、衰减效应以及成交量和收盘价变化之间的偏度。它融合了动量反转和成交量偏度，以识别潜在的市场转折点。因子分为两部分：第一部分与之前的因子表达式类似，结合了成交量排名与收盘价变化、以及最高价排名与成交量加权平均价变化的相关性，旨在识别动量反转和量价背离。第二部分则引入了成交量变化与收盘价变化相关性的绝对值排名，并乘以收盘价3日变化方向的线性衰减值，以捕捉成交量在价格持续上涨或下跌时的加速或减速，作为动量偏斜的信号。通过结合这些元素，旨在提供一个更全面的市场健康度评估，尤其是在趋势可能发生转折时。

    应用场景：
    1. 增强动量反转预测：通过引入成交量偏斜的概念，更精细化地识别动量衰竭或加速的信号，提高反转信号的准确性。
    2. 趋势强度和持续性评估：第二部分可以帮助判断当前价格趋势中成交量的支持程度。例如，价格上涨而成交量偏斜为负可能预示上涨动能不足。
    3. 量价异动捕捉：当因子值出现剧烈变化时，可能预示市场存在异常的量价关系，值得进一步关注。
    4. 结合其他因子：可以作为动量类或量价类因子的有效补充，与其他因子结合使用，构建更稳健的投资策略。
    """

    # 第一部分: 基于因子0025和0141的组合，并修改参数
    # 1.1. ts_rank(ts_corr(rank(vol), ts_delta(close, 1), 7), 5)
    rank_vol = rank(data['vol'])
    ts_delta_close_1 = ts_delta(data['close'], 1)
    ts_corr_vol_delta_close = ts_corr(rank_vol, ts_delta_close_1, 7)
    part1_term1 = ts_rank(ts_corr_vol_delta_close, 5)
    
    # 1.2. ts_rank(ts_decay_linear(ts_corr(rank(high), ts_delta(vwap, 2), 5), 15), 3)
    rank_high = rank(data['high'])
    ts_delta_vwap_2 = ts_delta(data['vwap'], 2)
    ts_corr_high_delta_vwap = ts_corr(rank_high, ts_delta_vwap_2, 5)
    ts_decay_linear_corr_high_vwap = ts_decay_linear(ts_corr_high_delta_vwap, 15)
    part1_term2 = ts_rank(ts_decay_linear_corr_high_vwap, 3)

    # 原始第一部分计算
    main_term = add(multiply(-1, part1_term1), part1_term2)

    # 第二部分: 引入成交量偏斜逻辑 (基于0125的delta和ts_rank, ts_corr)
    # ts_rank(abs(ts_corr(ts_delta(vol, 1), ts_delta(close, 1), 3)), 8)
    ts_delta_vol_1 = ts_delta(data['vol'], 1)
    ts_corr_delta_vol_delta_close = ts_corr(ts_delta_vol_1, ts_delta_close_1, 3) # 使用第一部分已计算的ts_delta_close_1
    abs_ts_corr_delta_vol_delta_close = abs(ts_corr_delta_vol_delta_close)
    skew_term_rank = ts_rank(abs_ts_corr_delta_vol_delta_close, 8)

    # * ts_decay_linear(sign(ts_delta(close, 3)), 10)
    ts_delta_close_3 = ts_delta(data['close'], 3)
    sign_ts_delta_close_3 = sign(ts_delta_close_3)
    skew_term_decay = ts_decay_linear(sign_ts_delta_close_3, 10)
    
    # 组合第二部分
    skew_component = multiply(skew_term_rank, skew_term_decay)

    # 最终因子组合
    factor = add(main_term, skew_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()