import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_sum, ts_delta, sign, log, subtract, ts_min, ts_rank, add, multiply, ts_delay

def factor_0398(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_decay_linear(ts_corr(rank(close - ts_delay(close, 1)), log(ts_sum(vol, 20)), 15), 10), sign(ts_delta(high - low, 5))), multiply(subtract(ts_delay(ts_min(low, 8), 8), ts_min(low, 8)), ts_rank(vwap, 10))))
    中文描述: 本创新因子融合了价格动量、成交量确认、波动率变动以及VWAP和低点趋势，旨在捕捉市场情绪、趋势延续与反转的复合信号。它结合了factor_0329和factor_0051的部分思路，并进行了创新性调整。具体来说：
    1. 价格与成交量协同：借鉴factor_0329，但参数做了调整。将1日收盘价变化进行排名，并与20日滚动成交量对数的15日相关性进行10日线性衰减。这部分旨在捕捉短期价格动量与成交量趋势的共振，通过线性衰减赋予近期数据更大的权重，从而更敏感地反映市场量价关系的动态变化。
    2. 波动率与趋势方向结合：引入日内振幅 (high - low) 的5日变化量的符号，作为衡量市场活跃度及潜在趋势反转的信号。当近期波动率出现显著变化，且与量价共振部分结合时，能提供更强的信噪比。
    3. 低点趋势与VWAP强度：借鉴factor_0051的最低价趋势思想，计算8日最低价的最小值与8天前该最小值的差值，用于判断价格下跌动能的变化。同时，结合了VWAP的10日排名，而非其与最低价的差值排名，旨在更直接地衡量当前成交量加权平均价的相对强度，反映资金参与的积极性。这种结合有助于识别在低点趋势减弱或增强背景下的VWAP强势股票。
    4. 多维度加和与排名：最终因子通过将上述两部分进行加和，并进行全市场排名。这种结构旨在综合考量短期量价动量、情绪波动、以及中长期价格支撑与资金成本的协同作用，形成一个更具前瞻性和鲁棒性的复合因子。
    应用场景：
    -   趋势跟踪与反转：既能识别量价配合的趋势，也能通过低点趋势和波动率变化捕捉潜在的反转机会。
    -   多周期融合：同时考虑了短期的价格与成交量行为和中长期的价格支撑，增加了因子的信息维度。
    -   情绪与资金流向：通过波动率和VWAP的考量，提供了对市场情绪和资金参与程度的洞察。
    """

    # 第一部分：价格与成交量协同 & 波动率与趋势方向结合
    # 1日收盘价变化的排名
    delta_close_1 = subtract(data['close'], ts_delay(data['close'], 1))
    rank_delta_close_1 = rank(delta_close_1)

    # 20日累计成交量的对数
    log_sum_vol_20 = log(ts_sum(data['vol'], 20))

    # 两者15天内的相关性，并进行10天线性衰减
    corr_price_vol_decay = ts_decay_linear(ts_corr(rank_delta_close_1, log_sum_vol_20, 15), 10)

    # 日内振幅 (high - low) 的5日变化量的符号
    high_minus_low = subtract(data['high'], data['low'])
    sign_delta_high_low_5 = sign(ts_delta(high_minus_low, 5))

    # 第一部分综合结果
    part1 = multiply(corr_price_vol_decay, sign_delta_high_low_5)

    # 第二部分：低点趋势与VWAP强度
    # 8日最低价的最小值
    ts_min_low_8 = ts_min(data['low'], 8)

    # 8天前8日最低价的最小值与当前8日最低价的最小值的差值
    min_low_trend = subtract(ts_delay(ts_min_low_8, 8), ts_min_low_8)

    # VWAP的10日排名
    rank_vwap_10 = ts_rank(data['vwap'], 10)

    # 第二部分综合结果
    part2 = multiply(min_low_trend, rank_vwap_10)

    # 最终因子：两部分相加，再进行全市场排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data