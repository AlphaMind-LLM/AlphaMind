import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_delta, adv, ts_min, ts_delay, multiply, subtract, add, sign

def factor_0148(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_decay_linear(ts_corr(returns, ts_delta(vwap, 1), 7), 5)) - rank(ts_corr(vol, adv(close * vol, 20), 10))) * (sign(ts_delta(add(high, low), 5)) + sign(ts_delta(volume, 5))))
    中文描述: 该因子旨在识别具有短期动量反转潜力，并结合均价和成交量趋势变化的股票。它融合了三个核心概念：

    1.  **收益率与VWAP变化相关性:** 首先计算日收益率 (returns) 与5日前成交量加权平均价变化 (ts_delta(vwap, 1)) 在过去7天内的相关性，然后对该相关性应用5天线性衰减，并进行时间序列排名。这部分捕捉了价格变动与交易强度的即时关系，并平滑其短期波动。

    2.  **成交量与平均成交额相关性:** 计算当前成交量 (vol) 与过去20天平均成交额 (adv(close * vol, 20)) 在过去10天内的相关性，并进行横截面排名。这衡量了成交量相对于长期平均成交额的结构性变化，揭示市场参与度的相对高低。

    3.  **价格中枢与成交量趋势协同:** 计算过去5天最高价与最低价均值变化的方向（sign(ts_delta(add(high, low), 5))），以及过去5天成交量变化的方向（sign(ts_delta(volume, 5))）。这两个方向相加作为修正项。当价格中枢和成交量同时呈现积极（或消极）趋势时，修正项会放大前两部分的信号，否则减弱。

    该因子将前两部分的差值与第三部分修正项相乘。因子值较高可能表明：股票在短期内收益率与VWAP变化呈现正相关（或特定负相关模式），成交量结构与平均成交额关系良好，且价格中枢和成交量存在协同的趋势（例如，两者同步上涨或下跌）。

    **应用场景：**
    *   **短期反转与趋势跟踪混合策略：** 因子结合了短期相关性和长期趋势判断，可用于捕捉市场中存在协同性量价信号的股票。当因子值为正（负）且趋势协同效应显著时，可能预示股价将继续上行（下行）。
    *   **量价关系解析：** 帮助分析师理解股票价格行为背后的交易强度和资金流向，识别量价背离或量价齐升/跌的信号。
    *   **风险管理：** 监测因子值的极端变化，可能预示市场情绪或基本面出现重大转变，从而进行风险规避或仓位调整。
    """
    # 部分1: 收益率与VWAP变化相关性
    delta_vwap_1 = ts_delta(data['vwap'], d=1)
    corr_returns_vwap_delta = ts_corr(data['returns'], delta_vwap_1, d=7)
    decay_linear_corr = ts_decay_linear(corr_returns_vwap_delta, d=5)
    ts_rank_part1 = ts_rank(decay_linear_corr, d=5) # 调整ts_rank的d参数以控制平滑度

    # 部分2: 成交量与平均成交额相关性
    # adv(amount, 20) 等价于 adv(close * vol, 20)
    adv_amount_20 = adv(data['close'] * data['vol'], d=20)
    corr_vol_adv = ts_corr(data['vol'], adv_amount_20, d=10)
    rank_part2 = rank(corr_vol_adv)

    # 部分3: 价格中枢与成交量趋势协同
    price_mid = add(data['high'], data['low'])
    sign_price_delta = sign(ts_delta(price_mid, d=5))
    sign_vol_delta = sign(ts_delta(data['vol'], d=5))
    synergy_term = add(sign_price_delta, sign_vol_delta)

    # 组合因子
    diff_part1_part2 = subtract(ts_rank_part1, rank_part2)
    factor = multiply(diff_part1_part2, synergy_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
