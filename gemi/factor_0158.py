import inspect
import numpy as np
from operators import ts_corr, rank, ts_decay_linear, subtract, add, sign, ts_delta, multiply, ts_rank

def factor_0158(data, **kwargs):
    """
    数学表达式: (multiply(ts_corr(rank(ts_decay_linear(subtract(close, open), 7)), rank(ts_delta(add(high, low), 3)), 10), (add(sign(ts_delta(vol, 5)), sign(ts_delta(amount, 5))))) - ts_rank(ts_corr(rank(returns), rank(vwap), 5), 10))
    中文描述: 本因子旨在捕捉市场中枢波动、资金动能与价格行为之间的复杂协同关系，并融入了动量反转的思想。其核心思想是：日内价格波动（开盘价与收盘价的差值），结合价格中枢的短期变化趋势，可作为捕捉市场情绪和潜在反转的信号；同时，通过比较收益率与VWAP的短期相关性与其在更长周期内的相对强度进行交叉验证，以识别可持续的量价驱动力。该因子融合了以下创新元素：

    1.  **日内波动动量与价格中枢变化协同**：
        *   首先，计算收盘价减开盘价，代表日内涨跌幅，并对这个日内波动进行7天线性衰减加权，强调近期日内波动动能，然后对其进行横截面排名。
        *   同时，计算过去3天最高价与最低价均值的变化，并对其进行横截面排名，捕捉价格中枢的短期趋势。
        *   计算两者在过去10天内的相关性，通过这种相关性来反映日内价格动量与价格中枢趋势的一致性。

    2.  **交易强度趋势与资金流双重确认**: 将过去5天的成交量变化方向与成交额变化方向的符号相加。这部分作为乘数，当成交量和成交额同向变化时（例如，都增加或都减少），会放大因子信号，反之则削弱，用来确认交易强度的协同性。

    3.  **收益率与VWAP的短期相关性及其时序排名反向验证**：
        *   计算过去5天收益率排名与VWAP排名之间的相关性。这部分捕捉了价格变化与资金流之间的短期一致性或背离。
        *   然后，对该相关性序列进行10天时间序列排名，作为长期稳定性的衡量。
        *   最终，将第一部分（日内波动动量与价格中枢变化协同，并用成交量/额协同因子修正）的结果减去第三部分（收益率与VWAP短期相关性时序排名），旨在捕捉短期内日内波动反映的市场情绪和资金双重确认，而减去长期趋势相关的稳健信号，可能揭示市场在短期内的偏离，具备一定的反转或超额收益潜力。

    **应用场景：**
    *   **量价背离或协同捕捉策略**：因子值较高可能表明日内动量与价格中枢趋势协同良好，且得到交易量/额双重确认，而与常规动量信号（收益率与VWAP相关性）存在一定程度的偏离，这可能预示着短期反转或加速趋势。
    *   **高频交易辅助决策**：因子中包含了较多短期价格和成交量信息，可用于高频或中短线交易策略，辅助判断入场和出场时机。
    *   **市场情绪与资金流分析**：帮助分析师理解市场在日内和短期内的情绪变化和资金活跃度，识别潜藏的交易机会。
    """

    # 部分1: 日内波动动量与价格中枢变化协同
    # 计算日内波动: close - open
    daily_oscillation = subtract(data['close'], data['open'])

    # 对日内波动进行7天线性衰减，并排名
    decayed_oscillation_rank = rank(ts_decay_linear(daily_oscillation, d=7))

    # 计算高低点中枢的3日变化，并排名
    price_mid_delta_rank = rank(ts_delta(add(data['high'], data['low']), d=3))

    # 计算两者在过去10天内的相关性作为第一部分的核心
    corr_daily_osc_mid_price = ts_corr(decayed_oscillation_rank, price_mid_delta_rank, d=10)

    # 部分2: 交易强度趋势与资金流双重确认
    # 过去5天的成交量变化方向
    sign_vol_delta = sign(ts_delta(data['vol'], d=5))

    # 过去5天的成交额变化方向
    sign_amount_delta = sign(ts_delta(data['amount'], d=5))

    # 将两者相加作为协同修正项
    synergy_multiplier = add(sign_vol_delta, sign_amount_delta)

    # 组合第一部分和第二部分
    part1_combined = multiply(corr_daily_osc_mid_price, synergy_multiplier)

    # 部分3: 收益率与VWAP的短期相关性及其时序排名反向验证
    # 收益率排名与VWAP排名在过去5天内的相关性
    corr_returns_vwap = ts_corr(rank(data['returns']), rank(data['vwap']), d=5)

    # 对该相关性序列进行10天时间序列排名
    ts_rank_corr_returns_vwap = ts_rank(corr_returns_vwap, d=10)

    # 最终因子表达式
    factor = subtract(part1_combined, ts_rank_corr_returns_vwap)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
