import inspect
import numpy as np
from operators import rank, ts_delay, ts_sum, divide, subtract, multiply, sign, ts_corr, ts_delta, ts_max, ts_rank, ts_decay_linear, add, ts_std_dev

def factor_0412(data, **kwargs):
    """
    数学表达式: multiply(subtract(divide(rank(ts_delay(divide(subtract(high, low), ts_sum(close, 5)), 2)), sign(ts_corr(open, ts_delta(vwap, 3), 7))), ts_rank(ts_decay_linear(ts_max(subtract(high, low), 10), 5), 10)), add(rank(ts_max(multiply(vol, close), 10)), ts_rank(ts_std_dev(returns, 20), 5)))
    中文描述: VolPriceAnomalyReversalFactor旨在捕捉价格波动、开盘异动与成交量价值动量和波动率的反转组合效应。该因子由两大部分的乘积构成。第一部分结合了价格波动、开盘vwap异动和日内波幅的线性衰减。它首先计算每日价格波动幅度（最高价和最低价之差与过去5日收盘价平均值的比率），并取其2日滞后值的排名；接着，除以开盘价与近期VWAP变动的相关性符号，这一操作借鉴了Factor 0082和Factor 0295，但创新性地通过除以符号而非直接相减/相乘来强调其反向影响，旨在放大价格波动与开盘异动的背离程度。然后，从这部分结果中减去过去10日日内波幅最大值的5日线性衰减后的时序排名，进一步引入了波幅的衰减效应，识别波幅见顶或开始回落的反转信号。第二部分则侧重于成交量价值动量与收益率波动性的结合。它计算过去10日内成交额最大值的排名，再加上过去20日收益率标准差在过去5日内的时序排名。这部分受Factor 0242中成交量标准差的启发，以及对动量效应的拓展（通过成交额衡量资金流向），旨在捕捉资金活跃度与价格波动的不确定性。最终因子值是这两部分的乘积。较高的因子值可能预示着股票在经历了一定波动后，出现短期反转信号，并且伴随着活跃的资金动向和适度的收益率波动，可能代表着超卖反弹或动能延续的早期迹象；较低的因子值则可能暗示趋势的延续或缺乏明确的交易信号。该因子适用于短期交易策略，可以用于识别潜在的超买超卖机会，并在量价配合下进行趋势捕捉或反转交易。
    """

    # 第一部分: 价格波动、开盘异动与日内波幅衰减的反转信号
    # 参考 Factor 0082 的价格波动部分
    price_volatility = divide(subtract(data['high'], data['low']), divide(ts_sum(data['close'], 5), 5))
    rank_price_volatility_delayed = rank(ts_delay(price_volatility, 2))

    # 参考 Factor 0295 的开盘价与VWAP关联，但创新性地使用除法和符号函数
    delta_vwap_3 = ts_delta(data['vwap'], d=3)
    corr_open_delta_vwap = ts_corr(data['open'], delta_vwap_3, d=7)
    sign_corr_open_delta_vwap = sign(corr_open_delta_vwap)

    # 创新：价格波动排名除以开盘VWAP相关性符号
    price_vol_div_open_corr_sign = divide(rank_price_volatility_delayed, sign_corr_open_delta_vwap)

    # 引入日内波幅最大值的线性衰减时序排名，识别波幅反转信号
    high_minus_low = subtract(data['high'], data['low'])
    ts_max_high_low = ts_max(high_minus_low, d=10)
    decay_ts_max_high_low = ts_decay_linear(ts_max_high_low, d=5)
    ts_rank_decay_ts_max_high_low = ts_rank(decay_ts_max_high_low, d=10)

    # 组合第一部分
    part1_combined = subtract(price_vol_div_open_corr_sign, ts_rank_decay_ts_max_high_low)

    # 第二部分: 成交量价值动量与收益率波动性
    # 参考 Factor 0242 对成交量标准差的启发，并拓展为成交额动量
    vol_amount = multiply(data['vol'], data['close'])
    rank_ts_max_vol_amount = rank(ts_max(vol_amount, d=10))

    # 收益率波动率的时序排名
    ts_std_dev_returns = ts_std_dev(data['returns'], d=20)
    ts_rank_std_dev_returns = ts_rank(ts_std_dev_returns, d=5)

    # 组合第二部分
    part2_combined = add(rank_ts_max_vol_amount, ts_rank_std_dev_returns)

    # 最终因子值：两部分的乘积
    factor = multiply(part1_combined, part2_combined)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()