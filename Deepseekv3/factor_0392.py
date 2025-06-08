import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_delta, sign, adv, ts_std_dev, ts_delay, add, multiply, log, subtract, ts_min, ts_rank

def factor_0392(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_corr(ts_decay_linear(rank(returns), 10), ts_decay_linear(log(adv(vol, 20)), 10), 25), sign(ts_delta(vwap, 5))), multiply(ts_decay_linear(ts_std_dev(high - low, 15), 20), subtract(ts_rank(ts_corr(returns, ts_delay(returns, 5), 20), 12), rank(ts_min(open, 10))))))
    中文描述: 本创新因子旨在构建一个融合多尺度价格动量、成交量行为、波动率考量以及关键价位反转信号的复合因子。创新点在于：1. 价格动量与成交量效能的深度协同：因子第一部分将收益率排名进行线性衰减后，与20日平均成交额的对数进行线性衰减后的相关性进行衡量，并引入过去5日VWAP变动的符号作为方向性增强因子。这旨在捕捉短期价格趋势与成交量效能的共振，用VWAP变动确认趋势的可靠性。2. 优化波动率与关键价位反转的结合：因子第二部分采用15日日内振幅标准差的线性衰减值，旨在捕捉市场活跃度和潜在异动。此波动性指标与两个子项相乘。第一个子项是当期收益率与滞后5期收益率在20天内的相关性排名的强度，用于判断趋势的延续性或反转潜力；第二个子项是过去10天开盘价最小值的排名，旨在捕捉近期开盘价跌破重要支撑后的反转信号。通过两个部分的加和与最终排名，该因子试图识别那些在量价配合下呈现明确趋势，同时在波动中蕴含关键价位反转机会的股票。因子值越高，可能预示着股票在高量价确定性趋势中同时具备短期超跌反弹或过度反应修正的潜力。应用场景：1. 趋势与反转结合策略：识别具有明确动量且可能出现短期回调或反弹的股票。2. 风险管理辅助：辅助判断市场是否处于非理性波动状态。3. 多因子模型补充：作为综合性因子，为多因子模型提供更全面的信息视角。
    """

    # 第一部分：价格动量与成交量效能的深度协同
    # 1. 收益率排名并进行10天线性衰减
    rank_returns = rank(data['returns'])
    decay_rank_returns = ts_decay_linear(rank_returns, 10)

    # 2. 20日平均成交额的对数并进行10天线性衰减
    adv20_vol = adv(data['vol'], 20)
    log_adv20_vol = log(adv20_vol)
    decay_log_adv20_vol = ts_decay_linear(log_adv20_vol, 10)

    # 3. 计算两者25天内的相关性
    corr_price_vol = ts_corr(decay_rank_returns, decay_log_adv20_vol, 25)

    # 4. 过去5日VWAP变动的符号
    sign_delta_vwap_5 = sign(ts_delta(data['vwap'], 5))

    # 5. 第一部分综合结果
    part1 = multiply(corr_price_vol, sign_delta_vwap_5)

    # 第二部分：优化波动率与关键价位反转的结合
    # 1. 15日日内振幅标准差并进行20天线性衰减
    high_minus_low = subtract(data['high'], data['low'])
    std_dev_high_low_15 = ts_std_dev(high_minus_low, 15)
    decay_std_dev_high_low_15 = ts_decay_linear(std_dev_high_low_15, 20)

    # 2. 当期收益率与滞后5期收益率在20天内的相关性排名
    corr_returns_lagged_returns = ts_corr(data['returns'], ts_delay(data['returns'], 5), 20)
    rank_corr_returns = ts_rank(corr_returns_lagged_returns, 12)

    # 3. 过去10天开盘价最小值的排名
    min_open_10 = ts_min(data['open'], 10)
    rank_min_open_10 = rank(min_open_10)

    # 4. 第二部分乘数项
    reversal_signal = subtract(rank_corr_returns, rank_min_open_10)

    # 5. 第二部分综合结果
    part2 = multiply(decay_std_dev_high_low_15, reversal_signal)

    # 最终因子：两部分相加，再进行全市场排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
