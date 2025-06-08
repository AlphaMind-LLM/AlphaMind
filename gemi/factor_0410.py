import inspect
import numpy as np
from operators import ts_delay, subtract, divide, multiply, ts_rank, ts_decay_linear, ts_corr, ts_max, rank, add, adv, ts_scale, ts_std_dev

def factor_0410(data, **kwargs):
    """
    数学表达式: add(ts_decay_linear(ts_corr(rank(close), vol, 10), 5), multiply(ts_rank(ts_std_dev(returns, 20), 15), subtract(1, ts_scale(adv(amount, 60)))))
    中文描述: 该创新性因子融合了价格动量与成交量的相关性、收益率波动性以及市场流动性衰减效应，旨在识别更稳健的市场趋势和潜在反转。因子由两部分组成：第一部分捕捉了收盘价排名与成交量在过去短期内的相关性，并进行了线性衰减，反映了价格异动中成交量的确认作用，衰减效应则赋予近期数据更高的权重。第二部分则通过计算过去20日收益率的标准差并进行排名，旨在衡量股票的波动性动量，然后通过一个调节项（1减去过去60日平均成交额的标准化值）来调节波动性动量信号。当市场流动性较高时，调节项趋近于0，降低波动性动量对因子最终值的影响；当市场流动性较低时，调节项趋近于1，放大波动性动量对因子最终值的影响。这使得因子在不同流动性环境下能够自适应地侧重于不同的信号。此因子适用于捕捉股价趋势的形成、反转以及识别市场交易情绪的变化。参数包括d_corr_len（价格与成交量相关性窗口）、d_decay_len（相关性衰减窗口）、d_std_len（收益率标准差窗口）、d_rank_len（波动性排名窗口）和d_adv_len（平均成交额计算窗口）。
    应用场景：
    1. 趋势反转策略：结合价格和成交量信息，识别潜在的市场转折点。
    2. 波动性交易：在不同流动性环境下，根据股票波动性动量调整交易策略。
    3. 市场健康度评估：综合考量流动性、价格动量和波动性，对市场健康状况进行全面评估。
    """

    # 参数提取，并设置默认值
    d_corr_len = kwargs.get('d_corr_len', 10)
    d_decay_len = kwargs.get('d_decay_len', 5)
    d_std_len = kwargs.get('d_std_len', 20)
    d_rank_len = kwargs.get('d_rank_len', 15)
    d_adv_len = kwargs.get('d_adv_len', 60)

    # 第一部分: ts_decay_linear(ts_corr(rank(close), vol, 10), 5)
    # 1. 计算 rank(close)
    rank_close = rank(data['close'])
    # 2. 计算 ts_corr(rank(close), vol, d_corr_len)
    corr_price_vol = ts_corr(rank_close, data['vol'], d=d_corr_len)
    # 3. 计算 ts_decay_linear(corr_price_vol, d_decay_len)
    part1 = ts_decay_linear(corr_price_vol, d=d_decay_len)

    # 第二部分: multiply(ts_rank(ts_std_dev(returns, 20), 15), subtract(1, ts_scale(adv(amount, 60))))
    # 1. 计算 ts_std_dev(returns, d_std_len)
    std_returns = ts_std_dev(data['returns'], d=d_std_len)
    # 2. 计算 ts_rank(std_returns, d_rank_len)
    rank_std_returns = ts_rank(std_returns, d=d_rank_len)
    # 3. 计算 adv(amount, d_adv_len)
    adv_amount = adv(data['amount'], d=d_adv_len)
    # 4. 计算 ts_scale(adv_amount)
    scaled_adv_amount = ts_scale(adv_amount)
    # 5. 计算 subtract(1, scaled_adv_amount)
    liquidity_adjustment = subtract(1, scaled_adv_amount)
    # 6. 计算 multiply(rank_std_returns, liquidity_adjustment)
    part2 = multiply(rank_std_returns, liquidity_adjustment)

    # 最终因子: add(part1, part2)
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()