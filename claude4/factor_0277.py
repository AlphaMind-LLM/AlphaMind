import inspect
import numpy as np
from operators import rank, ts_delay, sign, ts_sum, ts_corr, ts_decay_linear, ts_std_dev, add, multiply, divide, subtract

def factor_0277(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(ts_corr(sign(close - ts_delay(close, 1)), sign(ts_delay(close, 1) - ts_delay(close, 2)), 7), 10))) * ((ts_sum(vol, 5) + ts_sum(amount, 5)) / ts_std_dev(high - low, 20))
    中文描述: 本因子旨在捕捉在价格波动剧烈且成交量和成交额双重活跃背景下的短期趋势反转信号。它借鉴了factor_0029和factor_0016中对价格趋势的判断，并通过ts_corr函数对连续两天价格涨跌方向进行7日相关性计算，以更平滑地识别趋势拐点。为强调近期信号，对相关性结果应用10日线性衰减ts_decay_linear，并取负排名，使强的反转信号（负相关性）对应更大的因子值。创新点在于，加权部分结合了近期5日成交量总和与成交额总和（反映资金活跃度），并除以过去20日日内波动幅度（high - low）的标准差，旨在放大那些在市场活跃、资金参与度高且日内价格波动加剧时出现的趋势反转信号。该因子可能反映了市场情绪在多重量价因素作用下的短期反转意愿，尤其适用于寻找具有短期反转潜力的股票，可用于构建高频或短线交易策略，或作为量价分析中的创新辅助工具。
    因子应用场景：
    1. 短期反转策略：识别并利用价格趋势的反转点，尤其是在成交量和波动率共同放大的情况下。
    2. 量价择时：结合价格趋势、成交量和波动率信号，辅助判断市场短期买卖时机。
    3. 辅助风控：在多空双方力量均衡，反转信号出现时，作为现有趋势策略的风险对冲信号。
    """

    # 价格趋势反转部分
    # 计算 (close - ts_delay(close, 1))
    close_diff_1 = subtract(data['close'], ts_delay(data['close'], 1))
    # 计算 sign(close - ts_delay(close, 1))
    sign_close_diff_1 = sign(close_diff_1)

    # 计算 (ts_delay(close, 1) - ts_delay(close, 2))
    ts_delay_close_1 = ts_delay(data['close'], 1)
    ts_delay_close_2 = ts_delay(data['close'], 2)
    close_diff_2 = subtract(ts_delay_close_1, ts_delay_close_2)
    # 计算 sign(ts_delay(close, 1) - ts_delay(close, 2))
    sign_close_diff_2 = sign(close_diff_2)

    # 计算 ts_corr(sign(close - ts_delay(close, 1)), sign(ts_delay(close, 1) - ts_delay(close, 2)), 7)
    corr_signs = ts_corr(sign_close_diff_1, sign_close_diff_2, 7)

    # 对相关性结果进行10日线性衰减
    decayed_corr = ts_decay_linear(corr_signs, 10)

    # 对衰减后的结果进行排名并取负，使得强的趋势反转信号（负相关性）对应更大的因子值
    ranked_decayed_corr = rank(decayed_corr)
    price_reversal_signal = multiply(-1, ranked_decayed_corr)

    # 成交量和波动率加权部分
    # 计算 ts_sum(vol, 5)
    sum_vol_5 = ts_sum(data['vol'], 5)
    # 计算 ts_sum(amount, 5)
    sum_amount_5 = ts_sum(data['amount'], 5)
    # 计算 (ts_sum(vol, 5) + ts_sum(amount, 5))
    sum_vol_amount_5 = add(sum_vol_5, sum_amount_5)

    # 计算日内波动幅度 (high - low)
    daily_range = subtract(data['high'], data['low'])
    # 计算 ts_std_dev(high - low, 20)
    std_dev_daily_range_20 = ts_std_dev(daily_range, 20)

    # 将近期成交量与成交额活跃度除以日内波动率标准差
    # 避免除以零或接近零的情况
    std_dev_daily_range_20 = np.where(std_dev_daily_range_20 == 0, np.nan, std_dev_daily_range_20)
    volume_volatility_ratio = divide(sum_vol_amount_5, std_dev_daily_range_20)

    # 最终因子计算
    factor = multiply(price_reversal_signal, volume_volatility_ratio)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
