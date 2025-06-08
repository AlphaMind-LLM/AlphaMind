import inspect
import numpy as np
import sys
import os
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_delay, sign, ts_sum, ts_corr, ts_decay_linear, ts_std_dev, add, multiply, divide, subtract, ts_scale, ts_rank

def factor_0291(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(sign(close - ts_delay(close, 1)), sign(ts_delay(close, 1) - ts_delay(close, 2)), 7), 10))) * (ts_scale(((ts_sum(close, 7) / 7) - close)) + (ts_sum(vol, 5) / ts_std_dev(high - low, 20)))
    中文描述: 本因子旨在捕捉短期价格动量反转、均值回归以及市场活跃度与波动率叠加的信号。它结合了factor_0277中对价格趋势反转的平滑识别逻辑，通过对连续两天价格涨跌方向进行7日相关性计算并线性衰减后取负排名，以识别潜在的趋势拐点。在此基础上，引入了类似factor_0031中的短期均值回归概念，计算7日收盘价均值与当前收盘价的偏离并进行标准化，以衡量价格的短期超买超卖程度。最后，将近期5日成交量总和与过去20日日内振幅标准差的比值作为加权项，替代了factor_0277中的成交量和成交额总和除以日内波动率标准差的加权方式，旨在更聚焦成交量对波动率的放大效应。该因子通过对这些多维度信号的综合考量，期望能识别那些在市场情绪活跃、价格经历短期偏离且具备反转动能的股票，可用于构建组合管理中的轮动策略或作为高频交易的辅助信号，寻找短期内兼具均值回归与趋势反转双重潜力的标的。
    因子应用场景：
    1. 组合管理中的轮动策略：识别并配置在短期内有望表现出均值回归和趋势反转特性的股票。
    2. 高频交易辅助信号：在日内交易中，结合其他指标，捕捉快速反转或回归的机会。
    3. 市场情绪分析：因子值变化可能反映市场情绪在动量与均值回归之间的切换。
    """

    # 价格趋势反转部分 (借鉴 factor_0277)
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

    # 对衰减后的结果进行时间序列排名并取负，使强的趋势反转信号（负相关性）对应更大的因子值
    price_reversal_signal = multiply(-1, ts_rank(decayed_corr, 10)) # 使用ts_rank而不是rank，保持时间序列特性

    # 短期均值回归部分 (借鉴 factor_0031)
    # 计算 ts_sum(close, 7)
    ts_sum_close_7 = ts_sum(data['close'], 7)
    # 计算 (ts_sum(close, 7) / 7)
    avg_close_7 = divide(ts_sum_close_7, 7)
    # 计算 ((ts_sum(close, 7) / 7) - close)
    diff_avg_close = subtract(avg_close_7, data['close'])
    # 计算 ts_scale(((ts_sum(close, 7) / 7) - close))
    mean_reversion_signal = ts_scale(diff_avg_close)

    # 市场活跃度与波动率叠加加权部分 (创新：只用vol，且分母不变)
    # 计算 ts_sum(vol, 5)
    sum_vol_5 = ts_sum(data['vol'], 5)

    # 计算日内波动幅度 (high - low)
    daily_range = subtract(data['high'], data['low'])
    # 计算 ts_std_dev(high - low, 20)
    std_dev_daily_range_20 = ts_std_dev(daily_range, 20)

    # 避免除以零或接近零的情况
    std_dev_daily_range_20 = np.where(std_dev_daily_range_20 == 0, np.nan, std_dev_daily_range_20)
    volume_volatility_ratio = divide(sum_vol_5, std_dev_daily_range_20)

    # 最终因子计算：反转信号 * (均值回归信号 + 市场活跃度与波动率比值)
    # 将均值回归信号和成交量波动比值进行加和，作为对反转信号的加权项
    weighted_term = add(mean_reversion_signal, volume_volatility_ratio)
    factor = multiply(price_reversal_signal, weighted_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()