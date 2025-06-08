import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, ts_sum, add, multiply, divide
import numpy as np

def factor_0355(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_decay_linear(vwap, 9)), rank(ts_delta(vol, 7)), 15) + (rank(ts_std_dev(close, 10)) / rank(ts_sum(turnover_ratio, 6))))
    中文描述: 本因子旨在捕捉市场中由成交量加权价格动量的线性衰减与成交量变化之间的反向关系，并结合价格波动率和换手率总和的相对强度，以识别潜在的市场反转趋势和情绪变化。因子前半部分通过计算过去9天vwap的线性衰减值的排名与过去7天成交量差值的排名的15天相关性，并取负值，旨在识别价格与成交量之间的反向动态。因子后半部分计算收盘价在过去10天内的标准差的排名与过去6天换手率总额的排名的比值，用以衡量市场波动与交易活跃度。当因子值较低（负值较大）时，可能预示着vwap的衰减趋势与成交量变化呈现强负相关，同时加权后的价格波动性相对较低且换手率活跃度高，这可能暗示市场超卖或超买，存在短期反转。
    应用场景：
    1. 短期趋势反转策略：当因子值达到极端低点或高点时，考虑市场可能出现短期反转。
    2. 波动率敏感型交易：因子整合了价格波动率的相对强度，有助于在不同市场波动环境下识别交易信号。
    3. 市场情绪量化：通过价格与成交量的复杂关系反映市场情绪周期。
    """

    # Part 1: 参考 factor_0145 和 factor_0160 的元素，捕捉衰减动量与成交量变化的反向关系
    # 1.1 计算 ts_decay_linear(vwap, 9) - 窗口期从7调整为9，增加衰减的考量周期
    decayed_vwap = ts_decay_linear(data['vwap'], d=9)
    # 1.2 计算 rank(ts_decay_linear(vwap, 9))
    rank_decayed_vwap = rank(decayed_vwap)

    # 1.3 计算 ts_delta(vol, 7) - 窗口期从5调整为7，捕捉更长时间的成交量变化
    delta_vol = ts_delta(data['vol'], d=7)
    # 1.4 计算 rank(ts_delta(vol, 7))
    rank_delta_vol = rank(delta_vol)

    # 1.5 计算 ts_corr(rank_decayed_vwap, rank_delta_vol, 15) - 相关性窗口从12调整为15，捕捉更长期的相关性
    corr_part = ts_corr(rank_decayed_vwap, rank_delta_vol, d=15)
    # 1.6 计算 -1 * corr_part，取负值以识别反向关系
    part1 = multiply(-1, corr_part)

    # Part 2: 参考 factor_0145 和 factor_0094 的元素，捕捉价格波动与交易活跃度的相对强度
    # 2.1 计算 ts_std_dev(close, 10) - 使用收盘价的标准差衡量波动率，窗口期设为10
    std_dev_close = ts_std_dev(data['close'], d=10)
    # 2.2 计算 rank(ts_std_dev(close, 10)) - 对波动率进行排名
    rank_std_dev_close = rank(std_dev_close)

    # 2.3 计算 ts_sum(turnover_ratio, 6) - 使用换手率总和衡量交易活跃度，窗口期设为6
    sum_turnover_ratio = ts_sum(data['turnover_ratio'], d=6)
    # 2.4 计算 rank(ts_sum(turnover_ratio, 6)) - 对交易活跃度进行排名
    rank_sum_turnover_ratio = rank(sum_turnover_ratio)

    # 2.5 计算 rank(ts_std_dev(close, 10)) / rank(ts_sum(turnover_ratio, 6)) - 比值衡量波动与活跃度的相对强度
    part2 = divide(rank_std_dev_close, rank_sum_turnover_ratio)

    # Final Factor: 结合两部分
    factor = add(part1, part2)
    
    tag = kwargs.get('tag', 'DEFAULT')
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f'F#{factor_name}#{tag}'
    data[factor_col] = factor
    return data.sort_index()