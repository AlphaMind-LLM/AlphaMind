import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, ts_sum, add, multiply, divide

def factor_0145(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_decay_linear(vwap, 7)), rank(ts_delta(volume, 5)), 12) + ts_std_dev(rank(add(high, close)), 10) / ts_sum(volume, 5))
    中文描述: 本因子旨在捕捉市场中由成交量加权价格动量与成交量变化驱动的短期反转信号，并结合价格波动与成交活跃度的关系进行调整。具体而言，因子前半部分通过计算过去7天vwap的线性衰减值并对其排名，以及过去5天成交量差值并对其排名，然后计算这两个排名在过去12天内的相关性，并取负值，以衡量价格趋势和成交量变化之间的反向关系。因子后半部分计算最高价与收盘价之和的排名在过去10天内的标准差，除以过去5天的成交量总和。这旨在捕捉价格波动性，并将其与短期成交量活跃度进行关联，以识别异常的波动模式。最后，将前半部分和后半部分相加。当因子值较低（负值较大）时，可能预示着vwap的衰减趋势与成交量变化呈现强负相关，同时加权后的价格波动性相对较低且成交量活跃度高，这可能暗示市场超卖或超买，存在短期反转。
    应用场景:
    1. 短期反转策略：当因子值达到极端低点时，可能预示着价格超卖，量价关系出现异常，结合相对稳定的波动性，可能存在买入机会。
    2. 波动率调整的交易：因子包含了对加权价格波动率的考量，有助于识别在不同波动率环境下具有特定量价特征的交易机会，尤其是在波动率相对平稳，但量价关系预示反转时。
    3. 市场情绪识别：通过量价关系的负相关性和波动特征，可以间接反映市场情绪的极端化和潜在逆转。
    """

    # Factor_0075 的 vwap衰减部分
    # 1. 计算 ts_decay_linear(vwap, 7)
    decayed_vwap = ts_decay_linear(data['vwap'], d=7)
    # 2. 计算 rank(ts_decay_linear(vwap, 7))
    rank_decayed_vwap = rank(decayed_vwap)

    # Factor_0075 / Factor_0002 的 volume部分
    # 3. 计算 ts_delta(volume, 5)
    delta_volume = ts_delta(data['vol'], d=5)
    # 4. 计算 rank(ts_delta(volume, 5))
    rank_delta_volume = rank(delta_volume)

    # Factor_0002 的 ts_corr 部分
    # 5. 计算 ts_corr(rank(ts_decay_linear(vwap, 7)), rank(ts_delta(volume, 5)), 12)
    corr_part = ts_corr(rank_decayed_vwap, rank_delta_volume, d=12)

    # 6. 计算 -1 * corr_part
    part1 = multiply(-1, corr_part)

    # Factor_0059 的 price difference 部分的变体
    # 7. 计算 add(high, close) 作为新的价格参照
    high_plus_close = add(data['high'], data['close'])
    # 8. 计算 rank(add(high, close))
    rank_high_plus_close = rank(high_plus_close)
    # 9. 计算 ts_std_dev(rank(add(high, close)), 10)
    std_dev_rank_high_plus_close = ts_std_dev(rank_high_plus_close, d=10)

    # Factor_0059 的 volume 部分的变体，捕捉短期成交量活跃度
    # 10. 计算 ts_sum(volume, 5)
    sum_volume_5 = ts_sum(data['vol'], d=5)

    # 11. 计算 ts_std_dev(...) / ts_sum(volume, 5)
    part2 = divide(std_dev_rank_high_plus_close, sum_volume_5)

    # Final Factor
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()