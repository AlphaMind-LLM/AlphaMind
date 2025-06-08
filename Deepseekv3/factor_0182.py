import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_corr, ts_std_dev, multiply, subtract, ts_rank, ts_delta, add, divide, adv

def factor_0182(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_std_dev(high, 10))) * ((ts_corr(ts_rank(close, 5), ts_delta(volume, 1), 10) + ts_corr(ts_rank(vwap, 3), adv(vol, 30), 10)) / 2)
    中文描述: 该因子旨在捕捉股价波动性、价格动量和成交量变化之间的多维度非线性关系。它沿用了factor_0039中对股价最高价10日标准差进行逆序排名的部分，以此衡量低波动性信号。创新之处在于，它将这一低波动性信号与一个复合的量价相关性指标相乘，而非单一相关性。这个复合指标是两个不同时间尺度和构成元素的相关性的平均值：第一个相关性是过去5天收盘价的排名与成交量日变化量在过去10天内的相关性，旨在捕捉短期价格动量与成交量变化的匹配程度；第二个相关性是过去3天成交量加权平均价(vwap)排名与过去30天平均成交额在过去10天内的相关性，用于捕捉中长期价格趋势与资金活跃度的关系。通过结合短期动量-成交量关系和中长期价格-资金流关系，并对所有相关性进行平均，本因子力求提供一个更稳健、更全面的价量配合信号。因子值较高可能意味着股价波动率较低，并且在不同时间尺度上价格与成交量之间的相关性趋向于正向配合，预示着市场情绪的稳定或潜在的持续上涨动能。应用场景：1. 识别短期内波动趋于平稳，且量价关系呈现健康配合（非背离）的股票，可能预示着稳健上涨趋势的开启。2. 作为多因子模型中的复合量价因子，与其他因子结合使用，提高选股的准确性和稳定性。3. 用于市场情绪分析，因子均值的变化可能反映市场整体的波动性和资金活跃度。
    """
    # 左侧部分：衡量低波动性
    # 1. 计算 ts_std_dev(high, 10)
    data_ts_std_dev_high = ts_std_dev(data['high'], 10)
    # 2. 计算 rank(ts_std_dev(high, 10))
    data_rank_std_dev = rank(data_ts_std_dev_high)
    # 3. 计算 -1 * rank(ts_std_dev(high, 10))
    neg_rank_std_dev = subtract(0, data_rank_std_dev)

    # 右侧部分：复合量价相关性
    # 关联项1：短期价格动量与成交量变化相关性
    # 4. 计算 ts_rank(close, 5)
    ts_rank_close_5 = ts_rank(data['close'], d=5)
    # 5. 计算 ts_delta(volume, 1)
    ts_delta_volume_1 = ts_delta(data['vol'], d=1)
    # 6. 计算 ts_corr(ts_rank(close, 5), ts_delta(volume, 1), 10)
    corr_short_term = ts_corr(ts_rank_close_5, ts_delta_volume_1, d=10)

    # 关联项2：中长期价格趋势与资金活跃度相关性
    # 7. 计算 ts_rank(vwap, 3)
    ts_rank_vwap_3 = ts_rank(data['vwap'], d=3)
    # 8. 计算 adv(vol, 30)
    adv_vol_30 = adv(data['vol'], d=30)
    # 9. 计算 ts_corr(ts_rank(vwap, 3), adv(vol, 30), 10)
    corr_mid_term = ts_corr(ts_rank_vwap_3, adv_vol_30, d=10)

    # 10. 计算 (corr_short_term + corr_mid_term) / 2
    composite_corr = divide(add(corr_short_term, corr_mid_term), 2)

    # 最终因子计算
    factor = multiply(neg_rank_std_dev, composite_corr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()