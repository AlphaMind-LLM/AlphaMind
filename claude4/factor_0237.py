import inspect
import numpy as np
from operators import ts_sum, ts_delay, ts_corr, rank, ts_scale, multiply, subtract, divide

def factor_0237(data, **kwargs):
    """
    数学表达式: ts_scale(multiply(subtract(divide(ts_sum(close, 8), 8), ts_delay(vwap, 2)), rank(ts_corr(vol, high, 5))))
    中文描述: 该因子旨在捕捉价格动量在成交量加权平均价视角下的变化，并结合成交量与价格波动的关系。它首先计算过去8天收盘价的平均值，并与前2天的成交量加权平均价的差异，这旨在识别剔除短期噪音后的价格趋势动量。接着，计算成交量与最高价在过去5天内的相关性排名，以量化成交量对价格极端波动的支持程度。最后，将这两个部分相乘，并通过标准化处理，使因子值在可比范围内，从而反映价格趋势的强度及其在成交量维度上的可靠性。应用场景包括：1. 趋势确认：因子值越高，可能表示价格上涨趋势越强，且得到成交量积极配合；2. 潜在反转：当因子值从高位迅速下跌时，可能预示着当前趋势的衰弱或即将反转；3. 超买超卖信号：结合其他超买超卖指标，可作为辅助判断。
    """
    # 1. 计算过去8天收盘价的平均值
    sum_close_8 = ts_sum(data['close'], 8)
    avg_close_8 = divide(sum_close_8, 8)

    # 2. 计算前2天的成交量加权平均价(vwap)
    delay_vwap_2 = ts_delay(data['vwap'], 2)

    # 3. 计算 (过去8天收盘价平均值 - 前2天vwap)
    price_momentum = subtract(avg_close_8, delay_vwap_2)

    # 4. 计算成交量与最高价在过去5天内的相关性
    vol_high_corr = ts_corr(data['vol'], data['high'], 5)

    # 5. 对相关性进行排名
    rank_vol_high_corr = rank(vol_high_corr)

    # 6. 将价格动量与排名后的相关性相乘
    intermediate_result = multiply(price_momentum, rank_vol_high_corr)

    # 7. 对结果进行标准化处理
    factor = ts_scale(intermediate_result)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
