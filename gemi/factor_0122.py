import inspect
import numpy as np
from operators import rank, ts_corr, ts_delay, ts_delta, ts_std_dev, multiply, subtract

def factor_0122(data, **kwargs):
    """
    数学表达式: ((ts_corr(ts_delta(close, 1), ts_delay(vwap, 1), 90) * rank(ts_delta(close, 1))) - (ts_corr(open, close, 10) * rank(ts_std_dev(close, 20))))
    中文描述: 本因子旨在捕捉价格动量与波动率的相对强弱及其异常情况，融合了短期价格变化与长期波动率的相互关系。首先，计算收盘价日变化与滞后一日成交量加权平均价在过去90天的相关性，该相关性反映了当前价格趋势与前期交易强度的一致性，并将其乘以收盘价日变化的排名，强调趋势的强度和方向。然后，减去开盘价与收盘价在10天内的相关性与收盘价在20天内的标准差排名之积，这部分旨在捕捉日内价格变化的一致性与短期价格波动性的异常偏离。最终的因子值结合了趋势的持续性、成交强弱以及波动率的内部结构，试图识别市场中潜在的交易机会或风险。因子值越高，可能表示股票具有更强的、且波动率结构相对健康的上涨动能；反之则可能预示着趋势的减弱或波动性异常。
    应用场景：
    1. 趋势跟踪：因子值较高可能预示着股票具有持续的上涨动能，可用于筛选趋势强劲的股票。
    2. 风险识别：因子值过低或异常波动可能提示当前趋势的不可持续性或潜在的波动风险。
    3. 多因子模型：可作为多因子选股模型中的一个重要组成部分，与其他因子协同捕捉市场机会。
    """
    # 部分1: 价格动量与成交强度相关性
    # 1. 计算 ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)
    # 2. 计算 ts_delay(vwap, 1)
    delay_vwap = ts_delay(data['vwap'], 1)
    # 3. 计算 ts_corr(ts_delta(close, 1), ts_delay(vwap, 1), 90)
    corr_delta_close_delay_vwap = ts_corr(delta_close, delay_vwap, 90)
    # 4. 计算 rank(ts_delta(close, 1))
    rank_delta_close = rank(delta_close, 2)
    # 5. 计算 (ts_corr(ts_delta(close, 1), ts_delay(vwap, 1), 90) * rank(ts_delta(close, 1)))
    part1 = multiply(corr_delta_close_delay_vwap, rank_delta_close)

    # 部分2: 日内相关性与短期波动率
    # 6. 计算 ts_corr(open, close, 10)
    corr_open_close = ts_corr(data['open'], data['close'], 10)
    # 7. 计算 ts_std_dev(close, 20)
    std_dev_close = ts_std_dev(data['close'], 20)
    # 8. 计算 rank(ts_std_dev(close, 20))
    rank_std_dev_close = rank(std_dev_close, 2)
    # 9. 计算 (ts_corr(open, close, 10) * rank(ts_std_dev(close, 20)))
    part2 = multiply(corr_open_close, rank_std_dev_close)

    # 最终因子表达式
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
