import inspect
import numpy as np
from operators import rank, signed_power, ts_delta, ts_std_dev, abs, subtract, ts_rank, multiply

def factor_0214(data, **kwargs):
    """
    数学表达式: (rank(signed_power(ts_delta(vwap - close, 5), 2)) - 0.5) * (1 - ts_rank(ts_std_dev(abs(returns), 20), 10)) * ts_rank(volume, 15)
    中文描述: 新因子VolatilityWeightedPriceReversion旨在捕捉价格均值回归、波动率规避和流动性偏好三个核心市场特征。该因子首先计算过去5天VWAP与Close差值的差分的平方，并通过signed_power保留原始差分方向，然后对这个结果进行排名并中心化，以此衡量均值回归的强度和方向。其次，通过计算过去20天绝对收益率标准差的10天排名倒数来量化规避高波动率的偏好，降低高波动性股票的权重。最后，结合过去15天成交量的排名百分比，引入流动性因素。

    因子值越高，表明股票在近期存在较强的价格均值回归信号（无论向上或向下，但幅度大），同时具备较低的波动性和较好的市场流动性，可能适用于追求风险调整后收益的短期策略。
    """

    # 1. 计算 (vwap - close)
    vwap_close_diff = subtract(data['vwap'], data['close'])

    # 2. 计算 ts_delta(vwap - close, 5)
    delta_vwap_close = ts_delta(vwap_close_diff, 5)

    # 3. 计算 signed_power(ts_delta(vwap - close, 5), 2)
    signed_power_delta = signed_power(delta_vwap_close, 2)

    # 4. 计算 rank(signed_power(ts_delta(vwap - close, 5), 2)) - 0.5
    rank_part = subtract(rank(signed_power_delta), 0.5)

    # 5. 计算 abs(returns)
    abs_returns = abs(data['returns'])

    # 6. 计算 ts_std_dev(abs(returns), 20)
    std_dev_abs_returns = ts_std_dev(abs_returns, 20)

    # 7. 计算 ts_rank(ts_std_dev(abs(returns), 20), 10)
    ts_rank_std_dev = ts_rank(std_dev_abs_returns, 10)

    # 8. 计算 (1 - ts_rank(ts_std_dev(abs(returns), 20), 10))
    vol_weight_part = subtract(1, ts_rank_std_dev)

    # 9. 计算 ts_rank(volume, 15)
    volume_rank_part = ts_rank(data['vol'], 15)

    # 10. 最终因子表达式: (rank(...) - 0.5) * (1 - ts_rank(...)) * ts_rank(volume, 15)
    factor = multiply(rank_part, vol_weight_part, volume_rank_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
