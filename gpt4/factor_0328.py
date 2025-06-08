import inspect
import os
import sys
# parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(parent_dir)
from operators import rank, ts_delta, ts_corr, ts_covariance, multiply

def factor_0328(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_covariance(ts_delta(vwap, 5), ts_corr(rank(vol), rank(close), 10), 15)))
    中文描述: 该因子旨在捕捉价格和量价相关性之间的长期离散动量。它首先计算过去5天VWAP的差分作为价格动量，反映价格变化的内在趋势。同时，计算过去10天成交量和收盘价的排序相关性，以衡量量价配合的强度和方向。然后，该因子进一步计算这两种动量在过去15天内的协方差，旨在发现价格趋势与量价关系强度之间的非线性、长期同步性或背离。最后，对协方差结果进行排序并取负，使得当价格动量与量价相关性动量呈现负协方差（即二者趋势相反，可能暗示背离和潜在反转）时，因子值越大。
    应用场景：
    1. 反转策略：高因子值可能指示市场存在潜在的价格反转机会。
    2. 趋势强度修正：结合传统趋势指标，该因子有助于识别趋势的健康程度和可持续性。
    3. 风险管理：当因子值极端时，可能预示市场结构正在发生显著变化，需要调整投资策略或提高警惕。
    """
    # 1. 计算 ts_delta(vwap, 5) 作为价格动量
    vwap_delta = ts_delta(data['vwap'], d=5)

    # 2. 计算 rank(vol) 和 rank(close)
    rank_vol = rank(data['vol'])
    rank_close = rank(data['close'])

    # 3. 计算 ts_corr(rank(vol), rank(close), 10) 作为量价相关性动量
    vol_close_corr = ts_corr(rank_vol, rank_close, d=10)

    # 4. 计算 ts_covariance(vwap_delta, vol_close_corr, 15)
    covariance = ts_covariance(vwap_delta, vol_close_corr, d=15)

    # 5. 计算 rank(covariance)
    rank_covariance = rank(covariance)

    # 6. 取负号
    factor = multiply(-1, rank_covariance)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()