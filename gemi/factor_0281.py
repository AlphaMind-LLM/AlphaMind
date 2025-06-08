import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_sum, ts_scale, signed_power, ts_std_dev, add, multiply, subtract, divide

def factor_0281(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_delta(ts_corr(high, vol, 5), 5), ts_scale(ts_sum(returns, 10) / ts_sum(ts_sum(returns, 2), 3))))) * rank(add(signed_power(returns, 2), ts_std_dev(vwap, 20))))
    中文描述: 本因子旨在捕捉短期市场反转机会，结合了量价关系变化速率、标准化处理的短期收益动量，以及复合的价格波动率。它通过以下步骤计算：首先，计算过去5天最高价与成交量的相关性，并取其5日差分，以衡量量价关系变化的速率。同时，计算过去10天收益率总和与过去3天内每日过去2天收益率总和总和的比值，并进行时间序列标准化，以量化短期收益动量。将这两个子结果相加，并进行排名，形成第一个综合信号。其次，计算当日收益率的平方（衡量收益率的离散程度）与过去20天成交量加权平均价的标准差之和，并进行排名，以捕捉价格波动性和市场交易行为的动态结合。最后，将上述两个排名结果相乘并取负号。负号表示该因子值越高，可能预示着股票具有更大的短期反转潜力，即当因子值较大时，该股票可能处于超买或超卖状态，具有反转趋势。
    应用场景：
    1. 识别潜在的短期反转机会：当因子值较高时，可能预示着股票处于短期超买或超卖状态，具有反转潜力，可考虑反向操作。
    2. 辅助趋势判断：结合其他趋势指标，验证或辅助判断市场拐点和趋势反转。
    3. 构建量化交易策略：适用于构建中短线交易策略，尤其适合对市场情绪、流动性和波动率变化敏感的策略。
    """

    # 1. 计算 ts_delta(ts_corr(high, vol, 5), 5)
    # 借鉴 factor_0021 中量价关系变化速率的捕捉
    corr_high_vol_5 = ts_corr(data['high'], data['vol'], 5)
    delta_corr_5 = ts_delta(corr_high_vol_5, 5)

    # 2. 计算 ts_scale(ts_sum(returns, 10) / ts_sum(ts_sum(returns, 2), 3))
    # 借鉴 factor_0055 中短期收益动量的计算，并加入标准化处理
    ts_sum_returns_10 = ts_sum(data['returns'], 10)
    ts_sum_returns_2 = ts_sum(data['returns'], 2)
    ts_sum_ts_sum_returns_2_3 = ts_sum(ts_sum_returns_2, 3)
    momentum_ratio = divide(ts_sum_returns_10, ts_sum_ts_sum_returns_2_3)
    scaled_momentum_ratio = ts_scale(momentum_ratio)

    # 3. 计算并排名第一个综合信号 (量价变化速率与标准化收益动量之和的排名)
    signal_1_raw = add(delta_corr_5, scaled_momentum_ratio)
    rank_signal_1 = rank(signal_1_raw)

    # 4. 计算 signed_power(returns, 2) (收益率的平方，保持符号)
    # 借鉴了波动率和收益率结合的思想，但使用收益率的平方来衡量其离散程度
    returns_squared = signed_power(data['returns'], 2)

    # 5. 计算 ts_std_dev(vwap, 20) (vwap的长期波动率)
    # 借鉴 factor_0021 中价格波动率的计算，但使用vwap而非close，更能反映真实交易价格波动
    std_dev_vwap_20 = ts_std_dev(data['vwap'], 20)

    # 6. 计算并排名第二个综合信号 (收益率平方与vwap波动率之和的排名)
    signal_2_raw = add(returns_squared, std_dev_vwap_20)
    rank_signal_2 = rank(signal_2_raw)

    # 7. 最终因子计算：两个排名结果相乘并取负号
    factor = multiply(-1, multiply(rank_signal_1, rank_signal_2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()