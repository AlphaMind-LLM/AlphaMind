import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, signed_power, divide, add, ts_rank, adv, multiply

def factor_0337(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(vwap, returns, 5), 10)) * signed_power(ts_delta(close, 1), 3)) / (1 + ts_std_dev(close, 20)) + (rank(ts_corr(ts_rank(vwap, 15), adv(vol, 60), 10)) * ts_rank(vol, 5))
    中文描述: MomentumReversalScore (MVR) 因子旨在捕捉市场中短期价格动量与反转的交替信号，并结合了量价关系、波动率调整以及对极端情况的敏感性。该因子综合了以下几个创新点：

    1. **衰减相关性与价格变化立方**：首先计算成交量加权平均价(vwap)与日收益率(returns)在过去5天内的相关性，并进行10天线性衰减处理，对结果进行截面排名。这部分旨在捕捉短期价格与即时收益的同步性，通过衰减强调近期变化。随后，将当日收盘价变化(ts_delta(close, 1))进行立方运算并保留符号，这能放大极端的价格变动，使其在因子计算中占比更大。
    2. **波动率调整**：将第一部分的结果除以 (1 + 过去20天收盘价的标准差)，通过这种方式规避高波动性股票。当波动率较低时，因子值能更好地反映其捕捉到的趋势或反转信号，从而筛选出更稳定的交易机会。
    3. **量价趋势协同**：计算过去15天vwap的时序排名与过去60天平均成交量(adv(vol, 60))的截面排名在过去10天内的相关性，并对该相关性进行截面排名。这一部分借鉴了Factor_0093和Factor_0289中对vwap和adv的运用，旨在识别长期量价趋势的共振。
    4. **短期成交量排名强化**：将量价趋势协同部分的结果与过去5天成交量(vol)的时序排名相乘。这能进一步提升因子对短期交易活跃度的敏感性，当价格和成交量同时表现出特定趋势时，因子值得到强化。

    应用场景：
    - **短期交易策略**：高因子值可能预示着股票具有较强的短期动量或反转潜力，同时伴随健康的量价配合，适合进行短期买入或卖出操作。
    - **风险规避**：通过波动率调整，该因子有助于识别在给定信号强度下风险相对较低的标的，适用于风险厌恶型投资者。
    - **多因子模型补充**：可作为现有动量、反转或量价策略的有效补充，提升多因子模型的预测能力和多样性。
    """

    # 第一部分: 衰减相关性与价格变化立方，并进行波动率调整
    # 1. 计算 ts_corr(vwap, returns, 5)
    corr_vwap_returns = ts_corr(data['vwap'], data['returns'], d=5)

    # 2. 计算 ts_decay_linear(corr_vwap_returns, 10)
    decay_corr_vwap_returns = ts_decay_linear(corr_vwap_returns, d=10)

    # 3. 对 decay_corr_vwap_returns 进行排名
    rank_decay_corr = rank(decay_corr_vwap_returns)

    # 4. 计算 ts_delta(close, 1)
    delta_close_1 = ts_delta(data['close'], d=1)

    # 5. 计算 signed_power(delta_close_1, 3)
    signed_power_delta_close = signed_power(delta_close_1, y=3)

    # 6. 计算 numerator_part1 = rank_decay_corr * signed_power_delta_close
    numerator_part1 = multiply(rank_decay_corr, signed_power_delta_close)

    # 7. 计算 ts_std_dev(close, 20)
    std_dev_close_20 = ts_std_dev(data['close'], d=20)

    # 8. 计算 denominator_part1 = (1 + std_dev_close_20)
    denominator_part1 = add(1, std_dev_close_20)
    denominator_part1 = denominator_part1.replace(0, np.nan).fillna(1e-6) # 避免除以0

    # 9. 计算 part1 = numerator_part1 / denominator_part1
    part1 = divide(numerator_part1, denominator_part1)

    # 第二部分: 量价趋势协同与短期成交量排名强化
    # 10. 计算 ts_rank(vwap, 15)
    ts_rank_vwap_15 = ts_rank(data['vwap'], d=15)

    # 11. 计算 adv(vol, 60)
    data['adv60'] = adv(data['vol'], d=60)

    # 12. 计算 ts_corr(ts_rank_vwap_15, rank(adv60), 10)
    corr_ts_rank_vwap_adv60 = ts_corr(ts_rank_vwap_15, rank(data['adv60']), d=10)

    # 13. 对 corr_ts_rank_vwap_adv60 进行排名
    rank_corr_vwap_adv60 = rank(corr_ts_rank_vwap_adv60)

    # 14. 计算 ts_rank(vol, 5)
    ts_rank_vol_5 = ts_rank(data['vol'], d=5)

    # 15. 计算 part2 = rank_corr_vwap_adv60 * ts_rank_vol_5
    part2 = multiply(rank_corr_vwap_adv60, ts_rank_vol_5)

    # 最终因子值
    factor = add(part1, part2)

    # 清理临时创建的adv60列
    del data['adv60']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
