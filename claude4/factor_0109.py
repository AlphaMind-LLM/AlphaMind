import inspect
import numpy as np
import pandas as pd
from operators import ts_corr, ts_delta, ts_delay, indneutralize, multiply, add, ts_sum, signed_power, ts_decay_linear, abs, ts_rank, adv, divide, ts_std_dev

def factor_0109(data, **kwargs):
    """
    数学表达式: divide(indneutralize(multiply(ts_corr(ts_delta(close, 1), ts_delta(ts_delay(close, 1), 1), d_corr), ts_delta(close, 1)), data['industry']), add(ts_sum(signed_power(ts_delta(close, 1), 2), d_sum), multiply(ts_decay_linear(abs(ts_delta(vwap, 1)), d_decay), divide(ts_rank(adv(vol, d_adv), d_rank), ts_std_dev(turnover_ratio, d_std)))))
    中文描述: 该因子旨在捕捉市场短期动量、反转以及波动率的综合表现，并进行行业中性化处理。相较于之前版本，本因子在分母中进一步精炼了“聪明换手率”的概念，将过去的平均成交量排名与近期换手率的标准差结合，以更细致地反映成交活跃度和稳定性。其核心思想是：在成交量活跃且稳定的时段，价格波动更可能由“知情”交易驱动。 具体计算步骤如下：1. 计算过去d_corr天收盘价日变化与其滞后一日收盘价日变化的相关性，这反映了短期动量的持续性或反转趋势。2. 将上述相关性乘以当前的收盘价日变化，作为动量/反转的信号强度。3. 对此信号强度进行行业中性化处理，以消除行业因素的影响，使其更专注于股票本身的特性。4. 同时，计算过去d_sum天收盘价日变化的平方和作为价格波动率的度量。5. 引入成交量加权平均价(vwap)的日变化绝对值，并对其进行d_decay天的线性衰减。6. 将过去d_adv天平均成交量(adv)的排名（通过ts_rank计算）除以过去d_std天换手率的标准差。此项作为“聪明权重”，排名越高表示成交越活跃，标准差越低表示活跃度越稳定。这种组合旨在识别那些既活跃又稳定的交易时段。7. 最终，将行业中性化后的动量/反转信号强度，除以价格波动率与加权后的成交量波动性指标之和。该因子进一步融合了参考因子0008（短期变化趋势和反转）、0047（行业中性化、短期价格动量与长期波动率比率）以及0095（量价关系、衰减、短期变化）的部分思想，并通过对“聪明换手率”的创新性处理，试图构建一个更全面、更具前瞻性的动量-反转-波动率指标。 其应用场景包括：动量策略、反转策略、波动率交易策略，或作为机器学习模型的输入特征。 当因子值较高时，可能预示着股票具有较强的、持续的动量表现且波动率或成交量活跃度相对理性；当因子值较低时，可能预示着反转或波动剧烈，不确定性增加。 参数：d_corr (相关性周期), d_sum (平方和周期), d_decay (线性衰减周期), d_adv (adv周期), d_rank (ts_rank周期), d_std (ts_std_dev周期)。
    """

    # 定义参数，可根据需要调整默认值
    d_corr = kwargs.get('d_corr', 60)
    d_sum = kwargs.get('d_sum', 60)
    d_decay = kwargs.get('d_decay', 60)
    d_adv = kwargs.get('d_adv', 30)
    d_rank = kwargs.get('d_rank', 5)
    d_std = kwargs.get('d_std', 10)

    # 1. 计算 ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)

    # 2. 计算 ts_delay(close, 1)
    delay_close = ts_delay(data['close'], 1)

    # 3. 计算 ts_delta(ts_delay(close, 1), 1)
    delta_delay_close = ts_delta(delay_close, 1)

    # 4. 计算 ts_corr(ts_delta(close, 1), ts_delta(ts_delay(close, 1), 1), d_corr)
    corr_delta = ts_corr(delta_close, delta_delay_close, d_corr)

    # 5. 计算 (ts_corr(...) * ts_delta(close, 1)) - 分子的一部分
    numerator_part = multiply(corr_delta, delta_close)

    # 6. 对分子的一部分进行行业中性化处理
    # 注意：这里假设data['industry']是包含行业分类信息的列
    # 并且operators中的indneutralize函数可以直接处理Series和str
    neutralized_numerator = indneutralize(numerator_part, data['industry'])

    # 7. 计算 ts_sum(signed_power(ts_delta(close, 1), 2), d_sum) - 分母的第一部分 (价格波动率)
    close_volatility = ts_sum(signed_power(delta_close, 2), d_sum)

    # 8. 计算 abs(ts_delta(vwap, 1))
    abs_delta_vwap = abs(ts_delta(data['vwap'], 1))

    # 9. 计算 ts_decay_linear(abs(ts_delta(vwap, 1)), d_decay)
    decayed_vwap_delta = ts_decay_linear(abs_delta_vwap, d_decay)

    # 10. 计算 adv(vol, d_adv)
    adv_vol = adv(data['vol'], d_adv)

    # 11. 计算 ts_rank(adv(vol, d_adv), d_rank)
    rank_adv_vol = ts_rank(adv_vol, d_rank)

    # 12. 计算 ts_std_dev(turnover_ratio, d_std)
    std_dev_turnover = ts_std_dev(data['turnover_ratio'], d_std)

    # 为了避免除以零，对 std_dev_turnover 进行处理，例如加上一个很小的常数
    # 或者将其中的0替换为NaN，让后续的divide函数处理NaN
    # 这里直接使用divide函数，如果std_dev_turnover中有0，divide会返回inf或NaN，需注意
    # 通常建议在实际应用中对分母进行epsilon处理，以提高数值稳定性
    # std_dev_turnover[std_dev_turnover == 0] = np.nan # 或者一个很小的正数

    # 13. 计算 (ts_rank(adv(vol, d_adv), d_rank) / ts_std_dev(turnover_ratio, d_std)) - 聪明权重
    # 注意：这里需要处理除数为0的情况，如果ts_std_dev计算结果存在0
    # 由于operators里面divide没有filter参数，需要手动处理0
    smart_weight = pd.Series(np.nan, index=data.index)
    valid_indices = std_dev_turnover[std_dev_turnover != 0].index
    smart_weight.loc[valid_indices] = divide(rank_adv_vol.loc[valid_indices], std_dev_turnover.loc[valid_indices])


    # 14. 计算 multiply(ts_decay_linear(abs(ts_delta(vwap, 1)), d_decay), smart_weight) - 分母的第二部分
    vwap_weighted_volatility = multiply(decayed_vwap_delta, smart_weight)

    # 15. 计算分母
    denominator = add(close_volatility, vwap_weighted_volatility)

    # 为了避免除以零，对 denominator 进行处理
    # denominator[denominator == 0] = np.nan # 或者一个很小的正数

    # 16. 计算最终因子
    factor = pd.Series(np.nan, index=data.index)
    valid_denom_indices = denominator[denominator.abs() > 1e-9].index # 避免浮点数接近0
    factor.loc[valid_denom_indices] = divide(neutralized_numerator.loc[valid_denom_indices], denominator.loc[valid_denom_indices])
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
