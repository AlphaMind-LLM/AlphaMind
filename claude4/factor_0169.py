import inspect
import numpy as np
import pandas as pd
from operators import ts_corr, ts_delta, ts_delay, indneutralize, multiply, add, ts_sum, signed_power, ts_decay_linear, abs, ts_rank, adv, divide, ts_std_dev, rank

def factor_0169(data, **kwargs):
    """
    数学表达式: divide(indneutralize(multiply(ts_corr(ts_delta(close, d_delta_close), ts_delay(ts_delta(close, d_delta_close), d_delay_close_delta)), ts_delta(close, d_delta_close)), data['industry']), add(ts_sum(signed_power(ts_delta(close, d_sigma), 2), d_sum_sigma), multiply(ts_decay_linear(abs(ts_delta(vwap, d_vwap_delta)), d_decay_vwap), divide(ts_rank(adv(vol, d_adv_vol), d_rank_adv), add(ts_std_dev(turnover_ratio, d_std_turnover), ts_corr(rank(open), rank(adv(vol, d_adv_rank_corr)), d_corr_open_adv))))))
    中文描述: 该因子旨在通过结合短期动量、反转信号、价格波动率、成交量活跃度以及开盘价与成交额均值之间的相关性，捕捉市场中更深层次的交易信号。其创新性体现在：1. 分子部分强化了短期价格变化与其滞后变化的关联，以更精确地捕捉动量和反转的微观结构。2. 分母部分引入了多维度的市场活力和稳定性衡量，其中 '聪明换手率' 的概念被进一步扩展，不仅考虑了成交量排名和换手率标准差，还创造性地结合了开盘价排名与短期平均成交额排名之间的相关性，试图识别'知情交易'时段的稳定性。3. 通过行业中性化处理，确保因子值更多反映个股而非行业共性。高因子值可能预示着股票动量持续性强，且市场参与者交易理性有序；低因子值可能预示着趋势反转或市场异常波动。应用场景包括构建动量/反转策略，识别高流动性、高质量交易的股票，也可作为机器学习模型的丰富特征。参数：d_delta_close (收盘价变化周期), d_delay_close_delta (滞后收盘价变化周期), d_sigma (价格波动率计算周期), d_sum_sigma (价格波动率求和周期), d_vwap_delta (VWAP变化周期), d_decay_vwap (VWAP衰减周期), d_adv_vol (成交量平均周期), d_rank_adv (成交量排名周期), d_std_turnover (换手率标准差周期), d_adv_rank_corr (开盘价与成交量排名相关性周期), d_corr_open_adv (开盘价与成交量排名相关性计算周期)。
    """

    # 定义参数，可根据需要调整默认值
    d_delta_close = kwargs.get('d_delta_close', 1)
    d_delay_close_delta = kwargs.get('d_delay_close_delta', 1)
    d_sigma = kwargs.get('d_sigma', 1)
    d_sum_sigma = kwargs.get('d_sum_sigma', 60)
    d_vwap_delta = kwargs.get('d_vwap_delta', 1)
    d_decay_vwap = kwargs.get('d_decay_vwap', 60)
    d_adv_vol = kwargs.get('d_adv_vol', 30)
    d_rank_adv = kwargs.get('d_rank_adv', 5)
    d_std_turnover = kwargs.get('d_std_turnover', 10)
    d_adv_rank_corr = kwargs.get('d_adv_rank_corr', 15)
    d_corr_open_adv = kwargs.get('d_corr_open_adv', 20)

    # 分子部分：短期动量与反转信号
    # Ts_delta(close, d_delta_close)
    delta_close = ts_delta(data['close'], d_delta_close)

    # Ts_delay(ts_delta(close, d_delta_close), d_delay_close_delta)
    delayed_delta_close = ts_delay(delta_close, d_delay_close_delta)

    # Ts_corr(ts_delta(close, d_delta_close), ts_delay(ts_delta(close, d_delta_close), d_delay_close_delta))
    corr_momentum_reversal = ts_corr(delta_close, delayed_delta_close)

    # Multiply(ts_corr(...), ts_delta(close, d_delta_close))
    weighted_momentum_reversal = multiply(corr_momentum_reversal, delta_close)

    # Indneutralize(..., data['industry'])
    neutralized_numerator = indneutralize(weighted_momentum_reversal, data['industry'])

    # 分母部分：价格波动率与扩展的“聪明换手率”
    # Ts_sum(signed_power(ts_delta(close, d_sigma), 2), d_sum_sigma) - 价格波动率
    price_volatility = ts_sum(signed_power(ts_delta(data['close'], d_sigma), 2), d_sum_sigma)

    # ts_decay_linear(abs(ts_delta(vwap, d_vwap_delta)), d_decay_vwap) - VWAP变化衰减
    decayed_vwap_delta = ts_decay_linear(abs(ts_delta(data['vwap'], d_vwap_delta)), d_decay_vwap)

    # ts_rank(adv(vol, d_adv_vol), d_rank_adv) - 成交量排名
    rank_adv_vol = ts_rank(adv(data['vol'], d_adv_vol), d_rank_adv)

    # ts_std_dev(turnover_ratio, d_std_turnover) - 换手率标准差
    std_dev_turnover = ts_std_dev(data['turnover_ratio'], d_std_turnover)
    
    # 为了避免除以零，对 std_dev_turnover 进行处理
    std_dev_turnover_safe = std_dev_turnover.replace(0, np.nan) # 或者替换为很小的正数
    
    # rank(open) - 开盘价排名
    rank_open = rank(data['open'])

    # adv(vol, d_adv_rank_corr) - 短期平均成交额
    adv_rank_corr = adv(data['vol'], d_adv_rank_corr)
    
    # rank(adv(vol, d_adv_rank_corr)) - 短期平均成交额排名
    rank_adv_rank_corr = rank(adv_rank_corr)

    # ts_corr(rank(open), rank(adv(vol, d_adv_rank_corr)), d_corr_open_adv) - 开盘价与成交额排名相关性
    corr_open_adv = ts_corr(rank_open, rank_adv_rank_corr, d_corr_open_adv)

    # 分母的聪明权重部分：divide(ts_rank(adv(vol, d_adv_vol), d_rank_adv), add(ts_std_dev(turnover_ratio, d_std_turnover), ts_corr(rank(open), rank(adv(vol, d_adv_rank_corr)), d_corr_open_adv)))
    # 确保 std_dev_turnover_safe 不为零，同时确保 corr_open_adv 不为 NaN
    denominator_smart_weight = add(std_dev_turnover_safe, corr_open_adv)
    
    smart_weight = pd.Series(np.nan, index=data.index)
    # 同样避免除以零、NaN，使用一个很小的epsilon或过滤掉非法的分母值
    valid_denominator_smart_weight_indices = denominator_smart_weight[denominator_smart_weight.abs() > 1e-9].index
    smart_weight.loc[valid_denominator_smart_weight_indices] = divide(rank_adv_vol.loc[valid_denominator_smart_weight_indices], denominator_smart_weight.loc[valid_denominator_smart_weight_indices])


    # multiply(ts_decay_linear(...), smart_weight)
    volume_weighted_metric = multiply(decayed_vwap_delta, smart_weight)

    # Final Denominator: add(price_volatility, volume_weighted_metric)
    final_denominator = add(price_volatility, volume_weighted_metric)

    # 为了避免除以零，对 final_denominator 进行处理，将其中的0替换为NaN，或者用一个很小的常数替代
    # final_denominator[final_denominator == 0] = np.nan # 或者替换为很小的正数

    # 最终因子
    factor = pd.Series(np.nan, index=data.index) # 初始化为NaN，保持索引一致
    valid_final_denom_indices = final_denominator[final_denominator.abs() > 1e-9].index # 避免浮点数接近0
    factor.loc[valid_final_denom_indices] = divide(neutralized_numerator.loc[valid_final_denom_indices], final_denominator.loc[valid_final_denom_indices])

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
