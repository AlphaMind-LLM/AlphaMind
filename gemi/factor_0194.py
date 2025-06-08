import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, add, multiply, ts_delay, ts_std_dev, divide, adv, ts_decay_linear

def factor_0194(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(multiply(ts_corr(returns, ts_delay(returns, 1), 5), rank(ts_delta(add(close, open), 3))), ts_decay_linear(ts_std_dev(divide(vol, adv(vol, 20)), 10), 5))))
    中文描述: MomentumReversalVolumeInertia因子旨在捕捉股票短期动量反转与成交量惯性之间的关系。该因子首先计算过去5天收益率与其滞后一天收益率的相关性，这部分用来衡量短期动量的持续性或反转趋势。接着，计算过去3天收盘价与开盘价之和（代表日内平均价格水平）的变化量，并对其进行排序，以捕捉价格趋势的加速或减速。这两部分通过乘法结合，形成一个“价格动量反转”的综合指标。最后，计算过去10天成交量与20天平均成交额比值的标准差，并进行5日线性衰减加权，这部分衡量的是交易活跃度的波动性和惯性。将“价格动量反转”指标与“交易活跃度惯性”指标相加，并对总和进行全局排序后取反。高的因子值表明股票短期内可能存在动量反转（例如，此前上涨但近期趋势放缓或反转），同时伴随着交易活跃度的稳定或持续。
    应用场景：
    1. 短期反转策略：寻找那些经过前期快速上涨或下跌后，近期动量开始衰减或反转，同时成交量保持相对活跃的股票，可能预示着短期回调或反弹机会。
    2. 规避风险：识别动量持续性强且成交量异常放大的股票，如果其前期涨幅较大，可能存在过热风险。
    3. 量价协同验证：该因子综合考虑了价格动量和成交量惯性，可用于验证价格信号的可靠性，避免盲目追涨杀跌。
    """

    # ------ 价格动量反转部分 ------

    # 1. 计算滞后1天的收益率
    delayed_returns = ts_delay(data['returns'], 1)

    # 2. 计算收益率与其滞后一天收益率的5日相关性
    corr_returns_delay_returns = ts_corr(data['returns'], delayed_returns, 5)

    # 3. 计算日内平均价格水平 (close + open)
    avg_price = add(data['close'], data['open'])

    # 4. 计算日内平均价格水平的3日变化量
    delta_avg_price = ts_delta(avg_price, 3)

    # 5. 对日内平均价格水平的变化量进行排序
    ranked_delta_avg_price = rank(delta_avg_price)

    # 6. 结合相关性和排序后的价格变化量 (价格动量反转指标)
    momentum_reversal_indicator = multiply(corr_returns_delay_returns, ranked_delta_avg_price)

    # ------ 成交量惯性部分 ------

    # 7. 计算20日平均成交额
    adv_vol_20 = adv(data['vol'], 20)

    # 8. 计算成交量与平均成交额的比值
    vol_ratio = divide(data['vol'], adv_vol_20)

    # 9. 计算成交量比值的10日标准差
    std_dev_vol_ratio = ts_std_dev(vol_ratio, 10)

    # 10. 对成交量比值标准差进行5日线性衰减加权
    decay_linear_vol_inertia = ts_decay_linear(std_dev_vol_ratio, 5)

    # ------ 综合因子计算 ------

    # 11. 将价格动量反转指标与成交量惯性指标相加
    combined_raw_factor = add(momentum_reversal_indicator, decay_linear_vol_inertia)

    # 12. 对综合因子进行全局排序并取负
    factor = multiply(-1, rank(combined_raw_factor))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()