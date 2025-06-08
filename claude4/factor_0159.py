import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, indneutralize, ts_sum, ts_delay, multiply, subtract, signed_power, ts_decay_linear

def factor_0159(data, **kwargs):
    """
    数学表达式: (-1 * rank(((ts_sum(signed_power(ts_delta(vwap, 2.5), 0.5), 10) * ts_decay_linear(ts_corr(indneutralize(close, IndClass.sector), returns, 5.0), 15.0)) - ts_delay((ts_sum(signed_power(ts_delta(vwap, 2.5), 0.5), 10) * ts_decay_linear(ts_corr(indneutralize(close, IndClass.sector), returns, 5.0), 15.0)), 20))))
    中文描述: 本因子旨在捕捉市场中成交量加权平均价(VWAP)和回报率趋势的动量反转机会。它结合了因子0069对vwap变化的排序和因子0007的短期动量反转思想，并融入了因子0057的行业中性化和衰减相关性概念。具体而言，因子首先计算过去2.5期vwap变化的符号幂（0.5次方），这可以放大vwap变化的强度同时保留其方向性，然后计算其10期累积和。同时，计算行业中性化的收盘价与回报率在过去5期内的相关性，并进行15期线性衰减。将这两部分结果相乘，得到一个综合指标。随后，计算该综合指标相对于其20期前数值的变化，并对这个变化值进行全市场排名，最后取负值。因子值越小（负的绝对值越大），表明短期vwap变化和行业调整后回报率相关性的综合指标相对于过去有显著下降，可能预示着动量反转的趋势。应用场景：1. 作为反转策略信号：当因子值显著为负时，可能表明股票的短期动量正在减弱或反转，可用于构建卖出此前强势或买入此前弱势的策略。2. 增强多因子模型：可以与其他类型的因子（如价值、质量因子）结合，形成更全面的选股模型。3. 风险管理：识别可能面临短期回调压力的股票，辅助风险控制。
    """
    # 1. 计算 ts_delta(vwap, 2.5)
    data_ts_delta_vwap = ts_delta(data['vwap'], 2.5)
    # 2. 计算 signed_power(ts_delta(vwap, 2.5), 0.5)
    data_signed_power_vwap = signed_power(data_ts_delta_vwap, 0.5)
    # 3. 计算 ts_sum(signed_power(ts_delta(vwap, 2.5), 0.5), 10)
    data_ts_sum_vwap_power = ts_sum(data_signed_power_vwap, 10)

    # 4. 计算 indneutralize(close, IndClass.sector)
    data_indneutralize_close_sector = indneutralize(data['close'], data['industry'])
    # 5. 计算 ts_corr(indneutralize(close, IndClass.sector), returns, 5.0)
    data_ts_corr_close_returns = ts_corr(data_indneutralize_close_sector, data['returns'], 5.0)
    # 6. 计算 ts_decay_linear(ts_corr(indneutralize(close, IndClass.sector), returns, 5.0), 15.0)
    data_ts_decay_linear_corr = ts_decay_linear(data_ts_corr_close_returns, 15.0)

    # 7. 计算 (ts_sum_vwap_power * data_ts_decay_linear_corr)
    # 将两个子表达式相乘
    composite_metric = multiply(data_ts_sum_vwap_power, data_ts_decay_linear_corr)

    # 8. 计算 ts_delay("composite_metric", 20)
    composite_metric_delay = ts_delay(composite_metric, 20)

    # 9. 计算 (composite_metric - composite_metric_delay)
    metric_delta = subtract(composite_metric, composite_metric_delay)

    # 10. 计算 rank(metric_delta)
    ranked_metric_delta = rank(metric_delta)

    # 11. 最终因子值为 -1 * ranked_metric_delta
    factor = -1 * ranked_metric_delta

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
