import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, ts_decay_linear, ts_delay, multiply, subtract, adv

def factor_0313(data, **kwargs):
    """
    数学表达式: (-1 * rank((ts_decay_linear(ts_delta(vwap, 2), 5) * ts_corr(rank(low), adv(vol, 60), 10)) - ts_delay((ts_decay_linear(ts_delta(vwap, 2), 5) * ts_corr(rank(low), adv(vol, 60), 10)), 15)))
    中文描述: 本因子旨在捕捉市场中成交量加权平均价(VWAP)的短期价格动量与量价关系的综合动量反转机会。它融合了因子0159的VWAP动量反转思想、因子0003的低价排名概念以及因子0254的成交量加权平均、长期平均成交额相关性。具体而言，因子首先计算过去2期VWAP变化并进行5期线性衰减，以捕捉短期VWAP趋势。同时，计算最低价的排名与60日平均成交额的排名在过去10期内的相关性，用以衡量量价协同强度。将这两部分结果相乘，得到一个综合度量。随后，计算该综合度量相对于其15期前数值的变化，并对这个变化值进行全市场排名，最后取负值。因子值越小（负的绝对值越大），表明短期VWAP动量和量价协同强度综合指标相对于过去有显著下降，可能预示着动量反转的趋势。应用场景：1. 作为反转策略信号：当因子值显著为负时，可能表明股票的短期上升动能正在减弱或反转，可用于构建卖出此前强势或买入此前弱势的策略。2. 增强多因子模型：可以与其他类型的因子（如价值、质量因子）结合，形成更全面的选股模型。3. 风险管理：识别可能面临短期回调压力的股票，辅助风险控制。
    """

    # 1. 计算短期VWAP动量并线性衰减
    # 借鉴因子0159中的VWAP变化和decay linear
    vwap_delta = ts_delta(data['vwap'], 2)  # 短期VWAP变化，例如2期
    vwap_decayed_momentum = ts_decay_linear(vwap_delta, 5) # 5期线性衰减

    # 2. 计算低价排名与长期平均成交额的排名相关性
    # 借鉴因子0003的rank(low)和因子0254的adv(vol, 60)和ts_corr
    rank_low = rank(data['low']) # 最低价排名
    data['adv60'] = adv(data['vol'], 60) # 60日平均成交额
    rank_adv60 = rank(data['adv60']) # 60日平均成交额排名
    price_volume_corr = ts_corr(rank_low, rank_adv60, 10) # 10期相关性

    # 清理临时列
    del data['adv60']

    # 3. 将VWAP动量和量价相关性相乘，得到综合度量
    combined_metric = multiply(vwap_decayed_momentum, price_volume_corr)

    # 4. 计算综合度量相对于其15期前数值的变化
    combined_metric_delay = ts_delay(combined_metric, 15)
    metric_delta = subtract(combined_metric, combined_metric_delay)

    # 5. 对变化值进行全市场排名并取负值
    factor = -1 * rank(metric_delta)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
