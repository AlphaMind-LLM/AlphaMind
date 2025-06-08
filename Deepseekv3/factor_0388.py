import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_delay, ts_corr, ts_delta, ts_decay_linear, rank, subtract

def factor_0388(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_delta(close, 5), ts_decay_linear(volume, 10), 20)) - rank(ts_delay(vwap, 1)))
    中文描述: 该因子旨在捕捉价格短期变化与成交量长期衰减趋势之间的相关性，并结合前一日的成交量加权平均价(VWAP)的排名来衡量市场动能和反转信号。具体来说，因子首先计算过去5天收盘价的变化量与过去10天线性衰减成交量之间的20天相关性，并对该相关性进行排名。这部分旨在识别价格趋势的强度和成交量在趋势中的持续性配合关系。如果价格变化与衰减的成交量呈现强正相关（排名高），可能意味着价格上涨趋势得到成交量的有效支撑；反之，若呈现强负相关，可能是下跌趋势在放量。然后，减去前一日VWAP的排名。引入VWAP排名是为了捕捉市场成交均价的短期变化趋势，作为多维度的确认信号。整个因子值越大，可能预示着当前上涨的动能越强，或者潜在的卖出信号。
    应用场景：
    1. 捕捉价格趋势与成交量配合的动能信号，适用于趋势跟踪策略。
    2. 结合VWAP作为辅助信号，判断买卖时机。
    3. 可用于量价分析，识别价格变化的持续性。
    """

    # 1. 计算 ts_delta(close, 5)
    delta_close = ts_delta(data['close'], 5)

    # 2. 计算 ts_decay_linear(volume, 10)
    decay_volume = ts_decay_linear(data['vol'], 10)

    # 3. 计算 ts_corr(delta_close, decay_volume, 20)
    corr_result = ts_corr(delta_close, decay_volume, 20)

    # 4. 计算 rank(corr_result)
    rank_corr = rank(corr_result)

    # 5. 计算 ts_delay(vwap, 1)
    delay_vwap_1 = ts_delay(data['vwap'], 1)

    # 6. 计算 rank(delay_vwap_1)
    rank_vwap = rank(delay_vwap_1)

    # 7. 计算 (rank(corr_result) - rank(delay_vwap_1))
    factor = subtract(rank_corr, rank_vwap)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()