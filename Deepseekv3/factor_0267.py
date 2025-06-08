import inspect
from Deepseekv3.operators import ts_corr, ts_decay_linear, ts_delta, rank, subtract

def factor_0267(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(ts_decay_linear(ts_delta(close, 5) - ts_delta(close, 10), 5), rank(ts_decay_linear(vol, 20)), 15))
    中文描述: 该因子旨在捕捉股价加速（或减速）与成交量活跃度之间的负相关关系。首先，计算收盘价的5日差分与10日差分之差，以衡量股价的加速度，并对其进行5日线性衰减加权，以突出近期加速度的影响。同时，对成交量进行20日线性衰减加权后计算其排名，反映成交量的相对活跃度及衰减影响。最后，计算这两个衰减趋势指标在过去15天的相关系数，并取负值。负相关系数越大，表示股价加速度与成交量活跃度之间存在明显的反向关系，这可能预示着价格趋势的持续性面临挑战，或者说，某种价格运动（无论是加速上涨还是加速下跌）并未得到成交量的有效支持，从而识别潜在的趋势反转或不可持续的动能。该因子可用于识别量价背离信号，辅助反转策略或趋势动能衰竭的判断。例如，当因子值较高时，可能意味着股价加速上涨但成交量活跃度下降，预示着上涨动能的不可持续性；反之，当因子值较低（负值）时，可能意味着股价加速下跌但成交量活跃度上升，预示着潜在的恐慌性抛售或筑底机会。参数说明：'ts_delta(close, 5) - ts_delta(close, 10)'通过比较短期和中期动量来捕捉加速度；'ts_decay_linear'用于对近期数据赋予更高权重；'rank'用于标准化成交量；'ts_corr'用于衡量两者之间的关系。
    """

    # 1. 计算收盘价的5日差分
    delta_close_5 = ts_delta(data['close'], d=5)

    # 2. 计算收盘价的10日差分
    delta_close_10 = ts_delta(data['close'], d=10)

    # 3. 计算股价加速度 (5日差分 - 10日差分)
    acceleration = subtract(delta_close_5, delta_close_10)

    # 4. 对股价加速度进行5日线性衰减加权
    decayed_acceleration = ts_decay_linear(acceleration, d=5)

    # 5. 对成交量进行20日线性衰减加权
    decayed_vol = ts_decay_linear(data['vol'], d=20)

    # 6. 计算衰减后成交量的排名
    rank_decayed_vol = rank(decayed_vol)

    # 7. 计算衰减加速度与衰减成交量排名在15天内的相关系数
    correlation = ts_corr(decayed_acceleration, rank_decayed_vol, d=15)

    # 8. 取负值
    factor = -1 * correlation

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
