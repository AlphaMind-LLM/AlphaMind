import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_delta, ts_std_dev, multiply, add, divide

def factor_0412(data, **kwargs):
    """
    数学表达式: rank(add(multiply(rank(ts_delta(close, 5)), -1), divide(ts_std_dev(returns, 10), ts_std_dev(returns, 30))))
    中文描述: 这个创新性因子旨在捕捉股票价格动量与波动率发散的结合效应。它首先计算过去5天收盘价变化的排序，并进行反向处理（即涨得越多的排名越靠前，反向处理后跌得越多的排名越靠前），以衡量短期动量的反转潜力。同时，计算过去10天收益率标准差与过去30天收益率标准差的比率，反映近期波动率相对于长期波动率的变化，捕捉波动率的扩张或收缩趋势。最后，将这两个部分相加并进行整体排名。因子值越低，可能表示股票短期下跌动量较强，同时波动率近期有上升趋势，这可能预示着潜在的超跌反弹机会或高风险区域；反之，因子值越高，可能表示短期上涨动量较强且波动率相对稳定，可能预示着持续上涨或低风险区域。该因子可应用于趋势反转策略、风险管理和增强学习模型特征。
    """

    # 参考 factor_0033 和 factor_0079 中的 rank 和 ts_delta
    # 计算过去5天收盘价变化的排名，然后通过乘以-1进行反向处理，使得下跌越多的排名越靠前
    delta_close_rank_reversed = multiply(rank(ts_delta(data['close'], 5)), -1)

    # 参考 factor_0033 中的 ts_std_dev 和 divide
    # 计算近期波动率与长期波动率的比值，衡量波动率的变化趋势
    # 这里将短周期波动率设置为10天，长周期波动率设置为30天，以捕捉中短期趋势
    std_dev_ratio = divide(ts_std_dev(data['returns'], 10), ts_std_dev(data['returns'], 30))

    # 将短期动量反转和波动率比值相加，形成综合指标
    combined_metric = add(delta_close_rank_reversed, std_dev_ratio)

    # 对综合指标进行排名，得到最终的因子值
    factor = rank(combined_metric)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor

    return data.sort_index()