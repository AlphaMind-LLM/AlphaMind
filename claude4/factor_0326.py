import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_sum, add, multiply, divide, subtract, ts_delay, ts_std_dev

def factor_0326(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(rank(close), rank(vol), 7)) * ts_decay_linear(rank(open / ts_delay(pre_close, 1) - 1), 5)) / (add(ts_sum(vol, 5), ts_sum(amount, 5)) * ts_std_dev(high - low, 20) + 1e-6) * -1
    中文描述: 本因子旨在捕捉在相对成交活跃度高且日内波动适中的背景下，结合开盘跳空与收盘动量的复合反转信号。它借鉴了factor_0002和factor_0049中对排名和相关性的运用，以及factor_0101中对波动率的考量。创新点在于：
    1.  **收盘价与成交量相关性排名：** 计算过去7天收盘价排名与成交量排名之间的相关系数，并对该相关性进行排名。这部分旨在衡量近期价格趋势与交易活跃度的协同或背离，并通过排名消除量纲影响。
    2.  **开盘跳空/情绪的线性衰减排名：** 计算开盘价相对于前一日收盘价的涨跌幅，并对其排名进行5日线性衰减。这捕捉了市场对最新信息的开盘反应（跳空或情绪惯性），并赋予近期跳空效应更高的权重。正值可能表示开盘情绪积极，负值则相反。
    3.  **波动率与市场活跃度加权调整：** 分母结合了过去5天的成交量总和与成交额总和（反映短期市场活跃度和资金参与度），并乘以过去20日日内波动幅度（high - low）的标准差。这种乘积形式的加权旨在放大那些在市场活跃、资金参与度高且日内价格波动适中的股票中出现的信号。分母加1e-6是为了防止除以0的情况发生。
    4.  **组合逻辑创新：** 因子通过将“收盘价动量与成交量相关性”的排名与“开盘情绪衰减”的乘积作为分子，再由“成交活跃度与日内波动率的乘积”进行标准化。最终乘以-1，使得高因子值（绝对值大）可能预示着短期内价格和成交量之间出现值得关注的背离或协同，同时伴随足够的市场活跃度和可控的日内波动，预示潜在的买入机会或趋势延续；反之，低因子值可能预示着卖出信号。
    应用场景：
    -   **短期动量/反转策略**：因子值高（绝对值大）可能表明股票处于较强的动量或反转信号阶段，且量价配合或背离明显，可用于捕捉短期交易机会。
    -   **高活跃度股票筛选**：突出考虑了成交量和成交额的绝对值，有助于筛选出近期市场关注度高，资金参与意愿强的股票。
    -   **分层市场分析**：结合日内波动率调整，可用于在不同波动率等级的股票中进行筛选和排序，寻找特定风险收益特征的标的。
    -   **因子组合补充**：该因子可作为多因子模型中的补充，引入一种新的“量价情绪-波动率”复合信号，进一步丰富模型的信息来源。
    """

    # 1. 收盘价与成交量相关性排名 (借鉴 factor_0002, factor_0049核心思想)
    # rank(close)
    rank_close = rank(data['close'])
    # rank(vol)
    rank_vol = rank(data['vol'])
    # ts_corr(rank(close), rank(vol), 7)
    corr_rank_close_vol = ts_corr(rank_close, rank_vol, 7)
    # rank(ts_corr(rank(close), rank(vol), 7))
    ranked_corr_close_vol = rank(corr_rank_close_vol)

    # 2. 开盘跳空/情绪的线性衰减排名 (借鉴 开盘与前收盘关系，引入衰减和排名)
    # open / ts_delay(pre_close, 1) - 1
    open_gap = subtract(divide(data['open'], ts_delay(data['pre_close'], 1)), 1)
    # rank(open / ts_delay(pre_close, 1) - 1)
    ranked_open_gap = rank(open_gap)
    # ts_decay_linear(rank(open / ts_delay(pre_close, 1) - 1), 5)
    decayed_ranked_open_gap = ts_decay_linear(ranked_open_gap, 5)

    # 分子部分：(rank(ts_corr(rank(close), rank(vol), 7)) * ts_decay_linear(rank(open / ts_delay(pre_close, 1) - 1), 5))
    numerator = multiply(ranked_corr_close_vol, decayed_ranked_open_gap)

    # 3. 波动率与市场活跃度加权调整 (借鉴 factor_0101, factor_0277对波动率和量能的处理，进行组合创新)
    # ts_sum(vol, 5)
    sum_vol_5 = ts_sum(data['vol'], 5)
    # ts_sum(amount, 5)
    sum_amount_5 = ts_sum(data['amount'], 5)
    # add(ts_sum(vol, 5), ts_sum(amount, 5))
    total_active = add(sum_vol_5, sum_amount_5)

    # high - low
    daily_range = subtract(data['high'], data['low'])
    # ts_std_dev(high - low, 20)
    std_dev_daily_range = ts_std_dev(daily_range, 20)

    # 加权分母：(add(ts_sum(vol, 5), ts_sum(amount, 5)) * ts_std_dev(high - low, 20) + 1e-6)
    denominator = add(multiply(total_active, std_dev_daily_range), 1e-6)

    # 最终因子计算
    # Factor = (numerator / denominator) * -1
    factor = multiply(divide(numerator, denominator), -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
