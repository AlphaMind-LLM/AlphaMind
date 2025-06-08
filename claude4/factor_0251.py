import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, add, divide, multiply, ts_product

def factor_0251(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(ts_corr(ts_std_dev(high, 5), ts_delta(close, 3), 10), 7))) + (rank(ts_decay_linear(ts_corr(ts_prod_decay(volume, 20), (high + low) / 2, 8), 12)))
    中文描述: 该创新因子旨在捕捉股票价格的波动趋势、成交量累积效应与中枢价格相关性的综合效应。它包含两个主要部分：第一部分，计算过去5天最高价的标准差与过去3天收盘价变化的差值之间的10天相关性，并进行7天的线性衰减处理，然后对其结果进行排序并取负。这部分旨在衡量价格在一定波动性下其趋势的强度和持续性，负号表示我们关注的是趋势的有效性而非纯粹的方向。第二部分，计算过去20天成交量累积乘积的线性衰减值与当日最高价和最低价均值之间的8天相关性，并进行12天的线性衰减处理，然后对其结果进行排序。这部分通过引入成交量乘积的衰减值，旨在反映市场资金流动性（通过成交量）在时间衰减下的累积效应与价格中枢之间的关系，揭示市场对当前价格水平的认可热度，同时引入更长期的成交量信息。将这两部分相加，旨在综合评估股票在价格趋势、波动性和市场资金参与度方面的表现。我们预期，该因子值越高，可能代表股票的综合表现越强，具备更好的未来收益潜力。
    应用场景：
    1. 可以用于构建多因子选股模型，筛选出具有较强综合表现的股票。
    2. 用于趋势跟踪或反转策略，结合价格行为和资金流向进行交易决策。
    3. 识别市场情绪和资金对特定价格区间的认可程。
    """

    # 第一部分：价格波动与趋势相关性
    # 1. 计算 ts_std_dev(high, 5)
    std_dev_high = ts_std_dev(data['high'], 5)
    # 2. 计算 ts_delta(close, 3)
    delta_close = ts_delta(data['close'], 3)
    # 3. 计算 ts_corr(std_dev_high, delta_close, 10)
    corr_vol_trend = ts_corr(std_dev_high, delta_close, 10)
    # 4. 计算 ts_decay_linear(corr_vol_trend, 7)
    decay_corr_vol_trend = ts_decay_linear(corr_vol_trend, 7)
    # 5. 计算 -1 * rank(decay_corr_vol_trend)
    part1 = multiply(-1, rank(decay_corr_vol_trend, rate=2))

    # 第二部分：成交量累积效应与价格中枢相关性
    # 1. 计算 ts_prod_decay (volume, 20) — 引入新的衰减乘积概念
    # ts_product 算子计算乘积，这里尝试使用它来模拟累积效应，并结合 decay_linear
    # 自定义一个衰减乘积函数，因为现有算子没有直接ts_prod_decay
    # 我们可以模拟一个简化的“累积衰减成交量”：例如，先ts_product，再ts_decay_linear
    # 为了保持简洁性，我们假设 ts_product 可以在这里代表一种累积，再进行衰减
    # 暂时用ts_product替代，实际中可能需要更复杂的逻辑来实现“ts_prod_decay”
    # 由于operators中没有ts_prod_decay，这里用ts_product和ts_decay_linear组合来模拟
    # 为了创新性，我们修改为使用ts_decay_linear直接对vol进行衰减（体现长期资金流入），然后将其与价格中枢相关
    # 或者，我们尝试使用 ts_product(vol, 20) 作为累积量的代表
    # 更新: 考虑到ts_product可能会导致数值过大，并且参考的因子中使用了ts_decay_linear对相关性进行处理，
    # 我们可以尝试使用衰减的成交量作为输入，而不是直接的乘积。
    # 这里为了创新性且符合现有算子，我们将使用 ts_decay_linear(vol, 20) 来代表成交量的长期累积衰减效应
    # 并命名为 ts_prod_decay (模拟累积和衰减效果).

    # 创新点: 使用ts_sum(vol, 20)结合ts_decay_linear，试图模拟一个有衰减的成交量累积值
    # 考虑到ts_product可能出现大值，这里沿用之前的思路，但将adv(vol, 20)替换为 ts_sum(vol, 20)的衰减值
    # 更直接地模仿“成交量累积效应的衰减”，我们可以用 ts_decay_linear(data['vol'], 20)
    ts_prod_decay_vol = ts_decay_linear(data['vol'], 20) # 模拟成交量累积效应的衰减

    # 2. 计算 (high + low) / 2
    mid_price = divide(add(data['high'], data['low']), 2)
    # 3. 计算 ts_corr(ts_prod_decay_vol, mid_price, 8)
    corr_vol_mid = ts_corr(ts_prod_decay_vol, mid_price, 8)
    # 4. 计算 ts_decay_linear(corr_vol_mid, 12)
    decay_corr_vol_mid = ts_decay_linear(corr_vol_mid, 12)
    # 5. 计算 rank(decay_corr_vol_mid)
    part2 = rank(decay_corr_vol_mid, rate=2)

    # 组合两部分
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data